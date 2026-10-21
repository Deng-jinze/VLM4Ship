import math
import os

import torch
import torch.nn as nn
from peft import prepare_model_for_kbit_training, PeftModel, get_peft_model, LoraConfig
from transformers import AutoModel, AutoModelForCausalLM, AutoImageProcessor, BitsAndBytesConfig
from transformers import AutoTokenizer
from safetensors.torch import load_file
from peft import inject_adapter_in_model

from config import TrainingConfig


class MultiModalProjector(nn.Module):
    """
    视觉-语言投影层：将视觉特征映射到 LLM 的嵌入空间。
    """

    def __init__(self, vision_hidden_size, llm_hidden_size):
        super().__init__()
        # 1. 使用卷积层进行 downsampling (stride=2 相当于宽高各除以2，Token数除以4)
        # 输入: [Batch, Hidden, H, W] -> 输出: [Batch, Hidden, H/2, W/2]
        self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)

        # 2. MLP 层
        self.mlp = nn.Sequential(
            nn.Linear(vision_hidden_size, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size)
        )

    def forward(self, vision_features):
        """
        vision_features: [batch_size, num_patches, vision_hidden_size]
        """
        vision_features = vision_features[:, 1:, :]
        b, n, c = vision_features.shape
        h = w = int(math.sqrt(n))

        x = vision_features.permute(0, 2, 1).reshape(b, c, h, w)
        x = self.downsample(x)
        x = x.flatten(2).permute(0, 2, 1)
        x = self.mlp(x)

        return x


class MultiModalModel(nn.Module):
    """
    组合 InternViT 和 Qwen2.5 的多模态模型。
    """

    def __init__(self, config: TrainingConfig, stage_name=None, prev_model_path=None):
        super().__init__()
        self.config = config

        # 1. 加载分词器和图像处理器
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.image_processor = AutoImageProcessor.from_pretrained(config.vision_model_name, use_fast=True)

        # -------------------------------------------------------
        # 2. 加载视觉编码器 (InternViT)
        # -------------------------------------------------------
        self.vision_model = AutoModel.from_pretrained(
            config.vision_model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if config.bf16 else torch.float16,
        )

        # 手动开启 InternViT 的梯度检查点
        if hasattr(self.vision_model, "encoder"):
            if hasattr(self.vision_model.encoder, "gradient_checkpointing"):
                self.vision_model.encoder.gradient_checkpointing = True
            else:
                setattr(self.vision_model.encoder, "gradient_checkpointing", True)

        # -------------------------------------------------------
        # 3. 加载语言模型 (Qwen2.5-7B)
        # -------------------------------------------------------
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=config.load_in_4bit,
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=config.bnb_4bit_compute_dtype,
            bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        )

        self.llm = AutoModelForCausalLM.from_pretrained(
            config.llm_model_name,
            quantization_config=bnb_config,
            torch_dtype=config.bnb_4bit_compute_dtype,
        )

        # 准备 LLM 用于 k-bit 训练
        self.llm = prepare_model_for_kbit_training(self.llm)

        # 4. 创建投影层
        vision_dim = self.vision_model.config.hidden_size
        llm_dim = self.llm.config.hidden_size
        self.projector = MultiModalProjector(vision_dim, llm_dim)

        # 5.智能权重加载 Logic
        # 逻辑：
        # Stage 1: 初始化新的 LoRA + 初始化 Projector
        # Stage >1: 加载上一阶段保存的 LoRA 和 Projector

        print(f"--- Initializing Model for {stage_name} ---")

        # 加载 Projector
        projector_path_st = os.path.join(prev_model_path, "projector.safetensors") if prev_model_path else ""
        projector_path_bin = os.path.join(prev_model_path, "projector.bin") if prev_model_path else ""

        if prev_model_path and os.path.exists(projector_path_st):
            print(f"Loaded Projector from {projector_path_st}")
            self.projector.load_state_dict(load_file(projector_path_st))
        elif prev_model_path and os.path.exists(projector_path_bin):
            print(f"Loaded Projector from {projector_path_bin}")
            self.projector.load_state_dict(torch.load(projector_path_bin))
        else:
            print("Initialized fresh Projector (Random weights)")

        # 加载 LLM LoRA
        # 如果上一阶段有 adapter，加载它作为基础；否则新建配置
        llm_adapter_config = os.path.join(prev_model_path, "adapter_config.json") if prev_model_path else ""

        if prev_model_path and os.path.exists(llm_adapter_config):
            print(f"Loaded LLM LoRA from {prev_model_path}")
            # is_trainable=True allows continuing training
            self.llm = PeftModel.from_pretrained(self.llm, prev_model_path, is_trainable=True)
        else:
            print("Initialized fresh LLM LoRA (New Adapter)")
            peft_config = LoraConfig(
                r=config.lora_r, lora_alpha=config.lora_alpha,
                target_modules=config.target_modules,
                lora_dropout=config.lora_dropout, bias="none", task_type="CAUSAL_LM"
            )
            self.llm = get_peft_model(self.llm, peft_config)

        # 加载 Vision LoRA
        # Vision LoRA 比较特殊，如果不训练它，可能就不需要加载 PEFT wrapper，直接用 base model
        # 但为了保持连续性，如果上一阶段训练了 Vision LoRA，这里必须加载
        vision_lora_dir = os.path.join(prev_model_path, "vision_lora") if prev_model_path else ""
        vision_adapter_file = os.path.join(vision_lora_dir, "adapter_model.safetensors")
        vision_adapter_file_alt = os.path.join(vision_lora_dir, "adapter_model.bin")  # 兼容 bin

        # 1. 准备 LoRA 配置
        target_modules = [m.split('.')[-1] for m in config.vision_target_modules]
        v_peft_config = LoraConfig(
            r=config.vision_lora_r,
            lora_alpha=config.vision_lora_alpha,
            target_modules=target_modules,
            lora_dropout=config.vision_lora_dropout,
            bias="none",
            task_type="FEATURE_EXTRACTION"
        )

        # 2. 注入 LoRA 结构 (关键步骤：这会替换模型中的线性层，使其支持 LoRA)
        inject_adapter_in_model(v_peft_config, self.vision_model)

        # 3. 加载权重 (如果存在上一阶段的权重)
        if prev_model_path and os.path.exists(vision_adapter_file):
            print(f"Loading Vision LoRA weights from {vision_adapter_file}")
            # 加载 safetensors 权重
            lora_weights = load_file(vision_adapter_file)
            # 将权重加载到模型中，strict=False 允许只加载 LoRA 部分而忽略 base model 部分
            missing, unexpected = self.vision_model.load_state_dict(lora_weights, strict=False)
            if missing: print(f"  Missing keys (expected): {len(missing)}")
            if unexpected: print(f"  Unexpected keys: {unexpected}")
        elif prev_model_path and os.path.exists(vision_adapter_file_alt):
            print(f"Loading Vision LoRA weights from {vision_adapter_file_alt}")
            lora_weights = torch.load(vision_adapter_file_alt, map_location="cpu")
            self.vision_model.load_state_dict(lora_weights, strict=False)
        else:
            print("Initialized fresh Vision LoRA (Random weights)")

        self.print_trainable_parameters()

    def print_trainable_parameters(self):
        trainable_params = 0
        all_param = 0
        for _, param in self.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        print(
            f"trainable params: {trainable_params:,} || all params: {all_param:,} || trainable%: {100 * trainable_params / all_param:.2f}"
        )

    def forward(self, input_ids, attention_mask, pixel_values, labels, has_image):
        # pixel_values 形状现在是: [batch_size, C, H, W]
        #pixel_values = pixel_values.to(dtype=torch.bfloat16)
        batch_size = pixel_values.shape[0]

        # 1. 获取图像特征
        vision_outputs = self.vision_model(pixel_values=pixel_values)
        image_features = vision_outputs.last_hidden_state #[batch_size, num_patches, vision_dim]

        # 2. 投影到 LLM 空间
        image_embeds = self.projector(image_features)#[batch_size, num_patches, llm_dim]

        # 3. 获取文本嵌入
        text_embeds = self.llm.get_input_embeddings()(input_ids)# [batch_size, seq_len, llm_dim]

        # 4. 合并图像和文本嵌入
        inputs_embeds = torch.cat([image_embeds, text_embeds], dim=1)#[batch_size, num_patches + seq_len, llm_dim]

        # 5. 调整 attention_mask 和 labels
        image_seq_len = image_embeds.shape[1]
        if has_image is not None:
            img_mask_indicators = has_image.unsqueeze(1).to(input_ids.device)
            image_attention_mask = img_mask_indicators.expand(batch_size, image_seq_len)
        else:
            # 为图像部分创建 attention_mask
            image_attention_mask = torch.ones((batch_size, image_seq_len), dtype=torch.long, device=input_ids.device)

        full_attention_mask = torch.cat([image_attention_mask, attention_mask], dim=1)
        # 为图像部分创建 labels (设为 -100)
        image_labels = torch.full((batch_size, image_seq_len), -100, dtype=torch.long, device=labels.device)
        full_labels = torch.cat([image_labels, labels], dim=1)

        # 6. 通过 LLM
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            labels=full_labels,
        )
        return outputs
