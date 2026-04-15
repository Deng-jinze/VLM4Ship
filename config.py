import torch
from dataclasses import dataclass, field


@dataclass
class TrainingConfig:
    # --- 模型路径 ---
    vision_model_name: str = "/home/just716/djz/InternViT-300M-448px-V2_5"
    llm_model_name: str = "/home/just716/djz/Qwen2.5-7B-Instruct"


    # ---LLM LoRA 参数 ---
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    # 针对 Qwen2.5 模型的目标模块，通常包括 attention 和 mlp 层
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])

    # --- Vision LoRA 参数  ---
    vision_lora_r: int = 64
    vision_lora_alpha: int = 64
    vision_lora_dropout: float = 0.05
    # InternViT (基于 ViT) 的通常模块命名
    vision_target_modules: list = field(default_factory=lambda: [
        "attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"
    ])


    # --- 训练参数 ---
    output_dir: str = "./outputs"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8 # 有效 batch size = 2 * 8 = 16
    learning_rate: float = 2e-4
    gradient_checkpointing = True
    logging_steps: int = 40
    save_steps: int = 500
    save_total_limit: int = 3
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    bf16: bool = True  # 使用 bfloat16 进行训练，需要 A100/H100/RTX 30/40 系列GPU支持

    # --- 模型加载参数 ---
    # 使用 4-bit 量化来节省显存 (QLoRA)
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: torch.dtype = torch.bfloat16
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # --- 图像处理参数 ---
    image_size: int = 896  # InternViT-448px 的默认尺寸*2
