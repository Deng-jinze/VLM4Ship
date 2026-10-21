import glob
import os
import warnings
import logging
import torch
from peft import PeftModel, get_peft_model, LoraConfig, TaskType
from transformers import Trainer, TrainingArguments

from config import TrainingConfig
from dataset_multimodal import MultiModalDataset, collate_fn
from model_utils import MultiModalModel
from safetensors.torch import save_file

warnings.filterwarnings("ignore", category=UserWarning)
#logging.getLogger("transformers").setLevel(logging.ERROR)
#logging.getLogger("peft").setLevel(logging.ERROR)
#logging.getLogger("torch").setLevel(logging.ERROR)

def find_last_checkpoint(folder):
    """
    手动查找最新的 checkpoint 文件夹
    """
    if not os.path.exists(folder): return None
    checkpoints = glob.glob(os.path.join(folder, "checkpoint-*"))
    return sorted(checkpoints, key=os.path.getmtime)[-1] if checkpoints else None


def apply_llm_lora(model, config, load_path=None):
    """显式应用 LLM LoRA：如果路径下有配置则加载，否则初始化新的"""
    if load_path and os.path.exists(load_path):
        # 检查是否存在 adapter_config.json
        adapter_config_file = os.path.join(load_path, "adapter_config.json")
        if os.path.exists(adapter_config_file):
            print(f"  [LLM LoRA] Loading existing adapter from {load_path}")
            return PeftModel.from_pretrained(model, load_path, is_trainable=True)
        else:
            print(f"  [LLM LoRA] No adapter config found at {load_path}. Initializing new LoRA.")

    # 初始化新 LoRA
    print(f"  [LLM LoRA] Initializing new LoRA...")
    lora_config = LoraConfig(
        r=config.lora_r, lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none", task_type=TaskType.CAUSAL_LM
    )
    return get_peft_model(model, lora_config)


def apply_vision_lora(model, config, load_path=None):
    """显式应用 Vision LoRA：如果路径下有配置则加载，否则初始化新的"""
    if load_path and os.path.exists(load_path):
        adapter_config_file = os.path.join(load_path, "adapter_config.json")
        if os.path.exists(adapter_config_file):
            print(f"  [Vision LoRA] Loading existing adapter from {load_path}")
            return PeftModel.from_pretrained(model, load_path, is_trainable=True)
        else:
            print(f"  [Vision LoRA] No adapter config found at {load_path}. Initializing new LoRA.")

    # 路径转换 (处理 target_modules 命名)
    target_modules = config.vision_target_modules
    if target_modules and "." in target_modules[0]:
        target_modules = [m.split('.')[-1] for m in target_modules]

    # 初始化新 LoRA
    print(f"  [Vision LoRA] Initializing new LoRA...")
    vision_config = LoraConfig(
        r=config.vision_lora_r, lora_alpha=config.vision_lora_alpha,
        lora_dropout=config.vision_lora_dropout,
        target_modules=target_modules,
        bias="none", task_type=TaskType.FEATURE_EXTRACTION
    )
    return get_peft_model(model, vision_config)


def set_trainable_params(model, stage_name):
    """
    根据阶段要求设置各模块的训练状态
    """
    print(f"\n{'=' * 20} Setting trainable parameters for {stage_name} {'=' * 20}")

    # 默认全部冻结
    for param in model.parameters():
        param.requires_grad = False

    # Projector 在所有阶段都训练（用于对齐）
    for param in model.projector.parameters():
        param.requires_grad = True

    if stage_name == "Stage_1_Warmup":
        # 阶段1：只训练 Projector
        pass

    elif stage_name == "Stage_2_Full_Image_Focus" or stage_name == "Stage_2.5_Image_Focus":
        # 阶段2：只训练图像相关 (Vision LoRA + Projector + LLM)
        # 解冻 Vision LoRA
        for name, param in model.vision_model.named_parameters():
            if 'lora' in name:
                param.requires_grad = True

        # 解冻 LLM LoRA
        for name, param in model.llm.named_parameters():
            if 'lora' in name:
                param.requires_grad = True

        print("  -> Training: Vision LoRA + Projector + LLM")

    elif stage_name == "Stage_3_Text_Focus":
        # 阶段3：只训练文本相关 (LLM LoRA + Projector)
        # 解冻 LLM LoRA
        for name, param in model.llm.named_parameters():
            if 'lora' in name:
                param.requires_grad = True
        print("  -> Training: LLM LoRA + Projector")
        print("  -> Frozen: Vision")

    elif stage_name == "Stage_4_Robustness":
        # 阶段4：训练混合 (Vision + LLM + Projector)
        # 解冻 Vision LoRA
        for name, param in model.vision_model.named_parameters():
            if 'lora' in name:
                param.requires_grad = True

        # 解冻 LLM LoRA
        for name, param in model.llm.named_parameters():
            if 'lora' in name:
                param.requires_grad = True
        print("  -> Training: Vision LoRA + LLM LoRA + Projector")

    model.print_trainable_parameters()


def run_stage(stage_name, prev_model_path, config, stage_config, resume_from_checkpoint=None):
    print(f"\n{'=' * 30} Starting {stage_name} {'=' * 30}")
    model = MultiModalModel(config, stage_name=stage_name, prev_model_path=prev_model_path)

    # --- 应用本阶段的冻结策略 ---
    set_trainable_params(model, stage_name)

    # --- 准备数据集 ---
    train_dataset = MultiModalDataset(
        image_root_dir="/home/just716/djz/multiple_view_images",
        json_root_dir="/home/just716/djz/command",
        text_des_dir="/home/just716/djz/des",
        split_dir="/home/just716/djz/NL2Ship/data",
        subset="train4",
        model=model,
        config=config,
        use_variants=True,
        current_variants=stage_config['current_variants'],
        replay_variants=stage_config['replay_variants'],
        replay_ratio=stage_config['replay_ratio']
    )

    # --- 训练参数 ---
    args = TrainingArguments(
        output_dir=f"./outputs/{stage_name}",
        num_train_epochs=stage_config['epochs'],
        learning_rate=stage_config['lr'],
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        bf16=config.bf16,
        lr_scheduler_type=stage_config.get('scheduler', 'cosine'),
        save_total_limit=config.save_total_limit,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        warmup_ratio=config.warmup_ratio,
        resume_from_checkpoint=resume_from_checkpoint
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collate_fn,
    )

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # --- 保存模型 ---
    save_path = f"./checkpoints/{stage_name}"
    os.makedirs(save_path, exist_ok=True)

    # 保存 LLM LoRA
    if isinstance(model.llm, PeftModel):
        model.llm.save_pretrained(save_path, safe_serialization=True)

    # 保存 Vision LoRA
    vision_save_path = os.path.join(save_path, "vision_lora")
    os.makedirs(vision_save_path, exist_ok=True)

    # 手动提取 vision_model 中的 LoRA 权重
    # 因为 vision_model 是被注入过的模型，它的 state_dict 里包含 base 权重和 lora 权重
    # 我们只保存包含 'lora_' 的 key
    vision_state_dict = model.vision_model.state_dict()
    vision_lora_weights = {k: v for k, v in vision_state_dict.items() if "lora_" in k}

    if vision_lora_weights:
        save_file(vision_lora_weights, os.path.join(vision_save_path, "adapter_model.safetensors"))
        # 同时保存配置文件，以便下次加载时知道结构（虽然 inject_adapter_in_model 需要手动传 config）
        # 为了完整性，我们可以保存一个简单的标记或者配置
        # 但最重要的是 .safetensors 文件
        print(f"  - Saved Vision LoRA ({len(vision_lora_weights)} keys) to {vision_save_path}")
    else:
        print("  - Warning: No Vision LoRA weights found to save.")

    # 保存 Projector
    projector_state_dict = model.projector.state_dict()
    save_file(projector_state_dict, os.path.join(save_path, "projector.safetensors"))
    print(f"  - Saved Projector to {save_path}/projector.safetensors")

    #torch.save(model.projector.state_dict(), os.path.join(save_path, "projector.bin"))
    print(f"{'=' * 30} Stage {stage_name} completed {'=' * 30}")

    # 清理显存
    del model, trainer, train_dataset
    torch.cuda.empty_cache()

    return save_path


def main_pipeline():
    config = TrainingConfig()

    # --- 定义课程学习阶段 ---
    stages = [
        {
            "name": "Stage_1_Warmup",
            "epochs": 1,
            "lr": 1e-3,
            # 只用完整图像进行预热
            "current_variants": ['0'],
            "replay_variants": [],
            "replay_ratio": 0.0
        },
        {
            "name": "Stage_2_Full_Image_Focus",
            "epochs": 2,
            "lr": 2e-4,
            # 只训练图像：完整图(0)
            "current_variants": ['0'],
            "replay_variants": [],
            "replay_ratio": 0.0
        },
        {
            "name": "Stage_2.5_Image_Focus",
            "epochs": 3,
            "lr": 2e-4,
            # 只训练图像：完整图(0) + 残缺图(1)
            "current_variants": ['0', '1'],
            "replay_variants": [],
            "replay_ratio": 0
        },
        {
            "name": "Stage_3_Text_Focus",
            "epochs": 2,
            "lr": 2e-4,
            # 只训练文本：纯文本(2)
            # 回放完整图(0)防止视觉遗忘
            "current_variants": ['2'],
            "replay_variants": ['0'],
            "replay_ratio": 0.2
        },
        {
            "name": "Stage_4_Robustness",
            "epochs": 3,
            "lr": 1e-4,  # 降低学习率
            # 训练混合数据：完整图文(4) + 残缺图文(5)
            # 回放所有之前的数据防止遗忘
            "current_variants": ['4', '5'],
            "replay_variants": ['0', '1', '2'],
            "replay_ratio": 0.3
        }
    ]

    last_checkpoint_path = None

    for stage in stages:
        stage_name = stage['name']
        output_dir = f"./outputs/{stage_name}"
        final_save_path = f"./checkpoints/{stage_name}"

        # 检查 projector 是否存在
        #projector_exists = os.path.exists(os.path.join(final_save_path, "projector.bin"))
        projector_exists = os.path.exists(os.path.join(final_save_path, "projector.safetensors")) or \
                           os.path.exists(os.path.join(final_save_path, "projector.bin"))


        # 检查 LLM adapter 是否存在 (兼容 .bin 和 .safetensors)
        adapter_files = glob.glob(os.path.join(final_save_path, "adapter_model.*"))
        llm_adapter_exists = len(adapter_files) > 0
        if projector_exists and llm_adapter_exists:
            print(f"Stage {stage_name} already completed. Skipping...")
            last_checkpoint_path = final_save_path
            continue

        checkpoint_to_resume = None

        if os.path.exists(output_dir):
            potential_checkpoint = find_last_checkpoint(output_dir)
            if potential_checkpoint:
                checkpoint_to_resume = potential_checkpoint
                print(f"Resuming {stage_name} from checkpoint: {checkpoint_to_resume}")

        run_stage(
            stage['name'],
            last_checkpoint_path,  # 用于加载模型权重
            config,
            stage,
            resume_from_checkpoint=checkpoint_to_resume  # 用于恢复训练进度
        )

        last_checkpoint_path = final_save_path


if __name__ == "__main__":
    main_pipeline()