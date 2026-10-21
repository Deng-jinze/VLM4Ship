import os
import glob
import json
import pickle
import torch
import random
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from model_utils import MultiModalModel
from config import TrainingConfig


class MultiModalDataset(Dataset):
    def __init__(
            self,
            image_root_dir: str,
            json_root_dir: str,
            text_des_dir: str,
            split_dir: str,
            subset: str,
            model: MultiModalModel,
            config: TrainingConfig,
            # --- 课程学习控制参数 ---
            use_variants: bool = False,
            current_variants: list = None,  # 当前阶段训练的变体，如 ['0', '1']
            replay_variants: list = None,  # 回放的变体，如 ['0']
            replay_ratio: float = 0.2,  # 回放数据比例
            max_workers: int = 4,
    ):

        super(MultiModalDataset, self).__init__()
        self.text_des_dir = text_des_dir
        self.image_root_dir = image_root_dir
        self.json_root_dir = json_root_dir
        self.subset = subset
        self.tokenizer = model.tokenizer
        self.image_processor = model.image_processor
        self.image_processor.do_center_crop = False
        self.max_length = 2048
        self.target_size = config.image_size
        self.mixed_data = []

        # 0: 完整图
        # 1: 残缺图
        # 2: 完整文本
        # 3: 残缺文本
        # 4: 混合 (完整图+文本)
        # 5: 混合 (残缺图+残缺文本)
        self.image_variants = ['0', '4']
        self.text_variants = ['2', '4']
        self.partial_images_variants = ['1','5']
        self.partial_text_variants =['3','5']

        # --- Prompt Templates ---
        self.image_prompt = ( 
            "You are a CAD expert assistant. Look at the preceding image which provides three-view drawing of a CAD model. "
            "There exists a red Solid Bar and its length is 20.Based on the drawing, output a JSON object describing the model's features. "
            "The JSON object should be a list of dictionaries, where each dictionary represents a feature with the following keys: "
            "'feature_type' (string), 'start_pnt' (a dictionary with 'X', 'Y', 'Z' keys), and 'feature_message' (a dictionary with keys like 'thickness', 'width', etc.). "
            "Do not include any explanations or text outside of the JSON object."
        )

        self.text_prompt_template = (
            "You are a CAD expert assistant. Read the following description of a CAD model:\n\n{description}\n\n"
            " Based on the description, output a JSON object describing the model's features. "
            "The JSON object should be a list of dictionaries, where each dictionary represents a feature with the following keys: "
            "'feature_type' (string), 'start_pnt' (a dictionary with 'X', 'Y', 'Z' keys), and 'feature_message' (a dictionary with keys like 'thickness', 'width', etc.). "
            "Do not include any explanations or text outside of the JSON object."
        )

        self.mixed_prompt_template = (
            "You are a CAD expert assistant. Look at the preceding image and read the following description:\n\n{description}\n\n"
            "There exists a red Solid Bar and its length is 20.The image shows three-view drawing of a CAD model.  "
            "Based on both the image and description, output a JSON object describing the model's features. "
            "The JSON object should be a list of dictionaries, where each dictionary represents a feature with the following keys: "
            "'feature_type' (string), 'start_pnt' (a dictionary with 'X', 'Y', 'Z' keys), and 'feature_message' (a dictionary with keys like 'thickness', 'width', etc.). "
            "Do not include any explanations or text outside of the JSON object."
        )

        # --- 1. Load UIDs ---
        split_file = os.path.join(split_dir, f"{subset}.txt")
        if not os.path.exists(split_file):
            print(f"Warning: Split file not found at {split_file}. Creating empty dataset.")
            all_uids = []
        else:
            with open(split_file, 'r') as f:
                all_uids = [line.strip() for line in f.readlines() if line.strip()]

        # --- 2. Filter UIDs (Training Strategy) ---
        if use_variants and current_variants:
            print(f"Filtering data: current={current_variants}, replay={replay_variants}, ratio={replay_ratio}")

            current_uids = [uid for uid in all_uids if uid[0] in current_variants]

            replay_uids = []
            if replay_variants and replay_ratio > 0:
                all_replay_candidates = [uid for uid in all_uids if uid[0] in replay_variants]
                if len(all_replay_candidates) > 0:
                    # 计算需要回放多少条数据才能达到 replay_ratio
                    # x / (current + x) = ratio  => x = current * ratio / (1 - ratio)
                    if len(current_uids) > 0:
                        replay_count = int(len(current_uids) * replay_ratio / (1 - replay_ratio))
                    else:
                        replay_count = len(all_replay_candidates)

                    # 限制最大数量不超过候选池
                    replay_count = min(replay_count, len(all_replay_candidates))

                    random.shuffle(all_replay_candidates)
                    replay_uids = all_replay_candidates[:replay_count]

            final_uids = current_uids + replay_uids
            # 再次打乱，避免前一半全是新数据，后一半全是回放数据
            random.shuffle(final_uids)
            print(f"  Selected {len(current_uids)} current + {len(replay_uids)} replay = {len(final_uids)} total")
        else:
            final_uids = all_uids
            print(f"Using all {len(final_uids)} samples")

        # --- 3. Caching (Fix applied here) ---
        # 构造一个唯一的缓存标记
        curr_tag = "".join(sorted(current_variants)) if current_variants else "all"
        rep_tag = "".join(sorted(replay_variants)) if replay_variants and replay_ratio > 0 else "none"
        ratio_tag = f"{int(replay_ratio * 100)}" if replay_variants and replay_ratio > 0 else "0"

        cache_name = f"{subset}_C{curr_tag}_R{rep_tag}_P{ratio_tag}.pkl"
        cache_filename = os.path.join("./cache", cache_name)
        os.makedirs(os.path.dirname(cache_filename), exist_ok=True)

        if os.path.exists(cache_filename):
            print(f"Loading {subset} data from cache: {cache_filename}")
            with open(cache_filename, 'rb') as f:
                self.processed_data = pickle.load(f)
        else:
            print(f"Preparing {subset} data for the first time...")
            self.processed_data = {}
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 只有在这时候才真正去读盘处理
                results = list(tqdm(
                    executor.map(self._prepare_data, final_uids),
                    total=len(final_uids),
                    desc=f"Processing {subset}",
                ))

            for data in results:
                if data is not None:
                    uid, data_dict = data
                    self.processed_data[uid] = data_dict

            with open(cache_filename, 'wb') as f:
                pickle.dump(self.processed_data, f)
                print(f"Saved {subset} data to cache: {cache_filename}")

        self.keys = list(self.processed_data.keys())
        print(f"Found {len(self.processed_data)} valid samples for {subset} split.")

    def _prepare_data(self, uid: str):
        variant = uid[0]
        base_uid = uid[1:]
        canonical_uid = "0" + base_uid

        # 1. Ground Truth
        json_path = os.path.join(self.json_root_dir, f"{canonical_uid}.json")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                gt_data = json.load(f)
            answer = json.dumps(gt_data, ensure_ascii=False)

            data_packet = {
                'variant': variant,
                'base_uid': base_uid,
                'answer': answer,
                'has_image': 0,
                'text_content': None,
                'prompt': ""
            }

            # 2. Image Logic
            if variant in self.image_variants:
                # Search patterns
                target_uid = "0" + base_uid
                image_path_pattern = os.path.join(self.image_root_dir, f"{target_uid}.*")
                found_files = glob.glob(image_path_pattern)

                if found_files:
                    data_packet['image_path'] = found_files[0]
                    data_packet['has_image'] = 1
                else:
                    print(f"MISSING IMG (Strict UID): {target_uid}")
                    return None


            elif variant in self.partial_images_variants:
                target_uid = "1" + base_uid
                image_path_pattern = os.path.join(self.image_root_dir, f"{target_uid}.*")
                found_files = glob.glob(image_path_pattern)

                if found_files:
                    data_packet['image_path'] = found_files[0]
                    data_packet['has_image'] = 1
                else:
                    print(f"MISSING IMG (Strict UID): {target_uid}")
                    return None


            # 3. Text Logic
            if variant in self.text_variants:
                target_uid = "0" + base_uid
                # Search patterns for JSON descriptions
                text_path = os.path.join(self.text_des_dir, f"{target_uid}.json")

                if os.path.exists(text_path):
                    with open(text_path, 'r', encoding='utf-8') as f:
                        text_data = json.load(f)

                    # 提取 'output' 字段
                    if isinstance(text_data, dict) and 'output' in text_data:
                        data_packet['text_content'] = text_data['output']
                    elif isinstance(text_data, list) or isinstance(text_data, dict):
                        data_packet['text_content'] = json.dumps(text_data, ensure_ascii=False)
                    else:
                        data_packet['text_content'] = str(text_data)
                else:
                    print(f"MISSING TEXT (Strict UID): {target_uid}")
                    return None

            elif variant in self.partial_text_variants:
                target_uid="1"+base_uid
                # Search patterns for JSON descriptions
                text_path = os.path.join(self.text_des_dir, f"{target_uid}.json")
                if os.path.exists(text_path):
                    with open(text_path, 'r', encoding='utf-8') as f:
                        text_data = json.load(f)

                    # 提取 'output' 字段
                    if isinstance(text_data, dict) and 'output' in text_data:
                        data_packet['text_content'] = text_data['output']
                    elif isinstance(text_data, list) or isinstance(text_data, dict):
                        data_packet['text_content'] = json.dumps(text_data, ensure_ascii=False)
                    else:
                        data_packet['text_content'] = str(text_data)
                else:
                    print(f"MISSING TEXT (Strict UID): {target_uid}")
                    return None


            # 4. Construct Prompt
            has_img = data_packet['has_image']
            has_txt = data_packet['text_content'] is not None

            if has_img and not has_txt:
                data_packet['prompt'] = self.image_prompt
            elif not has_img and has_txt:
                data_packet['prompt'] = self.text_prompt_template.format(description=data_packet['text_content'])
            elif has_img and has_txt:
                data_packet['prompt'] = self.mixed_prompt_template.format(description=data_packet['text_content'])
            else:
                return None

            return uid, data_packet

        except Exception as e:
            # print(f"Error UID {uid}: {e}")
            return None

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        uid = self.keys[idx]
        item = self.processed_data[uid]

        # 1. Image Processing
        if item['has_image'] == 1:
            try:
                image = Image.open(item['image_path'])
            except:
                print(f"Corrupt image {item['image_path']}")
                image = Image.new("RGB", (100, 100))

            w, h = image.size
            scale = self.target_size / max(w, h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)

            # Padding
            padded_image = Image.new("RGB", (self.target_size, self.target_size), (255, 255, 255))
            paste_x = (self.target_size - new_w) // 2
            paste_y = (self.target_size - new_h) // 2
            padded_image.paste(image, (paste_x, paste_y))

            processed_image = self.image_processor(
                padded_image,
                do_resize=False,
                do_center_crop=False,
                return_tensors='pt'
            )['pixel_values'].squeeze(0)
            has_image = 1
        else:
            dummy = Image.new("RGB", (self.target_size, self.target_size), (0, 0, 0))
            processed_image = self.image_processor(
                dummy,
                do_resize=False,
                do_center_crop=False,
                return_tensors='pt'
            )['pixel_values'].squeeze(0)
            has_image = 0

        # 2. Tokenization
        prompt = item['prompt']
        answer = item['answer']

        # 整体对话
        conversation = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>"
        inputs = self.tokenizer(
            conversation,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt"
        )
        input_ids = inputs["input_ids"].squeeze(0)
        labels = input_ids.clone()

        # 计算并 Mask Prompt

        prompt_part = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        prompt_tokens = self.tokenizer(prompt_part, add_special_tokens=False, return_tensors="pt")
        prompt_len =prompt_tokens['input_ids'].shape[1]

        if prompt_len < labels.shape[0]:
            labels[:prompt_len] = -100
        else:
            # Max length truncated logic
            labels[:] = -100  # 如果prompt都被截断了，这数据基本废了，设为忽略



        return {
            "pixel_values": processed_image,
            "input_ids": input_ids,
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "labels": labels,
            "has_image": torch.tensor(has_image, dtype=torch.long)
        }

def collate_fn(batch):
    """
    自定义的 collate 函数，用于处理变长序列（padding）。
    batch: List[Dict], 每个 Dict 是 __getitem__ 的返回值
    """

    # 1. 处理固定尺寸的数据 (图像 和 has_image)
    # 这些数据在 __getitem__ 中已经处理成相同 shape，可以直接堆叠
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    has_image = torch.stack([item['has_image'] for item in batch])

    # 2. 处理变长序列数据 (文本相关)
    # 提取出列表
    input_ids = [item['input_ids'] for item in batch]
    labels = [item['labels'] for item in batch]
    padded_inputs = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=0)
    padded_labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)

    attention_mask = (padded_inputs != 0).long()

    return {
        'pixel_values': pixel_values,
        'input_ids': padded_inputs,
        'attention_mask': attention_mask,
        'labels': padded_labels,
        'has_image': has_image
    }
