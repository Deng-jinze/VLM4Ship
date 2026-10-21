import base64
import os
import torch
from io import BytesIO
from PIL import Image, ImageEnhance
from openai import OpenAI

from config import TrainingConfig
from model_utils import MultiModalModel

# --- 1. Prompt Templates (必须与训练时一致) ---
API_IMAGE_PROMPT = (
    "You are a CAD expert assistant. Analyze the preceding three-view CAD drawing. "
    "There is a red Solid Bar with length 20.\n\n"
    "**CRITICAL OUTPUT REQUIREMENTS:**\n"
    "1. Output ONLY a valid JSON array\n"
    "2. No explanations, no markdown code blocks, no extra text\n"
    "3. JSON must be parseable by standard JSON parsers\n\n"
    "**REQUIRED JSON STRUCTURE:**\n"
    "[\n"
    "  {\n"
    "    \"feature_type\": \"feature_name_here\",\n"
    "    \"start_pnt\": {\"X\": number, \"Y\": number, \"Z\": number},\n"
    "    \"feature_message\": {\n"
    "      \"thickness\": number,\n"
    "      \"width\": number,\n"
    "      \"length\": number,\n"
    "      // Additional dimensions as needed\n"
    "    }\n"
    "  }\n"
    "]\n\n"
    "**VALID FEATURE TYPES:**\n"
    "- plate, bent_plate, folded_plate\n"
    "- T_bar, Angle_bar, L_iron, H_bar\n"
    "- Corrugated_bar, Bulb_plate\n"
    "**EXAMPLE OUTPUT:**\n"
    "[\n"
    "  {\n"
    "    \"feature_type\": \"bent_plate\",\n"
    "    \"start_pnt\": {\"X\": 0, \"Y\": 0, \"Z\": 0},\n"
    "    \"feature_message\": {\n"
    "      \"thickness\": 12,\n"
    "      \"width\": 960,\n"
    "      \"length\": 770,\n"
    "    }\n"
    "  },\n"
    "  {\n"
    "    \"feature_type\": \"T_bar\",\n"
    "    \"start_pnt\": {\"X\": 0, \"Y\": 12, \"Z\": 180},\n"
    "    \"feature_message\": {\n"
    "      \"thickness\": 8.0,\n"
    "      \"width\": 115,\n"
    "      \"length\": 960,\n"
    "      \"height\": 50\n"
    "    }\n"
    "  }\n"
    "]\n\n"
    "Now analyze the image and provide the JSON output:"
)
API_TEXT_PROMPT_TEMPLATE = (
    "You are a CAD expert assistant. Analyze this CAD model description:\n\n"
    "'''{description}'''\n\n"
    "**OUTPUT FORMAT REQUIREMENTS:**\n"
    "1. Return ONLY a valid JSON array\n"
    "2. No explanations or additional text\n"
    "3. Ensure JSON is syntactically correct\n\n"
    "**JSON Schema:**\n"
    "[{{\"feature_type\": string, \"start_pnt\": {{\"X\": number, \"Y\": number, \"Z\": number}}, "
    "\"feature_message\": {{\"thickness\": number, \"width\": number, \"length\": number, ...}}}}]\n\n"
    "**Valid Feature Types:** plate, bent_plate, folded_plate, T_bar, Angle_bar, "
    "L_iron, H_bar, Corrugated_bar, Bulb_plate, Circular_tube, Half_cylinder\n\n"
    "**Example Output:**\n"
    "[\n"
    " {{\"feature_type\": \"Angle_bar\", \"start_pnt\": {{\"X\": 0, \"Y\": 12, \"Z\": 380}}, "
    "\"feature_message\": {{\"thickness\": 14, \"width\": 110, \"length\": 960}}}}\n"
    "]\n\n"
    "Now convert the description to JSON:"
)
API_MIXED_PROMPT_TEMPLATE = (
    "You are a CAD expert assistant. Analyze the three-view CAD drawing and the following description:\n\n"
    "'''{description}'''\n\n"
    "**MULTI-MODAL ANALYSIS REQUIRED:**\n"
    "- Cross-reference image dimensions with description\n"
    "- The image shows a red Solid Bar (length=20)\n"
    "- Combine information from both sources\n\n"
    "**STRICT OUTPUT FORMAT:**\n"
    "1. ONLY valid JSON array\n"
    "2. No markdown code blocks\n"
    "3. No explanatory text\n"
    "4. Use exactly these keys: feature_type, start_pnt, feature_message\n\n"
    "**Example Output:**\n"
    "[\n"
    "  {{\"feature_type\": \"L_iron\", \"start_pnt\": {{\"X\": 0, \"Y\": 12, \"Z\": 630}}, "
    "\"feature_message\": {{\"thickness\": 15, \"width\": 125, \"length\": 960, \"height\": 150}}}}\n"
    "]\n\n"
    "Analyze both image and text, then provide the JSON:"
)

IMAGE_PROMPT = (
    "You are a CAD expert assistant. Look at the preceding image which provides three-view drawing of a CAD model. "
    "There exists a red Solid Bar and its length is 20. Based on the drawing, output a JSON object describing the model's features. "
    "The JSON object should be a list of dictionaries, where each dictionary represents a feature with the following keys: "
    "'feature_type' (string), 'start_pnt' (a dictionary with 'X', 'Y', 'Z' keys), and 'feature_message' (a dictionary with keys like 'thickness', 'width', etc.). "
    "Do not include any explanations or text outside of the JSON object."
)

TEXT_PROMPT_TEMPLATE = (
    "You are a CAD expert assistant. Read the following description of a CAD model:\n\n{description}\n\n"
    " Based on the description, output a JSON object describing the model's features. "
    "The JSON object should be a list of dictionaries, where each dictionary represents a feature with the following keys: "
    "'feature_type' (string), 'start_pnt' (a dictionary with 'X', 'Y', 'Z' keys), and 'feature_message' (a dictionary with keys like 'thickness', 'width', etc.). "
    "Do not include any explanations or text outside of the JSON object."
)

MIXED_PROMPT_TEMPLATE = (
    "You are a CAD expert assistant. Look at the preceding image and read the following description:\n\n{description}\n\n"
    "The image shows three-view drawing of a CAD model. There exists a red Solid Bar and its length is 20. "
    "Based on both the image and description, output a JSON object describing the model's features. "
    "The JSON object should be a list of dictionaries, where each dictionary represents a feature with the following keys: "
    "'feature_type' (string), 'start_pnt' (a dictionary with 'X', 'Y', 'Z' keys), and 'feature_message' (a dictionary with keys like 'thickness', 'width', etc.). "
    "Do not include any explanations or text outside of the JSON object."
)


class CADModelInference:
    def __init__(self, checkpoint_path, config=None, device=None):
        """
        Args:
            checkpoint_path: 模型 checkpoint 路径
            config: TrainingConfig 对象
            device: 指定设备 (例如 torch.device("cuda:0"))
        """
        # 1. 初始化配置
        self.config = config or TrainingConfig()
        self.checkpoint_path = checkpoint_path

        # 2. 初始化设备 (关键修正)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        print(f"Loading model from {checkpoint_path} on {self.device}...")

        # 3. 初始化模型结构并加载权重
        self.model = MultiModalModel(
            config=self.config,
            stage_name="Inference",
            prev_model_path=checkpoint_path
        )
        self.model=self.model.to(torch.bfloat16)

        # 4. 设置为评估模式
        self.model.eval()

        # 5. 移动模型到指定设备
        self.model = self.model.to(self.device)

        # 获取 tokenizer 和 processor
        self.tokenizer = self.model.tokenizer
        self.image_processor = self.model.image_processor

        print("Model loaded successfully.")

    def process_image(self, image_path):
        """处理单张图片 """
        image = Image.open(image_path).convert("RGB")
        # 1. 训练时的目标尺寸
        target_size = self.config.image_size
        w, h = image.size

        # 2. 计算缩放比例 (以最长边为准)
        scale = target_size / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # 3. 缩放 (使用 LANCZOS 保持线条清晰)
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2.0)

        # 4. 创建一个 896x896 的背景画布 (白色背景)
        padded_image = Image.new("RGB", (target_size, target_size), (255, 255, 255))

        # 5. 将缩放后的图粘贴到中心
        paste_x = (target_size - new_w) // 2
        paste_y = (target_size - new_h) // 2
        padded_image.paste(image, (paste_x, paste_y))

        # 6. 调用 processor
        pixel_values = self.image_processor(
            padded_image,
            do_resize=False,
            do_center_crop=False,
            return_tensors='pt'
        )['pixel_values'].squeeze(0)

        # 移动到设备并转换类型
        pixel_values = pixel_values.to(self.device).to(torch.bfloat16)


        with torch.no_grad():
            # Vision encoder
            vision_outputs = self.model.vision_model(pixel_values=pixel_values.unsqueeze(0))
            vision_features = vision_outputs.last_hidden_state

            # Projector
            if hasattr(self.model.projector, 'base_model'):
                image_embeds = self.model.projector.base_model.model(
                    vision_features=vision_features
                )
            else:
                image_embeds = self.model.projector(
                    vision_features=vision_features
                )

        return image_embeds

    def predict(self, image_path=None, text_description=None):
        if image_path is None and text_description is None:
            return "Error: 必须提供 image_path 或 text_description 至少一个"

        has_image = image_path is not None

        # 构建提示词
        if has_image and text_description:
            prompt = MIXED_PROMPT_TEMPLATE.format(description=text_description)
        elif has_image:
            prompt = IMAGE_PROMPT
        elif text_description:
            prompt = TEXT_PROMPT_TEMPLATE.format(description=text_description)

        conversation = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

        # 处理文本输入
        inputs = self.tokenizer(
            conversation,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            # 处理图像（统一位置）
            if has_image:
                # process_image 已经返回 bfloat16 的嵌入
                image_embeds = self.process_image(image_path)
            else:
                dummy = Image.new("RGB", (self.config.image_size, self.config.image_size), (0, 0, 0))
                dummy_pv = self.image_processor(
                    dummy, do_resize=False, do_center_crop=False, return_tensors='pt'
                )['pixel_values'].squeeze(0).unsqueeze(0)

                dummy_pv = dummy_pv.to(self.device).to(torch.bfloat16)

                v_out = self.model.vision_model(dummy_pv)
                image_embeds = self.model.projector(v_out.last_hidden_state)

            # 获取文本特征
            text_embeds = self.model.llm.get_input_embeddings()(input_ids)

            # 拼接特征
            inputs_embeds = torch.cat([image_embeds, text_embeds], dim=1)

            # 构建注意力掩码 (关键修正部分)
            batch_size = input_ids.shape[0]
            image_seq_len = image_embeds.shape[1]

            if has_image:
                image_attention_mask = torch.ones((batch_size, image_seq_len), dtype=torch.long, device=self.device)
            else:
                image_attention_mask = torch.zeros((batch_size, image_seq_len), dtype=torch.long, device=self.device)

            full_attention_mask = torch.cat([image_attention_mask, attention_mask], dim=1)

        # 生成
        generated_ids = self.model.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            max_new_tokens=2048,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )

        input_len = full_attention_mask.shape[1]
        #new_tokens = generated_ids[:, input_len:]
        if generated_ids.shape[1] > input_len:
            # 如果返回长度大于输入长度，说明包含了输入，需要切片
            new_tokens = generated_ids[:, input_len:]
        else:
            # 如果返回长度小于等于输入长度，说明只返回了新生成的 token
            new_tokens = generated_ids

        generated_text = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]

        return generated_text


class APIModelInference:
    def __init__(self, model_name, api_key=None, base_url="https://openrouter.ai/api/v1"):
        """
        初始化 OpenRouter API 客户端
        Args:
            model_name: 模型标识，例如 "openai/gpt-4o", "google/gemini-flash-1.5"
            api_key: OpenRouter API Key (如果不填，会尝试读取环境变量 OPENROUTER_API_KEY)
            base_url: API 端点
        """
        self.model_name = model_name
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        )
        print(f"Initialized API Model: {self.model_name}")

    def _encode_image_to_base64(self, image_path):
        """将本地图片转换为 Base64 字符串"""
        if not image_path or not os.path.exists(image_path):
            return None

        # 读取图片并转换格式（确保是 RGB）
        image = Image.open(image_path).convert("RGB")
        max_size = 896
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = tuple([int(x * ratio) for x in image.size])
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)

        buffered = BytesIO()
        image.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return f"data:image/jpeg;base64,{img_str}"

    def predict(self, image_path=None, text_description=None):
        """
        调用 API 进行推理
        """
        # 1. 构建 Prompt (复用原有的模板逻辑)
        if image_path and text_description:
            text_prompt = API_MIXED_PROMPT_TEMPLATE.format(description=text_description)
            has_image = True
        elif image_path:
            text_prompt = API_IMAGE_PROMPT
            has_image = True
        elif text_description:
            text_prompt = API_TEXT_PROMPT_TEMPLATE.format(description=text_description)
            has_image = False
        else:
            return "Error: No input provided"

        # 2. 构建 OpenAI 格式的消息体
        messages = []

        # 用户消息内容
        user_content = []

        # 如果有图片，添加图片部分
        if has_image:
            base64_image = self._encode_image_to_base64(image_path)
            if base64_image:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": base64_image}
                })

        # 添加文本部分
        user_content.append({
            "type": "text",
            "text": text_prompt
        })

        messages.append({
            "role": "user",
            "content": user_content
        })

        # 3. 发送请求
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=1024,  # CAD JSON 可能较长
                temperature=0.0,  # 保持确定性输出
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"API Call Failed: {str(e)}"

