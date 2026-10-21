import glob
import json
import math
import re
import os
from collections import Counter

import numpy as np
import trimesh
from scipy.spatial.distance import cdist


# ==========================
# 数据加载辅助函数
# ==========================

def load_sample_data_by_variant(uid, image_root, json_root, text_root):
    if len(uid) < 2:
        return None, None, None, f"Invalid UID format: {uid}", "No Valid Input"

    variant = uid[0]
    base_uid = uid[1:]
    canonical_uid = "0" + base_uid

    # 1. Ground Truth
    gt_json_path = os.path.join(json_root, f"{canonical_uid}.json")
    if not os.path.exists(gt_json_path):
        return None, None, None, f"GT JSON not found: {gt_json_path}", "No Valid Input"

    with open(gt_json_path, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)
    ground_truth = json.dumps(gt_data, ensure_ascii=False)


    image_variants = ['0', '4']  # 需要完整图
    partial_images_variants = ['1', '5']  # 需要残缺图
    text_variants = ['2', '4']  # 需要完整文本
    partial_text_variants = [ '3', '5']  # 需要残缺文本

    image_path = None
    text_content = None
    mode = ""

    # 3. 加载图像
    target_image_uid = None

    if variant in image_variants:
        target_image_uid = "0" + base_uid
    elif variant in partial_images_variants:
        target_image_uid = "1" + base_uid

    print(f"  [DEBUG] UID={uid}, variant='{variant}', target_image_uid={target_image_uid}")

    if target_image_uid:
        image_path_pattern = os.path.join(image_root, f"{target_image_uid}.*")
        found_files = glob.glob(image_path_pattern)
        if found_files:
            image_path = found_files[0]
        else:
            print(f"  [DEBUG] 未找到图像文件: {image_path_pattern}")

    # 4. 加载文本
    target_text_uid = None

    if variant in text_variants:
        target_text_uid = "0" + base_uid
    elif variant in partial_text_variants:
        target_text_uid = "1" + base_uid

    if target_text_uid:
        text_path = os.path.join(text_root, f"{target_text_uid}.json")
        if os.path.exists(text_path):
            with open(text_path, 'r', encoding='utf-8') as f:
                text_data = json.load(f)

            if isinstance(text_data, dict) and 'output' in text_data:
                text_content = text_data['output']
            elif isinstance(text_data, list) or isinstance(text_data, dict):
                text_content = json.dumps(text_data, ensure_ascii=False)
            else:
                text_content = str(text_data)
        else:
            print(f"  [DEBUG] 文本文件不存在: {text_path}")

    # 5. 确定模式
    if image_path and text_content:
        mode = "Mixed (Image + Text)"
    elif image_path:
        mode = "Image Only"
    elif text_content:
        mode = "Text Only"
    else:
        mode = "No Valid Input"

    return image_path, text_content, ground_truth, None, mode
# ============================================================
# 1. 指标计算工具
# ============================================================

def compute_jsd(gt_mesh, pred_mesh, grid_size=28, num_samples=10000):
    """计算 Jensen-Shannon Divergence"""
    if gt_mesh is None or pred_mesh is None: return 1.0
    try:
        # 确保是 Trimesh 对象，如果是 Scene 则取并集
        if isinstance(gt_mesh, trimesh.Scene): gt_mesh = gt_mesh.dump(concatenate=True)
        if isinstance(pred_mesh, trimesh.Scene): pred_mesh = pred_mesh.dump(concatenate=True)

        gt_pts = trimesh.sample.sample_surface(gt_mesh, num_samples)[0]
        pred_pts = trimesh.sample.sample_surface(pred_mesh, num_samples)[0]

        all_pts = np.vstack([gt_pts, pred_pts])
        min_bound = all_pts.min(axis=0)
        max_bound = all_pts.max(axis=0)
        range_bound = max_bound - min_bound
        range_bound[range_bound == 0] = 1

        gt_norm = (gt_pts - min_bound) / range_bound
        pred_norm = (pred_pts - min_bound) / range_bound

        def points_to_histogram(pts, grid_size):
            indices = (pts * (grid_size - 1)).astype(int)
            grid = np.zeros((grid_size, grid_size, grid_size))
            np.add.at(grid, (indices[:, 0], indices[:, 1], indices[:, 2]), 1)
            return grid.flatten()

        p = points_to_histogram(gt_norm, grid_size) + 1e-10
        q = points_to_histogram(pred_norm, grid_size) + 1e-10
        p = p / p.sum()
        q = q / q.sum()
        m = 0.5 * (p + q)

        def kl_div(a, b):
            return np.sum(a * np.log(a / b))

        jsd = 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)
        return jsd
    except Exception as e:
        print(f"JSD Error: {e}")
        return 1.0


def compute_mcd(gt_mesh, pred_mesh, num_samples=10000 ):
    """计算 Chamfer Distance"""
    if gt_mesh is None or pred_mesh is None: return float('inf')
    try:
        # 处理 Scene
        if isinstance(gt_mesh, trimesh.Scene): gt_mesh = gt_mesh.dump(concatenate=True)
        if isinstance(pred_mesh, trimesh.Scene): pred_mesh = pred_mesh.dump(concatenate=True)

        # === 关键改进：中心化与归一化 ===
        # 1. 将 GT 和 Pred 都移动到世界原点
        gt_mesh.vertices -= gt_mesh.centroid
        pred_mesh.vertices -= pred_mesh.centroid

        # 2. 缩放到单位包围盒 (Scale = 1.0)
        # 这样 MCD 的值就会在 0 ~ 1 之间，不受模型原始尺寸（米/毫米）影响
        scale = max(gt_mesh.extents.max(), 1e-6)
        gt_mesh.vertices /= scale

        scale_pred = max(pred_mesh.extents.max(), 1e-6)
        pred_mesh.vertices /= scale_pred

        # 3. 增加采样点数 (例如 10万)，让点云更致密，MCD 更接近 0
        gt_pts = trimesh.sample.sample_surface(gt_mesh, num_samples)[0]
        pred_pts = trimesh.sample.sample_surface(pred_mesh, num_samples)[0]

        dists = cdist(gt_pts, pred_pts, metric='euclidean')
        dist1 = np.min(dists, axis=1)
        dist2 = np.min(dists, axis=0)
        cd = (np.mean(dist1) + np.mean(dist2)) / 2.0
        return cd
    except Exception as e:
        print(f"MCD Error: {e}")
        return float('inf')


def compute_cad_specific_metrics(gt_data, pred_data):
    """
    计算 CAD 特有的结构化与几何指标
    """
    metrics = {
        "json_valid": 0.0,
        "feature_type_acc": 0.0,
        "coord_mae": -1.0,
        "param_mae": -1.0,
        "feature_count_diff": -1,
    }

    # 0. 基础校验：如果数据存在，则视为 JSON 有效
    if gt_data is not None and pred_data is not None:
        metrics["json_valid"] = 1.0
    else:
        return metrics  # 如果数据无效，直接返回默认值

    # 1. 特征数量差异
    gt_len = len(gt_data) if isinstance(gt_data, list) else 1
    pred_len = len(pred_data) if isinstance(pred_data, list) else 1
    metrics["feature_count_diff"] = abs(gt_len - pred_len)

    # 如果不是列表，包装成列表统一处理
    if not isinstance(gt_data, list): gt_data = [gt_data]
    if not isinstance(pred_data, list): pred_data = [pred_data]

    matched_types = 0
    coord_errors = []
    param_errors = []
    param_keys_matched = 0
    param_keys_total = 0

    min_len = min(len(gt_data), len(pred_data))

    if min_len == 0:
        # 如果长度为0，无法比较特征，但只要都是空列表，结构也算匹配
        if len(gt_data) == 0 and len(pred_data) == 0:
            metrics["structure_match"] = 1.0
        return metrics

    for i in range(min_len):
        gt_feat = gt_data[i]
        pred_feat = pred_data[i]

        # 2.1 特征类型准确率
        gt_type = gt_feat.get("feature_type", "")
        pred_type = pred_feat.get("feature_type", "")
        if gt_type == pred_type:
            matched_types += 1

        # 2.2 坐标误差
        try:
            gt_pnt = gt_feat.get("start_pnt", {})
            pred_pnt = pred_feat.get("start_pnt", {})

            dx = float(gt_pnt.get("X", 0)) - float(pred_pnt.get("X", 0))
            dy = float(gt_pnt.get("Y", 0)) - float(pred_pnt.get("Y", 0))
            dz = float(gt_pnt.get("Z", 0)) - float(pred_pnt.get("Z", 0))

            dist = math.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
            coord_errors.append(dist)
        except (ValueError, TypeError, AttributeError):
            coord_errors.append(float('inf'))

        # 2.3 参数误差
        gt_msg = gt_feat.get("feature_message", {})
        pred_msg = pred_feat.get("feature_message", {})

        # 计算参数键的一致性
        gt_keys = set(gt_msg.keys())
        pred_keys = set(pred_msg.keys())

        # 记录参数结构匹配情况
        param_keys_total += len(gt_keys)
        param_keys_matched += len(gt_keys.intersection(pred_keys))

        for key in gt_msg:
            if key in pred_msg:
                try:
                    val_gt = float(gt_msg[key])
                    val_pred = float(pred_msg[key])
                    param_errors.append(abs(val_gt - val_pred))
                except ValueError:
                    pass

    # 汇总统计
    metrics["feature_type_acc"] = matched_types / min_len

    if coord_errors:
        # 过滤掉无穷大值求平均，或者保留无穷大以示错误
        finite_coords = [e for e in coord_errors if e != float('inf')]
        if finite_coords:
            metrics["coord_mae"] = sum(finite_coords) / len(finite_coords)
        else:
            metrics["coord_mae"] = float('inf')

    if param_errors:
        metrics["param_mae"] = sum(param_errors) / len(param_errors)

    return metrics

def extract_json_content(text):
    """
    尝试从模型的回复中提取合法的 JSON 字符串。
    处理 Markdown 代码块 (```json ... ```) 和无关的前缀后缀。
    """
    text = text.strip()

    if "```" in text:
        pattern = r"```(?:json)?(.*?)```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            text = match.group(1).strip()

    try:
        # json.loads 可能因为单引号报错，这里主要靠定位 {}
        start_idx = text.find('{')
        end_idx = text.rfind('}')

        if start_idx != -1 and end_idx != -1:
            text = text[start_idx: end_idx + 1]
    except Exception:
        pass

    return text
# ==========================
# 相似度计算工具函数
# ==========================
def normalize_answer(s):
    """
    标准化字符串：去除标点、转小写、去除冠词
    """

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(r'!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1_score(gold_text, pred_text):
    """
    计算 Token-level F1 Score (不去重版本)
    """
    gold_toks = normalize_answer(gold_text).split()
    pred_toks = normalize_answer(pred_text).split()

    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())

    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks), int(gold_toks == pred_toks), int(gold_toks == pred_toks)

    if num_same == 0:
        return 0, 0, 0

    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def compute_param_accuracy(gt_json, pred_json):
    """
    计算参数完全匹配的准确率
    对应文献中的 Accuracy
    """
    # 尝试解析 JSON
    try:
        gt_data = json.loads(gt_json) if isinstance(gt_json, str) else gt_json
        pred_data = json.loads(pred_json) if isinstance(pred_json, str) else pred_json
    except:
        return 0.0

    # 确保是列表
    if not isinstance(gt_data, list): gt_data = [gt_data]
    if not isinstance(pred_data, list): pred_data = [pred_data]

    correct_count = 0
    total_params = 0

    # 简化版：按索引顺序对比 (严谨做法应使用匈牙利匹配)
    for i in range(min(len(gt_data), len(pred_data))):
        gt_feat = gt_data[i]
        pred_feat = pred_data[i]

        # 1. 类型必须一致
        if gt_feat.get('feature_type') != pred_feat.get('feature_type'):
            continue  # 类型都错了，参数肯定不对

        # 2. 比较所有参数
        gt_msg = gt_feat.get('feature_message', {})
        pred_msg = pred_feat.get('feature_message', {})

        match = True
        for k, v in gt_msg.items():
            # 数值比较 (允许极小误差)
            if k in pred_msg:
                if abs(float(v) - float(pred_msg[k])) > 1e-4:
                    match = False
                    break
            else:
                match = False
                break

        # 3. 比较坐标 (start_pnt)
        if match:
            gt_pnt = gt_feat.get('start_pnt', {})
            pred_pnt = pred_feat.get('start_pnt', {})
            for axis in ['X', 'Y', 'Z']:
                if axis in gt_pnt:
                    if axis not in pred_pnt or abs(gt_pnt[axis] - pred_pnt[axis]) > 1e-4:
                        match = False
                        break

        if match:
            correct_count += 1

    return correct_count / len(gt_data) if len(gt_data) > 0 else 0.0

