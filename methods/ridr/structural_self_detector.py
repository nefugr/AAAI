import os
import json
import random
import argparse
from typing import Dict, Optional, Tuple, List

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_recall_curve,
    roc_curve,
    auc as sk_auc,
)
from sklearn.model_selection import train_test_split

import seaborn as sns
sns.set_theme(style="whitegrid")
HAS_SEABORN = True

"""
结构化自检检测器（Structural Self Detector / RIDR）
------------------------------------------------
核心思路：
1. 使用重写模型将输入文本改写，构造“原文 vs 改写文”对；
2. 使用观察者 LLM 提取各层各 token 的隐藏状态；
3. 将隐藏状态转换为三维动力学张量：
   - depth 方向相似度：同 token 在相邻层之间的变化；
   - time 方向相似度：同层在相邻 token 之间的变化；
4. 用编码器（CNN/Axial/None）编码该网格特征；
5. 通过 matcher 软对齐原文/改写文并计算残差响应场；
6. 通过可分离池化得到响应向量，在该空间上做 Fisher 判别。

训练设计（一体化）：
- 损失 = BCE + λ · 有界 Fisher 项（类内散度占比 σ_w²/(σ_w²+Δμ²) ∈ (0,1)），
  目标有下界，训练收敛到平台期而非无限锐化；
- 学习率余弦退火到 0，训练在固定预算内“自然停止”；
- 收敛后在全量训练特征上闭式拟合 Fisher 判别方向与阈值（LDA），
  最终判别器不依赖训练末尾若干 batch 的在线统计，无需 checkpoint 挑选。

本文件包含完整的训练/评估/可视化流水线，并兼容缓存机制（.npz）。
"""


EPS = 1e-8


# =========================================================
# 0. Utils (完全保留原样)
# =========================================================
def set_seed(seed: int = 42):
    """设置全局随机种子，尽量保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _label_from_value(value) -> Optional[int]:
    """
    将多种标签表达统一映射到二分类标签：
    - 0: Human / Original
    - 1: AI / Rewritten
    若无法识别则返回 None。
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return int(value)
    token = str(value).strip().lower()
    if not token:
        return None
    if token in {"0", "human", "real", "original"}:
        return 0
    if token in {"1", "ai", "llm", "gpt", "chatgpt", "machine", "generated", "rewrite", "rewritten"}:
        return 1
    if "human" in token:
        return 0
    if any(x in token for x in ("ai", "llm", "gpt", "chatgpt", "generated", "rewritten")):
        return 1
    return None


def parse_label(item: Dict) -> Optional[int]:
    """
    从一条样本字典中解析标签，带有优先级策略：
    1. 显式标签字段（label/class/target）优先；
    2. 兼容旧字段 source；
    3. 最后兜底看模型类型字段（llm_type/model_type）。
    """
    # 优先使用显式标签，避免被 llm_type 等字段误导
    for k in ("label", "Label", "class", "Class", "target", "Target"):
        if k in item:
            lbl = _label_from_value(item.get(k))
            if lbl is not None:
                return lbl

    # 兼容旧字段
    for k in ("Source", "source"):
        lbl = _label_from_value(item.get(k))
        if lbl is not None:
            return lbl

    # 兜底：仅当没有显式标签时才参考模型类型字段
    for k in ("llm_type", "LLM_Type", "model_type", "Model_Type"):
        lbl = _label_from_value(item.get(k))
        if lbl is not None:
            return lbl
    return None


def _first_non_empty_text(item: Dict, keys: List[str]) -> str:
    """按给定 key 顺序返回第一个非空字符串；若都为空则返回空串。"""
    for k in keys:
        v = item.get(k, "")
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def load_data_file(data_path: str):
    """
    读取数据文件并返回原始对象。
    支持：
    - .json: 标准 JSON（list/dict）
    - .jsonl/.ndjson: 每行一个 JSON 对象
    """
    suffix = os.path.splitext(data_path)[1].lower()
    if suffix in {".jsonl", ".ndjson"}:
        items = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    items.append(obj)
        return items

    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_labeled_texts(item: Dict) -> List[Tuple[str, int]]:
    """
    从原始样本中提取 (text, label) 列表。

    支持两种格式：
    1. 单文本 + 显式标签（例如 text + label）；
    2. 成对字段（original/human 与 rewritten/ai），分别映射为 0/1。
    """
    out: List[Tuple[str, int]] = []
    label = parse_label(item)
    single_text = _first_non_empty_text(
        item,
        ["Original_Text", "original_text", "text", "Text", "content", "Content"],
    )
    if label is not None and single_text:
        out.append((single_text, label))
        return out

    human_text = _first_non_empty_text(
        item,
        ["original", "human_text", "Human_Text", "human", "reference_text", "gold_text"],
    )
    ai_text = _first_non_empty_text(
        item,
        ["rewritten", "ai_text", "llm_text", "generated", "output_text", "model_text"],
    )
    if human_text:
        out.append((human_text, 0))
    if ai_text:
        out.append((ai_text, 1))
    return out


def normalize_data_items(data_obj) -> List[Dict]:
    """
    统一不同数据文件结构为 List[Dict]：
    - list[dict] 直接返回；
    - dict 中的 data/items/records/samples 作为样本列表；
    - original/rewritten 两列并行列表会被按索引拼回样本字典；
    - 其他 dict 退化为单样本列表。
    """
    if isinstance(data_obj, list):
        return [x for x in data_obj if isinstance(x, dict)]
    if isinstance(data_obj, dict):
        for key in ("data", "items", "records", "samples"):
            nested = data_obj.get(key)
            if isinstance(nested, list):
                return [x for x in nested if isinstance(x, dict)]

        originals = data_obj.get("original")
        rewrittens = data_obj.get("rewritten")
        if isinstance(originals, list) or isinstance(rewrittens, list):
            n_org = len(originals) if isinstance(originals, list) else 0
            n_rew = len(rewrittens) if isinstance(rewrittens, list) else 0
            n = max(n_org, n_rew)
            items: List[Dict] = []
            for i in range(n):
                item = {}
                if isinstance(originals, list) and i < n_org:
                    item["original"] = originals[i]
                if isinstance(rewrittens, list) and i < n_rew:
                    item["rewritten"] = rewrittens[i]
                items.append(item)
            return items
        return [data_obj]
    return []


def safe_auc(y_true, y_score):
    """在标签单一时返回 0.5，避免 roc_auc_score 报错。"""
    return float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) >= 2 else 0.5


def tpr_at_fpr(y_true, y_score, target_fpr=0.05):
    """计算指定 FPR 阈值下的最大 TPR（常用于检测任务的低误报评估）。"""
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.where(fpr <= target_fpr)[0]
    return float(np.max(tpr[valid])) if len(valid) > 0 else 0.0


def best_f1_threshold(y_true, y_score):
    """在 PR 曲线上搜索使 F1 最大的阈值。"""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1s = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    idx = int(np.argmax(f1s))
    return float(thresholds[idx]), float(f1s[idx])


def evaluate_scores(y_true, y_score, threshold=None):
    """
    统一计算评估指标：
    - AUC / F1 / ACC / TPR@5%FPR
    - 若 threshold 未指定，则自动使用最佳 F1 阈值。
    """
    if threshold is None:
        threshold, _ = best_f1_threshold(y_true, y_score)
    pred = (y_score >= threshold).astype(int)
    return {
        "AUC": safe_auc(y_true, y_score),
        "F1": float(f1_score(y_true, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "ACC": float(accuracy_score(y_true, pred)),
        "TPR@5%FPR": tpr_at_fpr(y_true, y_score, 0.05),
        "threshold": float(threshold),
    }


def infer_model_input_device(model: nn.Module, fallback_device: str = "cpu") -> torch.device:
    """
    推断模型参数所在设备，用于把输入张量搬到同一 device。
    当模型无参数（极少见）时使用 fallback_device。
    """
    if fallback_device == "auto":
        fallback_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device(fallback_device)



# =========================================================
# 1. Rewriter (完全保留原样)
# =========================================================
class RewriteGenerator:
    """
    使用因果语言模型将输入文本批量改写（语义不变、表达变化）。

    作用：
    - 为后续“原文 vs 改写文”结构差异建模提供锚点；
    - 强制检测器学习更稳健的结构信号，而非表面词汇。
    """
    def __init__(self, model_name: str, device: str = "cuda", max_input_length: int = 512, max_new_tokens: int = 256, do_sample: bool = False, temperature: float = 0.8, top_p: float = 0.95,
                 prompt_style: str = "paraphrase", use_chat_template: bool = False):
        # 输入截断长度，避免超长文本导致显存过高。
        self.max_input_length = max_input_length
        # 生成长度上限，防止模型无限续写。
        self.max_new_tokens = max_new_tokens
        # 采样参数（可用于提升改写多样性）。
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        # [新增] 改写策略与对话模板开关；默认 paraphrase + 裸提示，完全复刻旧行为。
        self.prompt_style = prompt_style
        self.use_chat_template = use_chat_template
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
        if device == "auto":
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if device != "auto":
            self.model.to(device)
        self.model.eval()
        self.input_device = infer_model_input_device(self.model, device)

    # [新增] 改写指令文本（按 prompt_style 切换）。
    def _instruction(self, text: str) -> str:
        if self.prompt_style == "neutral":
            # 中性百科风格强归一：抹去个人化表达/语气，逼近"规范"写法，意在拉大人/AI 残差差距。
            return ("Rewrite the following text in a neutral, encyclopedic style. Preserve all factual content and meaning, "
                    "but remove any idiosyncratic phrasing, personal voice, or stylistic quirks, using plain standard wording "
                    "and conventional sentence structure.\n\n"
                    f"Text:\n{text}\n\nRewritten text:")
        if self.prompt_style == "concise":
            # 干净改写：强约束"只输出改写、长度相当、无解释"，压掉元评论(65-80%)与扩写→少截断。
            # 配合 --rewrite_chat_template 用于 instruct 模型。
            return ("Paraphrase the text below using different wording and sentence structure while keeping the "
                    "exact same meaning and roughly the same length. Output ONLY the paraphrase itself — no preamble, "
                    "no notes, no commentary, no quotation marks.\n\n"
                    f"Text:\n{text}\n\nParaphrase:")
        if self.prompt_style == "faithful":
            # 忠实 + 无元评论 + 不压缩：给字数锚点只堵死"缩短"(压缩会破坏软对齐→残差噪声)，
            # 允许自然扩写；不强制改动量(改动量应由模型对文本的自然响应决定=信号)。
            # 配合 --rewrite_chat_template（instruct 模型必须，否则产元评论）。
            n_words = max(1, len(text.split()))
            return (f"Rewrite the text below as a faithful paraphrase that preserves the exact meaning and every detail.\n"
                    f"Keep it about the same length as the original (~{n_words} words); do NOT shorten it.\n"
                    f"Write ONLY the paraphrase — no preamble, notes, or commentary.\n\n"
                    f"Original text:\n{text}")
        # 默认 paraphrase（原文）
        return ("Paraphrase the following text using noticeably different wording and sentence structure "
                "while preserving the original meaning.\n\n"
                f"Text:\n{text}\n\nRewritten text:")

    def build_prompt(self, text: str) -> str:
        """构造改写提示词。use_chat_template=True 时走 instruct 对话模板。"""
        instr = self._instruction(text)
        if self.use_chat_template:
            msgs = [{"role": "user", "content": instr}]
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return instr

    @torch.no_grad()
    def rewrite_batch(self, texts: List[str]) -> List[str]:
        """
        批量改写文本。

        返回值与输入等长；若某条解码为空，回退为原文，保证流程稳定。
        """
        if not texts: return []
        prompts = [self.build_prompt(t) for t in texts]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_input_length)
        inputs = {k: v.to(self.input_device) for k, v in enc.items()}
        gen_kwargs = dict(max_new_tokens=self.max_new_tokens, do_sample=self.do_sample, use_cache=True, pad_token_id=self.tokenizer.eos_token_id)
        if self.do_sample:
            gen_kwargs.update(dict(temperature=self.temperature, top_p=self.top_p))
        outputs = self.model.generate(**inputs, **gen_kwargs)
        input_len = inputs["input_ids"].shape[1]
        return [self.tokenizer.decode(out[input_len:], skip_special_tokens=True).strip() or t for out, t in zip(outputs, texts)]

    @torch.no_grad()
    def rewrite_batch_k(self, texts: List[str], k: int) -> List[List[str]]:
        """对每条文本生成 K 个改写，返回 List[List[str]]（每条一个长度为 K 的列表）。
        K>1 时强制开启采样以保证多个改写之间有差异；解码为空回退原文。"""
        if not texts:
            return []
        if k <= 1:
            return [[r] for r in self.rewrite_batch(texts)]
        prompts = [self.build_prompt(t) for t in texts]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_input_length)
        inputs = {kk: v.to(self.input_device) for kk, v in enc.items()}
        gen_kwargs = dict(max_new_tokens=self.max_new_tokens, do_sample=True, use_cache=True,
                          pad_token_id=self.tokenizer.eos_token_id, num_return_sequences=k,
                          temperature=self.temperature, top_p=self.top_p)
        outputs = self.model.generate(**inputs, **gen_kwargs)
        input_len = inputs["input_ids"].shape[1]
        dec = [self.tokenizer.decode(o[input_len:], skip_special_tokens=True).strip() for o in outputs]
        # generate 以 [b0k0, b0k1, ..., b1k0, ...] 顺序返回 B*K 行，按样本重新分组。
        res = []
        for bi, t in enumerate(texts):
            grp = [(g or t) for g in dec[bi * k:(bi + 1) * k]]
            res.append(grp)
        return res


# =========================================================
# 2. 3D dynamics tensor extractor (完全保留原样)
# =========================================================
class DynamicsTensorExtractor:
    """
    从观察者 LLM 的隐藏状态中提取“时间-深度”动力学网格特征。

    输出每条样本：
    - tensor: [T, L, 2]
      第 0 通道为 depth 相似度（跨层）
      第 1 通道为 time  相似度（跨 token）
    - mask:   [T]，标记有效 token 位置
    """
    def __init__(self, observer_model_name: str, device: str = "cuda", max_length: int = 512, map_max_tokens: int = 256):
        self.max_length = max_length
        self.map_max_tokens = map_max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(observer_model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
        if device == "auto":
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(observer_model_name, **kwargs)
        if device != "auto":
            self.model.to(device)
        self.model.eval()
        self.input_device = infer_model_input_device(self.model, device)

    @torch.no_grad()
    def compute_3d_tensor_batch(self, texts: List[str]) -> List[Optional[Dict]]:
        """
        批量计算动力学张量。

        关键步骤：
        1. 拿到每层隐藏状态 hidden_states[1:]（跳过 embedding 层）；
        2. 构建相邻层、相邻 token 的余弦相似度；
        3. 拼成 [T, L, 2]，并按 map_max_tokens 做 padding 截断。
        """
        if not texts: return []
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length)
        inputs = {k: v.to(self.input_device) for k, v in enc.items()}
        outputs = self.model(**inputs, output_hidden_states=True, use_cache=False)
        seq_lens = enc["attention_mask"].sum(dim=1)
        results = []
        for b in range(len(texts)):
            t_valid = int(seq_lens[b].item())
            # 至少需要 2 个 token 才能构造“相邻 token”关系。
            if t_valid < 2:
                results.append(None)
                continue
            keep_t = min(t_valid, self.map_max_tokens + 1)
            h_layers = [layer[b, :keep_t, :].float() for layer in outputs.hidden_states[1:]]
            h = torch.stack(h_layers, dim=0)
            t_dim = h.shape[1]
            if t_dim < 2:
                results.append(None)
                continue
            # h_curr/h_next_l/h_next_t 形状均为 [L-1, T-1, H]。
            h_curr = h[:-1, :-1, :]
            h_next_l = h[1:, :-1, :]
            h_next_t = h[:-1, 1:, :]
            sim_depth = F.cosine_similarity(h_curr, h_next_l, dim=-1)
            sim_time = F.cosine_similarity(h_curr, h_next_t, dim=-1)
            # 转为 [T-1, L-1, 2]，便于后续把 T 作为主时间轴。
            tensor = torch.stack([sim_depth.transpose(0, 1), sim_time.transpose(0, 1)], dim=-1)
            t_keep = tensor.shape[0]
            l_keep = tensor.shape[1]
            out_t = self.map_max_tokens
            pad_tensor = torch.zeros(out_t, l_keep, 2)
            pad_mask = torch.zeros(out_t)
            pad_tensor[:t_keep] = tensor[:out_t]
            pad_mask[:t_keep] = 1.0
            results.append({"tensor": pad_tensor.cpu().numpy(), "mask": pad_mask.cpu().numpy()})
        return results


# =========================================================
# 3. Cache and dataset (完全保留原样，确保兼容现有.npz)
# =========================================================
def build_or_load_cache(data_path, cache_path, rewrite_generator, extractor, max_samples=-1, rebuild=False, rewrite_batch_size=8, extract_batch_size=8, num_rewrites=1):
    """
    构建或加载缓存，避免重复改写和特征提取。

    缓存字段：
    - X_orig, X_rew: [N, T, L, 2]
    - M_orig, M_rew: [N, T]
    - labels:        [N]
    """
    if os.path.exists(cache_path) and not rebuild:
        print(f"[Cache] Load from: {cache_path}")
        obj = np.load(cache_path, allow_pickle=True)
        out = {k: obj[k] for k in obj.files}
        if "labels" in out:
            labels = out["labels"]
            n_h = int((labels == 0).sum())
            n_ai = int((labels == 1).sum())
            print(f"[Cache] Label distribution -> Human: {n_h}, AI: {n_ai}, Total: {len(labels)}")
        return out
    data_items = normalize_data_items(load_data_file(data_path))
    valid_items = []
    for item in data_items:
        valid_items.extend(extract_labeled_texts(item))
    if not valid_items:
        raise ValueError(
            f"No valid labeled samples found in {data_path}. "
            "Expected fields like (text + label) or (original + rewritten)."
        )
    if max_samples > 0 and len(valid_items) > max_samples:
        # 采样上限而非头部截断，避免“按文件顺序导致单类别”
        labels_all = np.array([lbl for _, lbl in valid_items], dtype=np.int64)
        uniq = np.unique(labels_all)
        if len(uniq) >= 2 and max_samples >= len(uniq):
            rng = np.random.RandomState(42)
            selected_idx = []
            n_total = len(valid_items)
            counts = {int(c): int((labels_all == c).sum()) for c in uniq}
            quotas = {c: max(1, int(round(max_samples * counts[c] / n_total))) for c in counts}
            q_sum = sum(quotas.values())

            while q_sum > max_samples:
                c = max((k for k in quotas if quotas[k] > 1), key=lambda k: quotas[k], default=None)
                if c is None:
                    break
                quotas[c] -= 1
                q_sum -= 1

            while q_sum < max_samples:
                c = max((k for k in quotas if quotas[k] < counts[k]), key=lambda k: counts[k] - quotas[k], default=None)
                if c is None:
                    break
                quotas[c] += 1
                q_sum += 1

            for c in uniq:
                pool = np.where(labels_all == c)[0]
                k = min(int(quotas[int(c)]), int(pool.size))
                if k > 0:
                    selected_idx.extend(rng.choice(pool, size=k, replace=False).tolist())
            # 最终打乱，避免类别按块出现影响后续 DataLoader 分布。
            rng.shuffle(selected_idx)
            valid_items = [valid_items[i] for i in selected_idx]
        else:
            # 单类别或样本上限过小，回退为随机采样
            rng = np.random.RandomState(42)
            selected_idx = rng.choice(len(valid_items), size=max_samples, replace=False)
            valid_items = [valid_items[int(i)] for i in selected_idx]
    texts_orig_raw = [x[0] for x in valid_items]
    labels_raw = [x[1] for x in valid_items]
    n_h_raw = int(sum(1 for x in labels_raw if x == 0))
    n_ai_raw = int(sum(1 for x in labels_raw if x == 1))
    print(f"[Build Cache] Raw label distribution -> Human: {n_h_raw}, AI: {n_ai_raw}, Total: {len(labels_raw)}")

    if rewrite_generator is not None and torch.cuda.is_available():
        rewrite_dev = infer_model_input_device(rewrite_generator.model, "cpu")
        if rewrite_dev.type != "cuda":
            rewrite_generator.model.to("cuda")
            rewrite_generator.input_device = infer_model_input_device(rewrite_generator.model, "cuda")
            torch.cuda.empty_cache()
            
    K = max(1, int(num_rewrites))
    print(f"[Build Cache] Step 1/2: Rewriting (num_rewrites={K})...")
    texts_rew_k_raw = []  # List[List[str]]，每条文本对应 K 个改写
    for i in tqdm(range(0, len(texts_orig_raw), rewrite_batch_size)):
        batch = texts_orig_raw[i:i + rewrite_batch_size]
        try:
            texts_rew_k_raw.extend(rewrite_generator.rewrite_batch_k(batch, K))
        except Exception:
            # 改写失败时回退原文，确保流程不中断。
            texts_rew_k_raw.extend([[b] * K for b in batch])

    if rewrite_generator is not None and torch.cuda.is_available():
        rewrite_generator.model.to("cpu")
        rewrite_generator.input_device = torch.device("cpu")
        torch.cuda.empty_cache()

    texts_orig, texts_rew_k, labels_list = [], [], []
    for o, rk, l in zip(texts_orig_raw, texts_rew_k_raw, labels_raw):
        # 仅当 K 个改写全部与原文相同才丢弃（K=1 时与旧逻辑等价）。
        if not all(o.strip() == r.strip() for r in rk):
            texts_orig.append(o)
            texts_rew_k.append(rk)
            labels_list.append(l)
    print(f"[Build Cache] Filtered identical rewrites: kept {len(texts_orig)}/{len(texts_orig_raw)} valid pairs.")
    if not texts_orig:
        raise ValueError(
            "All rewritten texts are identical to originals after filtering. "
            "Try enabling sampling rewrite (--rewrite_do_sample) or check rewrite model outputs."
        )

    print("[Build Cache] Step 2/2: Extracting 3D tensors...")
    x_orig, x_rew, m_orig, m_rew, y_all = [], [], [], [], []
    kept_orig, kept_rew = [], []  # 用于保存改写文本 sidecar
    for i in tqdm(range(0, len(texts_orig), extract_batch_size)):
        b_orig = texts_orig[i:i + extract_batch_size]
        b_rewk = texts_rew_k[i:i + extract_batch_size]   # List[List[str]]
        b_lbl = labels_list[i:i + extract_batch_size]
        res_orig = extractor.compute_3d_tensor_batch(b_orig)
        # 把本批所有 K 个改写拉平一起抽特征，再按样本切回 K 组。
        flat_rew = [r for rk in b_rewk for r in rk]
        res_flat = extractor.compute_3d_tensor_batch(flat_rew)
        for j, (o_dict, rk_texts, lbl) in enumerate(zip(res_orig, b_rewk, b_lbl)):
            if o_dict is None:
                continue
            k_dicts = res_flat[j * K:(j + 1) * K]
            # 要求 K 个改写全部成功，保证可堆叠成定形张量。
            if any(d is None for d in k_dicts):
                continue
            x_orig.append(o_dict["tensor"])
            m_orig.append(o_dict["mask"])
            x_rew.append(np.stack([d["tensor"] for d in k_dicts]))   # [K, T, L, 2]
            m_rew.append(np.stack([d["mask"] for d in k_dicts]))     # [K, T]
            y_all.append(lbl)
            kept_orig.append(b_orig[j])
            kept_rew.append(rk_texts)

    out_dict = {
        "X_orig": np.stack(x_orig), "X_rew": np.stack(x_rew),   # X_rew: [N, K, T, L, 2]
        "M_orig": np.stack(m_orig), "M_rew": np.stack(m_rew),   # M_rew: [N, K, T]
        "labels": np.array(y_all, dtype=np.int64),
    }
    n_h = int((out_dict["labels"] == 0).sum())
    n_ai = int((out_dict["labels"] == 1).sum())
    print(f"[Build Cache] Final label distribution -> Human: {n_h}, AI: {n_ai}, Total: {len(out_dict['labels'])}")
    np.savez_compressed(cache_path, **out_dict)
    # 保存改写文本 sidecar，便于后期人工检查改写质量/定位问题。
    side_path = os.path.splitext(cache_path)[0] + ".rewrites.jsonl"
    with open(side_path, "w", encoding="utf-8") as fside:
        for o, rk, l in zip(kept_orig, kept_rew, y_all):
            fside.write(json.dumps({"label": int(l), "original": o, "rewrites": rk}, ensure_ascii=False) + "\n")
    print(f"[Build Cache] Saved rewrite texts -> {side_path}")
    return out_dict


class ManifoldDataset(Dataset):
    """将缓存中的 numpy 数组封装为 PyTorch Dataset。"""
    def __init__(self, data_dict, split_name="Train", channels="both"):
        self.X_orig = data_dict["X_orig"].astype(np.float32)
        self.X_rew = data_dict["X_rew"].astype(np.float32)
        # Ablation: keep only one dynamics channel (0=depth cross-layer, 1=time cross-token).
        # Slices the cached [.,.,2] field, so channel ablations reuse the same cache.
        if channels == "depth":
            self.X_orig = self.X_orig[..., 0:1]; self.X_rew = self.X_rew[..., 0:1]
        elif channels == "time":
            self.X_orig = self.X_orig[..., 1:2]; self.X_rew = self.X_rew[..., 1:2]
        self.M_orig = data_dict["M_orig"].astype(np.float32)
        self.M_rew = data_dict["M_rew"].astype(np.float32)
        self.labels = data_dict["labels"].astype(np.int64)

        # 兼容旧缓存：旧 X_rew 为 [N,T,L,2]、M_rew 为 [N,T]；统一补上 K=1 维 -> [N,K,T,L,2] / [N,K,T]。
        if self.X_rew.ndim == 4:
            self.X_rew = self.X_rew[:, None]
        if self.M_rew.ndim == 2:
            self.M_rew = self.M_rew[:, None]

        m_orig_expand = self.M_orig[..., None, None]
        m_rew_expand = self.M_rew[..., None, None]
        
        # [核心改动保留]: 彻底废弃 Z-score 标准化。直接保留余弦相似度 [-1, 1]。
        # 这样做是为了保留“相似度绝对值”的判别意义，避免归一化稀释结构强度信息。
        self.X_orig = np.where(m_orig_expand > 0.5, self.X_orig, 0.0)
        self.X_rew = np.where(m_rew_expand > 0.5, self.X_rew, 0.0)
        
        valid_X_orig = self.X_orig[self.M_orig > 0.5]
        print(f"[{split_name}] Raw Cosine Sim Range: Min={valid_X_orig.min():.4f}, Max={valid_X_orig.max():.4f}, Mean={valid_X_orig.mean():.4f}")
        print("--------------------------------------\n")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 返回格式固定为 (原文特征, 原文mask, 改写特征, 改写mask, 标签)。
        return (
            torch.from_numpy(self.X_orig[idx]),
            torch.from_numpy(self.M_orig[idx]),
            torch.from_numpy(self.X_rew[idx]),
            torch.from_numpy(self.M_rew[idx]),
            torch.tensor(self.labels[idx]),
        )


# =========================================================
# 4. Model blocks (高性能 + 聚焦差异提取的优雅架构)
# =========================================================
class CNNEncoderBlock(nn.Module):
    """ 对照组：使用 2D 卷积替代 Transformer 处理 [Time, Layer] 网格特征 """
    def __init__(self, d_model: int):
        super().__init__()
        # 使用 3x3 卷积提取局部的 时间-深度 模式
        self.conv1 = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(d_model)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor):
        # x: [B, T, L, C]
        B, T, L, C = x.shape
        
        # Conv2d 需要的输入维度是 [B, C, H, W] -> 这里也就是 [B, C, T, L]
        h = x.permute(0, 3, 1, 2)
        
        # 第一层卷积与残差
        out = self.conv1(h)
        out = out.permute(0, 2, 3, 1)  # 转回 [B, T, L, C] 做 LayerNorm
        out = self.norm1(out)
        out = self.act(out + x)
        
        # 第二层卷积与残差
        h2 = out.permute(0, 3, 1, 2)
        out2 = self.conv2(h2)
        out2 = out2.permute(0, 2, 3, 1)
        out2 = self.norm2(out2)
        out2 = self.act(out2 + out)
        
        # 掩码掉 Padding 的部分
        final_mask = padding_mask.unsqueeze(-1).unsqueeze(-1)
        out2 = out2.masked_fill(final_mask, 0.0)
        return out2


class AxialTransformerBlock(nn.Module):
    """ 恢复该模块：对 [Time, Layer] 网格进行强大的上下文编码 """
    def __init__(self, d_model: int, nhead: int = 4, dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        self.time_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.time_norm1 = nn.LayerNorm(d_model)
        self.time_norm2 = nn.LayerNorm(d_model)
        self.time_ffn = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model))

        self.depth_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.depth_norm1 = nn.LayerNorm(d_model)
        self.depth_norm2 = nn.LayerNorm(d_model)
        self.depth_ffn = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model))

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor):
        """
        轴向注意力：
        1. 先沿 Time 轴做注意力（每个 Layer 各自建模时间上下文）；
        2. 再沿 Layer 轴做注意力（每个 Token 融合跨层信息）。
        """
        bsz, t_len, l_len, dim = x.shape
        x_time = x.transpose(1, 2).reshape(bsz * l_len, t_len, dim)
        mask_time = padding_mask.repeat_interleave(l_len, dim=0) 
        
        all_padded = mask_time.all(dim=1)
        if all_padded.any():
            # MultiheadAttention 不接受“整行全 mask”，这里放开一个位置避免 NaN。
            mask_time = mask_time.clone()
            mask_time[all_padded, 0] = False 
            
        attn_out, _ = self.time_attn(x_time, x_time, x_time, key_padding_mask=mask_time)
        attn_out = attn_out.masked_fill(mask_time.unsqueeze(-1), 0.0)
        
        x_time = self.time_norm1(x_time + attn_out)
        x_time = self.time_norm2(x_time + self.time_ffn(x_time))
        x_time = x_time.masked_fill(mask_time.unsqueeze(-1), 0.0)
        x = x_time.reshape(bsz, l_len, t_len, dim).transpose(1, 2)

        x_depth = x.reshape(bsz * t_len, l_len, dim)
        attn_out, _ = self.depth_attn(x_depth, x_depth, x_depth)
        x_depth = self.depth_norm1(x_depth + attn_out)
        x_depth = self.depth_norm2(x_depth + self.depth_ffn(x_depth))
        
        out = x_depth.reshape(bsz, t_len, l_len, dim)
        final_mask = padding_mask.unsqueeze(-1).unsqueeze(-1)
        out = out.masked_fill(final_mask, 0.0)
        return out


class StructuralDifferenceMatcher(nn.Module):
    """
    语义对齐与残差模块：包含消融开关，验证交叉注意力的必要性以及额外高阶标量的有效性
    """
    def __init__(self, temperature: float = 8.0, use_cross_attention: bool = True, use_scalar_features: bool = True, only_scalar_features: bool = False):
        super().__init__()
        self.use_cross_attention = use_cross_attention
        self.use_scalar_features = use_scalar_features
        self.only_scalar_features = only_scalar_features
        self.log_temperature = nn.Parameter(torch.tensor(float(np.log(temperature))))

    def align(self, feat_orig: torch.Tensor, feat_rew: torch.Tensor, m_orig: torch.Tensor, m_rew: torch.Tensor):
        # 步骤 1: 语义软对齐（cross-attention），把改写场对齐到原文网格；
        # use_cross_attention=False 时退化为按绝对位置一一对应（消融对照）。
        if not self.use_cross_attention:
            return feat_rew
        q = F.normalize(feat_orig.mean(dim=2), dim=-1)
        k = F.normalize(feat_rew.mean(dim=2), dim=-1)
        sim = torch.matmul(q, k.transpose(1, 2))
        valid_mask = (m_orig[:, :, None] > 0.5) & (m_rew[:, None, :] > 0.5)
        temp = self.log_temperature.exp().clamp(0.5, 50.0)
        logits = (temp * sim).masked_fill(~valid_mask, -1e4)
        weights = torch.softmax(logits, dim=-1)
        weights = (weights * valid_mask.float()) / (weights.sum(dim=-1, keepdim=True) + 1e-8)
        return torch.einsum("bij,bjld->bild", weights, feat_rew)

    def residual(self, feat_orig: torch.Tensor, aligned_rew: torch.Tensor):
        # ==========================================
        # 步骤 2: 计算结构残差与输出特征组装（aligned_rew 可以是单个或 K 次对齐的平均）
        # ==========================================
        # 核心：计算物理残差 (Structural Difference)
        diff = feat_orig - aligned_rew
        if self.only_scalar_features:
            # 消融对照组 2：彻底丢弃 64 维特征，只用 2 个标量 (维度 = 2)
            local_dissim = 1.0 - F.cosine_similarity(feat_orig, aligned_rew, dim=-1).unsqueeze(-1)
            diff_norm = diff.norm(dim=-1, keepdim=True)
            residual_field = torch.cat([local_dissim, diff_norm], dim=-1)
        # 消融逻辑：是否拼接显式的高阶标量
        elif self.use_scalar_features:
            # 计算局部余弦差异 (1 - 余弦相似度)
            local_dissim = 1.0 - F.cosine_similarity(feat_orig, aligned_rew, dim=-1).unsqueeze(-1)
            # 计算残差向量的模长 (L2 Norm)
            diff_norm = diff.norm(dim=-1, keepdim=True)
            
            # 构建最终的残差响应场: 拼接 [1维距离, 64维差异向量, 1维模长] = 66维
            residual_field = torch.cat([local_dissim, diff, diff_norm], dim=-1)
        else:
            # 对照组：仅仅保留最原始的差异向量 (64维)
            residual_field = diff

        return residual_field

    def forward(self, feat_orig: torch.Tensor, feat_rew: torch.Tensor, m_orig: torch.Tensor, m_rew: torch.Tensor):
        # 单改写路径：对齐 + 残差（保持向后兼容）。
        return self.residual(feat_orig, self.align(feat_orig, feat_rew, m_orig, m_rew))

class SeparablePooling(nn.Module):
    """ 恢复该模块：它对特征的降维效果很好 """
    def __init__(self, in_dim: int, out_dim: int, num_layers: int):
        super().__init__()
        self.field_proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))
        self.token_gate = nn.Linear(out_dim, 1)
        self.layer_bias = nn.Parameter(torch.zeros(num_layers))
        self.layer_gate = nn.Linear(out_dim, 1)

    def forward(self, response_field: torch.Tensor, mask_query: torch.Tensor):
        """
        可分离池化：
        - 先做 field 投影；
        - 再分别学习 token 方向注意力与 layer 方向注意力；
        - 最后做双线性加权汇聚得到全局特征向量。
        """
        field = self.field_proj(response_field)
        
        # token_attn: [B, T]
        token_logits = self.token_gate(field.mean(dim=2)).squeeze(-1)
        token_logits = token_logits.masked_fill(mask_query <= 0.5, -1e4)
        token_attn = torch.softmax(token_logits, dim=1) * mask_query.float()
        token_attn = token_attn / (token_attn.sum(dim=1, keepdim=True) + 1e-8)
        
        # layer_attn: [B, L]（叠加全局可学习偏置）
        layer_logits = self.layer_gate(field.mean(dim=1)).squeeze(-1) + self.layer_bias
        layer_attn = torch.softmax(layer_logits, dim=1)
        
        # pooled: [B, D]
        pooled = torch.einsum("bt,btld,bl->bd", token_attn, field, layer_attn)
        return pooled, token_attn


class SEDAHead(nn.Module):
    """ 完全保留，修复后的 SEDAHead 是极佳的分类器 """
    def __init__(self, in_dim: int, proj_dim: int, momentum: float = 0.95, eps: float = 1e-3):
        super().__init__()
        self.preproj = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.momentum = momentum
        self.eps = eps
        self.logit_scale = nn.Parameter(torch.tensor(15.0))

        self.register_buffer("mu0", torch.zeros(proj_dim))
        self.register_buffer("mu1", torch.zeros(proj_dim))
        self.register_buffer("sw", torch.eye(proj_dim))
        self.register_buffer("direction", F.normalize(torch.randn(proj_dim), dim=0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def update_stats(self, z: torch.Tensor, y: torch.Tensor):
        """
        在线更新 Fisher 判别统计量：
        - 两类均值 mu0/mu1；
        - 类内散度矩阵 sw；
        - 最优投影方向 direction = sw^{-1}(mu1 - mu0)。
        """
        mask0, mask1 = y == 0, y == 1
        if mask0.sum() < 2 or mask1.sum() < 2: return

        z0, z1 = z[mask0], z[mask1]
        mu0_b, mu1_b = z0.mean(dim=0), z1.mean(dim=0)
        c0, c1 = z0 - mu0_b, z1 - mu1_b
        cov0 = c0.t().mm(c0) / max(int(z0.size(0) - 1), 1)
        cov1 = c1.t().mm(c1) / max(int(z1.size(0) - 1), 1)
        sw_b = cov0 + cov1

        if int(self.initialized.item()) == 0:
            self.mu0.copy_(mu0_b); self.mu1.copy_(mu1_b)
            self.sw.copy_(sw_b + self.eps * torch.eye(sw_b.size(0), device=sw_b.device))
            self.initialized.fill_(1)
        else:
            mom = self.momentum
            self.mu0.mul_(mom).add_(mu0_b * (1.0 - mom))
            self.mu1.mul_(mom).add_(mu1_b * (1.0 - mom))
            self.sw.mul_(mom).add_(sw_b * (1.0 - mom))

        mean_diff = self.mu1 - self.mu0
        try: direction = torch.linalg.solve(self.sw + self.eps * torch.eye(self.sw.size(0), device=self.sw.device), mean_diff)
        except RuntimeError: direction = mean_diff
        self.direction.copy_(F.normalize(direction, dim=0))

    @torch.no_grad()
    def fit_closed_form(self, z: torch.Tensor, y: torch.Tensor):
        """
        收敛后在全量训练特征上闭式拟合 Fisher 判别（LDA）。

        与 update_stats 的在线 EMA 不同，这里一次性用全部数据求解，
        使最终判别方向/阈值与训练末尾的 batch 顺序无关。
        正则采用尺度自适应收缩：Sw + eps * tr(Sw)/d * I。
        """
        mask0, mask1 = y == 0, y == 1
        assert mask0.sum() >= 2 and mask1.sum() >= 2, "fit_closed_form needs both classes present"
        z0, z1 = z[mask0], z[mask1]
        mu0, mu1 = z0.mean(dim=0), z1.mean(dim=0)
        c0, c1 = z0 - mu0, z1 - mu1
        sw = c0.t().mm(c0) / max(int(z0.size(0) - 1), 1) + c1.t().mm(c1) / max(int(z1.size(0) - 1), 1)
        d = sw.size(0)
        shrink = self.eps * torch.diagonal(sw).sum() / d
        sw_reg = sw + shrink * torch.eye(d, device=sw.device)
        try:
            direction = torch.linalg.solve(sw_reg, mu1 - mu0)
        except RuntimeError:
            direction = mu1 - mu0
        self.mu0.copy_(mu0)
        self.mu1.copy_(mu1)
        self.sw.copy_(sw_reg)
        self.direction.copy_(F.normalize(direction, dim=0))
        self.initialized.fill_(1)

    def forward(self, pooled_feat: torch.Tensor, labels: Optional[torch.Tensor] = None):
        """
        将池化特征映射到判别子空间并输出 logits。

        返回：
        - logits: 二分类 logit
        - projection: 在当前 Fisher 方向上的一维投影（可解释）
        """
        z = F.normalize(self.preproj(pooled_feat), p=2, dim=-1)
        if self.training and labels is not None:
            self.update_stats(z.detach(), labels.detach())
            
        direction = F.normalize(self.direction, dim=0)
        projection = torch.matmul(z, direction)
        
        with torch.no_grad():
            optimal_threshold = torch.dot((self.mu0 + self.mu1) / 2.0, direction)
        
        logits = torch.clamp(self.logit_scale, min=1.0, max=100.0) * (projection - optimal_threshold)
        return logits, projection


class HighPerformanceDifferenceDetector(nn.Module):
    """
    主模型：编码 -> 对齐差分 -> 池化 -> 判别。

    支持多个消融开关：
    - use_rewrite: 是否使用双流（原文+改写）；
    - use_cross_attention: Matcher 中是否做软对齐；
    - use_scalar_features / only_scalar_features: 控制残差特征构成。
    """
    def __init__(self, in_channels: int = 2, d_model: int = 64, response_dim: int = 96, seda_dim: int = 64, num_layers: int = 2, num_depth_layers: int = 31, encoder_type: str = "cnn", use_cross_attention: bool = True, use_rewrite: bool = True, use_scalar_features: bool = True, only_scalar_features: bool = False, use_grad_checkpoint: bool = False):
        super().__init__()
        self.use_rewrite = use_rewrite
        self.use_grad_checkpoint = use_grad_checkpoint
        self.proj = nn.Linear(in_channels, d_model)
        self.encoder_type = encoder_type.lower()

        # 编码器选择
        if self.encoder_type == "cnn":
            self.encoder_layers = nn.ModuleList([CNNEncoderBlock(d_model) for _ in range(num_layers)])
        elif self.encoder_type == "axial":
            self.encoder_layers = nn.ModuleList([AxialTransformerBlock(d_model) for _ in range(num_layers)])
        elif self.encoder_type == "none":
            self.encoder_layers = nn.ModuleList()

        # 如果使用重写参照物，需要 Matcher，且池化层输入维度为 d_model + 2 (包含距离标量)
        if self.use_rewrite:
            self.matcher = StructuralDifferenceMatcher(
                temperature=8.0,
                use_cross_attention=use_cross_attention,
                use_scalar_features=use_scalar_features,
                only_scalar_features=only_scalar_features,
            )
            if only_scalar_features:
                pool_in_dim = 2             # 只有 2 个标量
            elif use_scalar_features:
                pool_in_dim = d_model + 2   # 64 + 2 = 66
            else:
                pool_in_dim = d_model
        else:
            self.matcher = None
            pool_in_dim = d_model

        self.pool = SeparablePooling(in_dim=pool_in_dim, out_dim=response_dim, num_layers=num_depth_layers)
        self.seda = SEDAHead(in_dim=response_dim, proj_dim=seda_dim)

    def forward(self, x_orig, m_orig, x_rew, m_rew, labels=None):
        """
        输入：
        - x_orig: [B, T, L, 2]，m_orig: [B, T]
        - x_rew:  [B, K, T, L, 2]，m_rew: [B, K, T]（K 为改写次数，K=1 等价于旧单改写）
        输出字典包含 logits/projection/token_attn。
        """
        pooled, token_attn = self.pooled_features(x_orig, m_orig, x_rew, m_rew)
        logits, projection = self.seda(pooled, labels=labels)

        return {
            "logits": logits, "projection": projection, "token_attn": token_attn,
            "dummy": torch.zeros(1)
        }

    def pooled_features(self, x_orig, m_orig, x_rew, m_rew):
        """编码 -> 对齐差分 -> 池化，返回 (pooled, token_attn)。
        单独暴露该方法，供收敛后闭式拟合 Fisher 判别头使用。"""
        # 梯度检查点：仅省显存、不改变数值（CNN 路径无 dropout，重算严格等价）。
        use_ckpt = self.use_grad_checkpoint and self.training
        def _encode(feat, pad_mask):
            for block in self.encoder_layers:
                if use_ckpt:
                    feat = torch.utils.checkpoint.checkpoint(block, feat, pad_mask, use_reentrant=False)
                else:
                    feat = block(feat, pad_mask)
            return feat

        # 1. 永远需要提取原始文本特征
        feat_orig = self.proj(x_orig)
        pad_mask_orig = (m_orig == 0)
        feat_orig = _encode(feat_orig, pad_mask_orig)

        # 兼容：若 x_rew 仍是旧的 4D [B,T,L,2]，补上 K=1 维。
        if x_rew.dim() == 4:
            x_rew = x_rew.unsqueeze(1)
            m_rew = m_rew.unsqueeze(1)
        K = x_rew.shape[1]

        if self.use_rewrite:
            # 双流架构：对每个改写各自编码并对齐到原文网格，K 次对齐取平均（期望残差），再算残差场。
            aligned_acc = 0.0
            for k in range(K):
                fr = _encode(self.proj(x_rew[:, k]), (m_rew[:, k] == 0))
                aligned_acc = aligned_acc + self.matcher.align(feat_orig, fr, m_orig, m_rew[:, k])
            aligned_avg = aligned_acc / K
            residual_field = self.matcher.residual(feat_orig, aligned_avg)
        else:
            # 单流架构（消融组）：直接拿原始文本的纹理去猜
            residual_field = feat_orig
        # 2. 池化到定长响应向量
        pooled, token_attn = self.pool(residual_field, m_orig)
        return pooled, token_attn

# =========================================================
# 5. Loss and loops
# =========================================================
def fisher_scatter_loss(projection: torch.Tensor, labels: torch.Tensor):
    """
    有界 Fisher 判别项：类内散度占总散度的比例
        L = σ_w² / (σ_w² + Δμ²) ∈ (0, 1]
    与最大化 Fisher 比 Δμ²/σ_w² 有相同的最优解，但损失有下界且随类别
    分离逐渐饱和——训练收敛到平台期而非无限锐化，停止时刻不再敏感。
    """
    mask0, mask1 = labels == 0, labels == 1
    if mask0.sum() < 2 or mask1.sum() < 2: return projection.new_tensor(0.0)
    p0, p1 = projection[mask0], projection[mask1]
    within = p0.var(unbiased=False) + p1.var(unbiased=False)
    between = (p1.mean() - p0.mean()).pow(2)
    return within / (within + between + 1e-6)

def compute_total_loss(outputs: Dict[str, torch.Tensor], labels: torch.Tensor, lambda_fisher: float):
    """总损失 = BCE + lambda_fisher * 有界 Fisher 项。"""
    logits, projection = outputs["logits"], outputs["projection"]
    bce = F.binary_cross_entropy_with_logits(logits, labels.float())
    fisher = fisher_scatter_loss(projection, labels)
    total = bce + lambda_fisher * fisher
    return total, {"bce": float(bce), "fisher": float(fisher)}


def run_epoch(model, loader, optimizer, device, lambda_fisher, batch_metric_interval: int = 0, scheduler=None):
    """
    单轮训练或验证循环。
    - optimizer 为 None 时自动进入 eval 逻辑；
    - 返回 loss、分数、投影和标签，便于统一评估与可视化。
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_aux = {"bce": 0.0, "fisher": 0.0}
    all_scores, all_labels, all_proj = [], [], []

    for batch_idx, (xo, mo, xr, mr, y) in enumerate(loader, start=1):
        xo, mo, xr, mr, y = xo.to(device), mo.to(device), xr.to(device), mr.to(device), y.to(device)

        with torch.set_grad_enabled(is_train):
            outputs = model(xo, mo, xr, mr, labels=y if is_train else None)
            loss, aux = compute_total_loss(outputs, y, lambda_fisher)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                # 防止梯度爆炸，提升训练稳定性。
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        for k, v in aux.items(): total_aux[k] += v * bs

        all_scores.append(torch.sigmoid(outputs["logits"]).detach().cpu().numpy())
        all_proj.append(outputs["projection"].detach().cpu().numpy())
        all_labels.append(y.detach().cpu().numpy())

        if batch_metric_interval > 0 and (batch_idx % batch_metric_interval == 0 or batch_idx == len(loader)):
            batch_scores = torch.sigmoid(outputs["logits"]).detach().cpu().numpy()
            batch_labels = y.detach().cpu().numpy()
            batch_metrics = evaluate_scores(batch_labels, batch_scores)
            split_name = "Train" if is_train else "Eval"
            print(
                f"  -> [{split_name} Batch {batch_idx:03d}/{len(loader):03d}] "
                f"Loss {loss.item():.4f} | "
                f"AUC {batch_metrics['AUC']:.4f} | "
                f"F1 {batch_metrics['F1']:.4f} | "
                f"ACC {batch_metrics['ACC']:.4f}"
            )

    avg_bce, avg_fisher = total_aux['bce'] / len(loader.dataset), total_aux['fisher'] / len(loader.dataset)
    if is_train:
        print(f"  -> [Train] BCE: {avg_bce:.4f} | Fisher: {avg_fisher * lambda_fisher:.4f}")

    out = {
        "loss": total_loss / len(loader.dataset),
        "scores": np.concatenate(all_scores),
        "projection": np.concatenate(all_proj),
        "labels": np.concatenate(all_labels),
    }
    for k in total_aux: out[f"loss_{k}"] = total_aux[k] / len(loader.dataset)
    return out


@torch.no_grad()
def finalize_discriminant(model, loader, device):
    """
    收敛后收尾：冻结编码器，遍历全量训练数据收集判别子空间特征 z，
    一次性闭式拟合 Fisher 判别方向与阈值（替换训练期间的在线 EMA 统计）。
    这使最终判别器与 batch 顺序、训练末尾状态无关。
    """
    model.eval()
    zs, ys = [], []
    for xo, mo, xr, mr, y in loader:
        xo, mo, xr, mr = xo.to(device), mo.to(device), xr.to(device), mr.to(device)
        pooled, _ = model.pooled_features(xo, mo, xr, mr)
        z = F.normalize(model.seda.preproj(pooled), p=2, dim=-1)
        zs.append(z)
        ys.append(y.to(device))
    model.seda.fit_closed_form(torch.cat(zs), torch.cat(ys))
    print("[*] Finalized Fisher discriminant (closed-form fit on full training features).")



# =========================================================
# 6. Visualization Utils (新增 - 用于验证有效性与机制)
# =========================================================
@torch.no_grad()
def visualize_seda_distribution(projections: np.ndarray, labels: np.ndarray, save_dir: str):
    """
    可视化 SEDA Head 投影后的特征分布。
    证明有效性：如果两类分布成功分离，说明 Fisher Loss 和 SEDA 机制有效。
    """
    plt.figure(figsize=(10, 6))
    
    label_names = {0: "Human", 1: "AI (LLM)"}
    colors = {0: "#4C72B0", 1: "#DD8452"} # 经典蓝橙配色

    if HAS_SEABORN:
        for lbl in [0, 1]:
            mask = (labels == lbl)
            sns.histplot(projections[mask], kde=True, element="step", stat="density", 
                         label=label_names[lbl], color=colors[lbl], alpha=0.6)
    else:
        for lbl in [0, 1]:
            mask = (labels == lbl)
            plt.hist(projections[mask], bins=30, density=True, alpha=0.6, 
                     label=label_names[lbl], color=colors[lbl], edgecolor='white')
            # 简单的拟合曲线
            from scipy.stats import norm
            mu, std = norm.fit(projections[mask])
            xmin, xmax = plt.xlim()
            x = np.linspace(xmin, xmax, 100)
            p = norm.pdf(x, mu, std)
            plt.plot(x, p, color=colors[lbl], linewidth=2)

    plt.title("SEDA Feature Space Separation (Test Set)", fontsize=14)
    plt.xlabel("Projection onto Optimal Discriminant Direction", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    save_path = os.path.join(save_dir, "seda_separation.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[*] Visualized SEDA separation saved to: {save_path}")


@torch.no_grad()
def visualize_mechanism_heatmaps(model: nn.Module, dataset: Dataset, device: str, save_dir: str, num_samples: int = 2):
    """
    随机抽取样本，可视化原始输入动态网格和模型的空间注意力图。
    证明机制：展示模型关注了哪些 Token 和哪些 Layer。
    """
    model.eval()
    
    # 获取 Observer 模型的层数 (L)
    num_layers = dataset.X_orig.shape[2]
    
    # 随机抽取样本索引，确保包含两类
    indices = np.arange(len(dataset))
    human_indices = np.random.choice(indices[dataset.labels == 0], num_samples, replace=False)
    ai_indices = np.random.choice(indices[dataset.labels == 1], num_samples, replace=False)
    
    selected_indices = np.concatenate([human_indices, ai_indices])
    
    fig, axes = plt.subplots(len(selected_indices), 3, figsize=(18, 5 * len(selected_indices)))
    
    # 设置 colormap
    cmap_input = "RdBu_r" # 红蓝，用于原始相似度（[-1, 1]）
    cmap_attn = "viridis"   # 翠绿，用于注意力（非负，突出高值）

    for i, idx in enumerate(selected_indices):
        # 1. 获取数据并准备输入
        xo, mo, xr, mr, y = dataset[idx]
        lbl_str = "Human" if y.item() == 0 else "AI"
        
        # 模拟 Batch 维度
        xo_b, mo_b = xo.unsqueeze(0).to(device), mo.unsqueeze(0).to(device)
        xr_b, mr_b = xr.unsqueeze(0).to(device), mr.unsqueeze(0).to(device)
        
        # 2. 前向传播获取注意力
        # 注意：这里假设只开启了 use_rewrite，重点看 matcher 之后的残差响应 field 注意力
        outputs = model(xo_b, mo_b, xr_b, mr_b)
        
        # 获取 Token 级注意力 [T] 和 Layer 级偏置/注意力 [L]
        # 注意：目前的 SeparablePooling 只返回了 token_attn，我们需要动态外积得到 spatial attn
        token_attn = outputs["token_attn"].squeeze(0).cpu().numpy() # [T]
        
        # 为了可视化完整的 [T, L] 机制，我们直接从模型中读取学习到的 Layer Attention
        # 这需要模型已经在 SEDAHead 中动态计算并存储，或者我们这里手动计算一次
        # 简化做法：从 SeparablePooling 中读取 field_proj 后的全局 Layer Bias 作为权重的代理
        layer_bias = model.pool.layer_bias.detach().cpu().numpy()
        layer_attn = torch.softmax(torch.from_numpy(layer_bias), dim=0).numpy() # [L]

        # 计算空间注意力矩阵 [T, L]
        spatial_attn = np.outer(token_attn, layer_attn)

        # 处理 Mask，只显示有效 Token
        seq_len = int(mo.sum().item())
        x_input_vis = xo[:seq_len, :, :].cpu().numpy() # [Valid_T, L, 2]
        attn_vis = spatial_attn[:seq_len, :]          # [Valid_T, L]

        # 3. 绘图
        ax_col = axes[i] if len(selected_indices) > 1 else axes
        
        # 3a. 输入特征 1: Depth Cosine Similarity
        im1 = ax_col[0].imshow(x_input_vis[:, :, 0].T, cmap=cmap_input, aspect='auto', vmin=-1, vmax=1)
        ax_col[0].set_title(f"Input: Depth Sim ({lbl_str})")
        ax_col[0].set_ylabel("Observer Layer")
        ax_col[0].invert_yaxis() # 层数从下往上递增
        fig.colorbar(im1, ax=ax_col[0])

        # 3b. 输入特征 2: Time Cosine Similarity（单通道消融时缺失，跳过）
        if x_input_vis.shape[2] > 1:
            im2 = ax_col[1].imshow(x_input_vis[:, :, 1].T, cmap=cmap_input, aspect='auto', vmin=-1, vmax=1)
            ax_col[1].set_title(f"Input: Time Sim ({lbl_str})")
            ax_col[1].invert_yaxis()
            fig.colorbar(im2, ax=ax_col[1])

        # 3c. 空间注意力机制图 [Time x Layer]
        # 这是解释 CNN 和 Pooling 机制的核心：模型看重哪些 Token 和哪些 Layer 的组合
        im3 = ax_col[2].imshow(attn_vis.T, cmap=cmap_attn, aspect='auto')
        ax_col[2].set_title(f"Mechanism: Spatial Attention ({lbl_str})")
        ax_col[2].set_xlabel("Token Position (Time)")
        ax_col[2].invert_yaxis()
        fig.colorbar(im3, ax=ax_col[2])

    plt.tight_layout()
    save_path = os.path.join(save_dir, "mechanism_explainability.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[*] Visualized detection mechanism saved to: {save_path}")

@torch.no_grad()
def visualize_layer_contribution(model, save_dir):
    """可视化 layer_bias 对应的层贡献曲线，辅助分析模型偏好层段。"""
    layer_logits = model.pool.layer_bias.detach().cpu()
    layer_weights = torch.softmax(layer_logits, dim=0).numpy()

    plt.figure(figsize=(8, 4))
    plt.plot(range(len(layer_weights)), layer_weights, marker='o', linestyle='-', color='#2ca02c')
    plt.title("Observer LLM Layer Contribution to AI Detection")
    plt.xlabel("Layer Depth")
    plt.ylabel("Learned Attention Weight")
    plt.grid(True, alpha=0.5)
    plt.savefig(os.path.join(save_dir, "layer_contribution.png"), dpi=150)
    plt.close()

# =========================================================
# 7. Main (完美兼容 Bash 入参)
# =========================================================
def main():
    """
    脚本入口：
    1. 解析参数并准备缓存；
    2. 构建数据集与模型；
    3. 训练（或仅评估）；
    4. 输出指标并生成可解释性可视化。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--rewrite_model", type=str, required=True)
    parser.add_argument("--observer_model", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default="./gasp_v2_cache")
    parser.add_argument("--model_name", type=str, default="best_gasp_v2.pt")
    parser.add_argument("--rebuild_cache", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--rewrite_batch_size", type=int, default=0)
    parser.add_argument("--extract_batch_size", type=int, default=0)
    parser.add_argument("--rewrite_max_new_tokens", type=int, default=512, help="Rewrite generation budget. Default 512: shorter (256) asymmetrically truncates long-form domains (e.g. creative writing, AI mean ~475 tok) mid-sentence, corrupting the residual signal.")
    parser.add_argument("--map_max_tokens", type=int, default=512, help="Dynamics-grid token budget (DynamicsTensorExtractor). Default 512 to match --rewrite_max_new_tokens; keep the two equal when rebuilding caches.")
    parser.add_argument("--rewrite_do_sample", action="store_true")
    parser.add_argument("--rewrite_temperature", type=float, default=0.8, help="Sampling temperature for the rewriter (only used with --rewrite_do_sample).")
    parser.add_argument("--rewrite_top_p", type=float, default=0.95, help="Nucleus top-p for the rewriter (only used with --rewrite_do_sample).")
    parser.add_argument("--num_rewrites", type=int, default=1, help="Number of stochastic rewrites per text (K). K>1 averages the K aligned rewrite fields to reduce single-rewrite variance. Requires cache rebuild.")
    parser.add_argument("--rewrite_prompt_style", type=str, default="paraphrase", choices=["paraphrase", "neutral", "concise", "faithful"], help="Rewrite instruction style: paraphrase (default, legacy) or neutral (encyclopedic strong-normalization).")
    parser.add_argument("--rewrite_chat_template", action="store_true", help="Use the instruct chat template for the rewriter (recommended for instruct models like Qwen/Llama-3.1).")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_steps", type=int, default=100, help="Fixed optimization budget in steps (dataset-size invariant); rounded up to whole epochs. Overridden by --epochs when it is set explicitly (>0).")
    parser.add_argument("--epochs", type=int, default=-1, help="Optional epoch budget; -1 (default) derives epochs from --train_steps.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--response_dim", type=int, default=96)
    parser.add_argument("--seda_dim", type=int, default=64)
    parser.add_argument("--num_axial_layers", type=int, default=2)
    parser.add_argument("--lambda_fisher", type=float, default=0.1)
    parser.add_argument("--batch_metric_interval", type=int, default=0)
    parser.add_argument("--encoder_type", type=str, default="axial", choices=["axial", "cnn", "none"], help="Type of grid encoder to use")
    parser.add_argument("--disable_cross_attention", action="store_true", help="Ablation: Disable cross-attention alignment and use hard position alignment")
    parser.add_argument("--disable_rewrite", action="store_true", help="Ablation: Disable the dual-stream rewrite anchor and only use the original text dynamics")
    parser.add_argument("--disable_scalar_features", action="store_true", help="Ablation: Disable explicit diff_norm and local_dissim scalars")
    parser.add_argument("--channels", type=str, default="both", choices=["both","depth","time"], help="Ablation: which dynamics channel(s) to keep (both / depth=cross-layer / time=cross-token).")
    parser.add_argument("--only_scalar_features", action="store_true", help="Ablation: ONLY use scalar features (discard 64-dim diff vector)")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed (for multi-seed runs).")
    parser.add_argument("--grad_checkpoint", action="store_true", help="Gradient-checkpoint the encoder to cut peak memory (numerically exact for the CNN path).")
    parser.add_argument("--save_scores", type=str, default="", help="If set, save test scores+labels (.npz) to this path for multi-seed ensembling.")
    parser.add_argument("--save_train_scores", type=str, default="", help="If set, save TRAIN scores+labels (.npz) — used by the benchmark to pick a train-only F1 threshold (no test leakage).")
    args = parser.parse_args()
    if args.disable_scalar_features and args.only_scalar_features:
        raise ValueError("Cannot use both --disable_scalar_features and --only_scalar_features at the same time.")
    set_seed(args.seed)
    os.makedirs(args.cache_dir, exist_ok=True)
    model_save_path = os.path.join(args.cache_dir, args.model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_base = os.path.splitext(os.path.basename(args.train_file))[0]
    test_base = os.path.splitext(os.path.basename(args.test_file))[0]
    train_cache_path = os.path.join(args.cache_dir, f"{train_base}.npz")
    test_cache_path = os.path.join(args.cache_dir, f"{test_base}.npz")

    rewriter, extractor = None, None
    need_cache = args.rebuild_cache or not (os.path.exists(train_cache_path) and os.path.exists(test_cache_path))
    if need_cache:
        # 仅在需要构建缓存时加载大模型，减少不必要的显存/启动开销。
        rewriter = RewriteGenerator(args.rewrite_model, device=device, max_new_tokens=args.rewrite_max_new_tokens, do_sample=args.rewrite_do_sample,
                                    temperature=args.rewrite_temperature, top_p=args.rewrite_top_p,
                                    prompt_style=getattr(args, 'rewrite_prompt_style', 'paraphrase'),
                                    use_chat_template=getattr(args, 'rewrite_chat_template', False))
        extractor = DynamicsTensorExtractor(args.observer_model, device=device, map_max_tokens=args.map_max_tokens)

    train_data = build_or_load_cache(args.train_file, train_cache_path, rewriter, extractor, args.max_samples, args.rebuild_cache, args.rewrite_batch_size or args.batch_size, args.extract_batch_size or args.batch_size, num_rewrites=args.num_rewrites)
    test_data = build_or_load_cache(args.test_file, test_cache_path, rewriter, extractor, args.max_samples, args.rebuild_cache, args.rewrite_batch_size or args.batch_size, args.extract_batch_size or args.batch_size, num_rewrites=args.num_rewrites)

    idx = np.arange(len(train_data["labels"]))
    tr_idx, val_idx = train_test_split(idx, test_size=0.15, stratify=train_data["labels"], random_state=42)
    # 注意这里 stratify 保证验证集类别比例与训练集一致。

    train_ds = ManifoldDataset({k: v[tr_idx] for k, v in train_data.items()}, "Train", channels=args.channels)
    val_ds = ManifoldDataset({k: v[val_idx] for k, v in train_data.items()}, "Val", channels=args.channels)
    test_ds = ManifoldDataset(test_data, "Test", channels=args.channels)

    # 动态获取层数
    num_depth_layers = train_ds.X_orig.shape[2]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # 实例化新的高性能差异检测器
    model = HighPerformanceDifferenceDetector(
        in_channels=train_ds.X_orig.shape[-1], 
        d_model=args.d_model, 
        response_dim=args.response_dim, 
        seda_dim=args.seda_dim, 
        num_layers=args.num_axial_layers, 
        num_depth_layers=num_depth_layers,
        encoder_type=args.encoder_type,
        use_cross_attention=not getattr(args, 'disable_cross_attention', False),
        use_rewrite=not args.disable_rewrite,  # 传入是否使用重写数据的开关
        use_scalar_features=not getattr(args, 'disable_scalar_features', False),
        only_scalar_features=getattr(args, 'only_scalar_features', False),
        use_grad_checkpoint=getattr(args, 'grad_checkpoint', False),
    ).to(device)

    if args.eval_only:
        assert os.path.exists(model_save_path), f"Model not found: {model_save_path}"
        model.load_state_dict(torch.load(model_save_path, map_location=device))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        # 训练预算按“优化步数”而非 epoch 指定：不同实验的训练集大小差数倍，
        # 同一 epoch 数意味着差数倍的更新量（时多时少、不可控）；固定步数使
        # 训练量在所有设置间可比。步数向上取整到整 epoch，便于按轮监控。
        steps_per_epoch = max(1, len(train_loader))
        if args.epochs and args.epochs > 0:
            num_epochs = args.epochs
        else:
            num_epochs = max(1, int(np.ceil(args.train_steps / steps_per_epoch)))
        total_steps = num_epochs * steps_per_epoch
        # 学习率余弦退火到 0：训练在固定预算内“自然停止”，
        # 端点由退火而非任意截断决定，配合有界损失使停止时刻不敏感。
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        print(f"\n[*] Starting training... (budget: {total_steps} steps = {num_epochs} epochs x {steps_per_epoch} steps/epoch)")
        for epoch in range(1, num_epochs + 1):
            train_res = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                args.lambda_fisher,
                batch_metric_interval=args.batch_metric_interval,
                scheduler=scheduler,
            )
            # 验证集仅用于监控，不做 checkpoint 选择（ID 验证 AUC 会单调饱和，
            # 无法反映 OOD 表现；最终模型由退火终点 + 闭式判别收尾确定）。
            val_res = run_epoch(
                model,
                val_loader,
                None,
                device,
                args.lambda_fisher,
                batch_metric_interval=args.batch_metric_interval,
            )
            val_auc = safe_auc(val_res["labels"], val_res["scores"])
            print(
                f"Epoch {epoch:02d} | "
                f"TrLoss {train_res['loss']:.4f} | "
                f"VaLoss {val_res['loss']:.4f} | "
                f"VaAUC {val_auc:.4f} | "
                f"VaBCE {val_res['loss_bce']:.4f} | "
                f"VaFisher {val_res['loss_fisher'] * args.lambda_fisher:.4f}"
            )

        # 收敛后收尾：在全量训练数据（train+val）上闭式拟合 Fisher 判别方向与阈值。
        full_train_ds = ManifoldDataset(train_data, "FullTrain", channels=args.channels)
        full_train_loader = DataLoader(full_train_ds, batch_size=args.batch_size, shuffle=False)
        finalize_discriminant(model, full_train_loader, device)
        torch.save(model.state_dict(), model_save_path)

    print(f"\n[*] Testing final model from {model_save_path}")
    test_res = run_epoch(
        model,
        test_loader,
        None,
        device,
        args.lambda_fisher,
        batch_metric_interval=args.batch_metric_interval,
    )
    metrics = evaluate_scores(test_res["labels"], test_res["scores"])
    print(f"[*] TEST  -> AUC {metrics['AUC']:.4f} | F1 {metrics['F1']:.4f} | ACC {metrics['ACC']:.4f} | TPR@5%FPR {metrics['TPR@5%FPR']:.4f}")

    # 可选：落盘测试分数+标签，供多种子 ensemble（--save_scores 指定路径）。
    if getattr(args, "save_scores", ""):
        np.savez(args.save_scores, scores=test_res["scores"], labels=test_res["labels"])
        print(f"[*] Saved test scores -> {args.save_scores}")

    # 可选：落盘训练集分数+标签（基准框架用它在 train 上选 F1 阈值，零测试泄漏）。
    if getattr(args, "save_train_scores", ""):
        try:
            _ftl = full_train_loader
        except NameError:
            _ftl = DataLoader(ManifoldDataset(train_data, "FullTrain", channels=args.channels), batch_size=args.batch_size, shuffle=False)
        train_eval = run_epoch(model, _ftl, None, device, args.lambda_fisher)
        np.savez(args.save_train_scores, scores=train_eval["scores"], labels=train_eval["labels"])
        print(f"[*] Saved train scores -> {args.save_train_scores}")

    metrics = evaluate_scores(test_res["labels"], test_res["scores"], threshold=0.5)

    print(f"[*] 使用训练集固定决策阈值")
    print(f"[*] TEST  -> AUC {metrics['AUC']:.4f} | F1 {metrics['F1']:.4f} | ACC {metrics['ACC']:.4f} | TPR@5%FPR {metrics['TPR@5%FPR']:.4f}")
    # =========================================================
    # [*] 新增：生成可视化图片以验证有效性与机制
    # =========================================================
    print("\n[*] Generating verification visualizations...")
    
    # 1. 有效性验证：可视化 SEDA 特征空间分离度
    visualize_seda_distribution(
        projections=test_res["projection"], 
        labels=test_res["labels"], 
        save_dir=args.cache_dir
    )
    
    # 2. 机制验证：可视化输入与空间注意力机制热力图
    # 注意：这里传入 test_ds 原生数据集对象，方便随机读取样本
    visualize_mechanism_heatmaps(
        model=model, 
        dataset=test_ds, 
        device=device, 
        save_dir=args.cache_dir,
        num_samples=2 # Human 和 AI 各画 2 张
    )

if __name__ == "__main__":
    main()
