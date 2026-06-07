"""
FEVER 数据集加载器 — 检索库与测试集分离

标准 FEVER 划分:
  - 检索库: data/fever_train.jsonl  (~145K，用于 RAG/CoT 检索)
  - 测试集: data/fever_dev.jsonl    (~10K，只用于评估)
"""

import json
import random
import os
from collections import Counter
from typing import List, Dict, Tuple, Optional

_BUILTIN_SAMPLES = [
    {"id": 1, "label": "SUPPORTS", "claim": "The Eiffel Tower is located in Paris."},
    {"id": 2, "label": "SUPPORTS", "claim": "Beijing is the capital of China."},
    {"id": 3, "label": "SUPPORTS", "claim": "Water freezes at 0 degrees Celsius."},
    {"id": 4, "label": "REFUTES", "claim": "The Eiffel Tower is located in Berlin."},
    {"id": 5, "label": "REFUTES", "claim": "Tokyo is the capital of China."},
    {"id": 6, "label": "REFUTES", "claim": "The Sun revolves around the Earth."},
    {"id": 7, "label": "NOT ENOUGH INFO", "claim": "The Eiffel Tower is the tallest structure in Europe."},
    {"id": 8, "label": "NOT ENOUGH INFO", "claim": "China has the largest GDP in the world."},
    {"id": 9, "label": "NOT ENOUGH INFO", "claim": "AI will surpass human intelligence by 2030."},
]

# 训练集 / 测试集分片配置
_SPLIT_FILES = {
    "train": "fever_train.jsonl",
    "dev": "fever_dev.jsonl",
}


def _parse_jsonl(path: str, include_evidence: bool = True) -> List[Dict]:
    """解析 JSONL 文件"""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                s = {
                    "id": obj.get("id", len(samples)),
                    "claim": obj["claim"],
                    "label": obj["label"].upper(),
                }
                if include_evidence:
                    s["evidence"] = obj.get("evidence", [])
                samples.append(s)
            except (json.JSONDecodeError, KeyError):
                continue
    return samples


def _get_data_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _download_split(split: str, save_path: str) -> bool:
    """下载 FEVER 分片"""
    import urllib.request
    urls = {
        "train": ["https://fever.ai/download/fever/train.jsonl"],
        "dev": ["https://fever.ai/download/fever/paper_dev.jsonl"],
    }
    for url in urls.get(split, []):
        try:
            print(f"  正在下载 {split} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            with open(save_path, "wb") as f:
                f.write(data)
            print(f"  下载完成: {len(data)/(1024*1024):.1f} MB")
            return True
        except Exception as exc:
            print(f"  下载失败: {exc}")
    return False


def _ensure_split(split: str) -> str:
    """确保分片文件存在，返回路径"""
    data_dir = _get_data_dir()
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, _SPLIT_FILES[split])

    if not os.path.exists(path):
        print(f"[FEVER] {split} 文件不存在，正在下载...")
        if not _download_split(split, path):
            raise FileNotFoundError(f"无法下载 {split} 数据集")
    return path


# ================================================================
# 公开 API
# ================================================================

def load_test_data(n_samples: int = 60, seed: int = None) -> List[Dict]:
    """
    加载测试集（paper_dev，~10K 条，三分类均衡）。

    参数:
        n_samples: 需要的样本数
        seed:      随机种子（None = 每次不同）

    返回: [{id, claim, label, evidence}, ...]
        evidence 仅用于评估 ground truth，不参与检索
    """
    try:
        path = _ensure_split("dev")
        print(f"[FEVER] 加载测试集: {path}")
        samples = _parse_jsonl(path, include_evidence=True)
    except FileNotFoundError:
        print("[FEVER] ⚠ 使用内置示例数据")
        samples = list(_BUILTIN_SAMPLES)

    print(f"[FEVER] 测试集共 {len(samples):,} 条")
    return _balanced_sample(samples, min(n_samples, len(samples)), seed)


def load_retrieval_corpus() -> List[Dict]:
    """
    加载检索库（train，~145K 条）。
    检索库包含大量 claim+evidence 对，RAG/CoT 从这里检索相似 claim 获取证据。

    返回: [{id, claim, label, evidence}, ...]
    """
    try:
        path = _ensure_split("train")
        print(f"[FEVER] 加载检索库: {path}")
        samples = _parse_jsonl(path, include_evidence=True)
    except FileNotFoundError:
        print("[FEVER] ⚠ 使用内置示例数据作为检索库")
        samples = list(_BUILTIN_SAMPLES)

    print(f"[FEVER] 检索库共 {len(samples):,} 条")
    return samples


def get_test_size() -> int:
    """返回测试集总条数（不加载到内存）"""
    try:
        path = _ensure_split("dev")
        return sum(1 for _ in open(path, "r", encoding="utf-8") if _.strip())
    except FileNotFoundError:
        return len(_BUILTIN_SAMPLES)


def get_corpus_size() -> int:
    """返回检索库总条数"""
    try:
        path = _ensure_split("train")
        return sum(1 for _ in open(path, "r", encoding="utf-8") if _.strip())
    except FileNotFoundError:
        return len(_BUILTIN_SAMPLES)


def _balanced_sample(samples: List[Dict], n: int, seed) -> List[Dict]:
    """三类标签均衡采样"""
    if seed is not None:
        random.seed(seed)
    by_label = {"SUPPORTS": [], "REFUTES": [], "NOT ENOUGH INFO": []}
    for s in samples:
        lbl = s["label"].upper().strip()
        if lbl in by_label:
            by_label[lbl].append(s)
        elif "SUPPORT" in lbl:
            by_label["SUPPORTS"].append(s)
        elif "REFUT" in lbl:
            by_label["REFUTES"].append(s)
        else:
            by_label["NOT ENOUGH INFO"].append(s)

    per_class = max(1, n // 3)
    remainder = n - per_class * 3
    selected = []
    for i, (label, items) in enumerate(by_label.items()):
        extra = 1 if i < remainder else 0
        take = min(per_class + extra, len(items))
        if take > 0:
            selected.extend(random.sample(items, take))
    random.shuffle(selected)
    return selected


if __name__ == "__main__":
    print(f"测试集: {get_test_size():,} 条")
    print(f"检索库: {get_corpus_size():,} 条")
    print()

    test = load_test_data(9)
    print(f"\n测试样本: {len(test)} 条")
    dist = Counter(s["label"] for s in test)
    print(f"分布: {dist}")
    for s in test[:3]:
        print(f"  [{s['label']}] {s['claim'][:80]}")
