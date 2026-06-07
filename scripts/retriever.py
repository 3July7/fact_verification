"""
检索器 — 语义向量检索 FEVER 训练集

PDF 对应: "从数据集中检索相关文本" + "向量" 检索

方法: 用 all-MiniLM-L6-v2 将 145K 训练 claim 向量化，
      对测试 claim 做余弦相似度搜索，返回最相似的 claim 文本作为证据。
      向量索引首次构建后缓存到 data/vector_index.npz。
"""

import os
import re
import time
import numpy as np
from typing import List, Dict, Optional, Set
from sentence_transformers import SentenceTransformer


# ============================================================
# 向量模型
# ============================================================

_embedder: Optional[SentenceTransformer] = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        print("  [Embedder] 加载 all-MiniLM-L6-v2 ...")
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


# ============================================================
# 向量索引
# ============================================================

def _get_data_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


class VectorIndex:
    """语义向量索引：对训练集 claims 向量化，支持余弦相似度搜索"""

    def __init__(self, corpus: List[Dict], cache_path: str = None):
        self.corpus = corpus
        self.cache_path = cache_path or os.path.join(_get_data_dir(), "vector_index.npz")
        self.vectors: Optional[np.ndarray] = None
        self._init()

    def _init(self):
        if os.path.exists(self.cache_path):
            print(f"  [VectorIndex] 加载缓存: {self.cache_path}")
            data = np.load(self.cache_path)
            self.vectors = data["vectors"]
            print(f"  [VectorIndex] {len(self.vectors):,} 向量就绪")
            return

        print(f"  [VectorIndex] 编码 {len(self.corpus):,} 条 claim ...")
        embedder = _get_embedder()
        texts = [doc["claim"] for doc in self.corpus]

        batch_size = 256
        all_vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            vecs = embedder.encode(batch, convert_to_numpy=True, show_progress_bar=False)
            all_vectors.append(vecs)
            if i % (batch_size * 10) == 0:
                print(f"    {i}/{len(texts)} ...")

        self.vectors = np.concatenate(all_vectors, axis=0)
        # 归一化（后续用点积代替余弦相似度）
        self.vectors = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-8)

        # 缓存
        np.savez_compressed(self.cache_path, vectors=self.vectors)
        print(f"  [VectorIndex] 已缓存 {len(self.vectors):,} 向量")

    def search(self, query: str, top_k: int = 5, min_similarity: float = 0.3) -> List[Dict]:
        """余弦相似度搜索 top_k 最相似的训练 claim"""
        embedder = _get_embedder()
        query_vec = embedder.encode(query, convert_to_numpy=True)
        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-8)

        # 点积 = 余弦相似度（已归一化）
        similarities = np.dot(self.vectors, query_vec)

        # Top-k
        top_indices = np.argsort(similarities)[::-1][:top_k * 2]  # 多取一些用于去重

        results = []
        seen = set()
        for idx in top_indices:
            sim = float(similarities[idx])
            if sim < min_similarity:
                continue
            doc = self.corpus[idx]
            # 去重（相似 claim 文本去重）
            key = doc["claim"].lower()[:60]
            if key in seen:
                continue
            seen.add(key)
            # 提取 evidence titles
            titles = _extract_titles(doc.get("evidence", []))
            results.append({
                "claim": doc["claim"],
                "label": doc["label"],
                "evidence_titles": titles,
                "similarity": round(sim, 3),
            })
            if len(results) >= top_k:
                break

        return results


def _extract_titles(evidence_annotations: List) -> List[str]:
    titles = []
    seen = set()
    for ev_set in (evidence_annotations or []):
        if not isinstance(ev_set, list):
            continue
        for ev in ev_set:
            if isinstance(ev, list) and len(ev) >= 3 and ev[2]:
                title = ev[2].replace("_", " ").replace("-LRB-", " (").replace("-RRB-", ")")
                if title and title not in seen:
                    seen.add(title)
                    titles.append(title)
    return titles


# ============================================================
# 全局索引
# ============================================================

_vector_index: Optional[VectorIndex] = None


def init_retrieval_index(corpus: List[Dict]):
    global _vector_index
    _vector_index = VectorIndex(corpus)


def retrieve_for_claim(claim: str, top_k: int = 5, min_similarity: float = 0.45) -> List[Dict]:
    """
    语义向量检索：从训练集中找最相似的 claim 作为证据。

    PDF: "从数据集中检索相关文本，提取 Top-k 证据"
    """
    if _vector_index is None:
        return []

    matches = _vector_index.search(claim, top_k=top_k, min_similarity=min_similarity)
    if not matches:
        return []

    evidences = []
    for m in matches:
        similar_claim = m["claim"]
        titles = m["evidence_titles"]
        pages = ", ".join(titles[:3]) if titles else "(no pages)"
        label = m["label"]

        evidences.append({
            "source": titles[0] if titles else "knowledge_base",
            "sentence": (
                f"Knowledge base contains: \"{similar_claim}\". "
                f"Related: [{pages}]."
            ),
            "similarity": m["similarity"],
        })

    return evidences


# ============================================================
# 测试
# ============================================================

if __name__ == "__main__":
    from scripts.fever_loader import load_retrieval_corpus, load_test_data

    t0 = time.time()
    corpus = load_retrieval_corpus()
    init_retrieval_index(corpus)
    print(f"索引耗时: {time.time() - t0:.1f}s\n")

    test = load_test_data(n_samples=8, seed=42)
    for s in test:
        print(f"[{s['label']:20s}] {s['claim'][:80]}")
        ev = retrieve_for_claim(s['claim'], top_k=3)
        if ev:
            print(f"  sim={ev[0]['similarity']:.2f} → {ev[0]['sentence'][:150]}")
        else:
            print(f"  → 无匹配")
        print()
