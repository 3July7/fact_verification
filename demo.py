from scripts.judge import DeepSeekFactChecker
from scripts.retriever import init_retrieval_index, retrieve_for_claim
from scripts.fever_loader import load_retrieval_corpus

# 加载检索库（RAG 需要）
print("加载检索库...")
corpus = load_retrieval_corpus()
init_retrieval_index(corpus)

checker = DeepSeekFactChecker()

claim = "The Eiffel Tower is located in Berlin."

# Baseline
r = checker.predict(claim=claim)
print(f"Baseline: {r['label']}")

# RAG — 从检索库搜索相似 claim 作为证据
evidences = retrieve_for_claim(claim, top_k=3)
evidence_text = "\n".join(f"[{e['source']}] {e['sentence']}" for e in evidences)
r2 = checker.predict(claim=claim, evidence=evidence_text)
print(f"RAG:      {r2['label']}")

# CoT
r3 = checker.predict_cot(claim=claim, evidence=evidence_text)
print(f"CoT:      {r3['label']}")
