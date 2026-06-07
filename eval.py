"""
============================================================
大模型事实校验 — 批量评估脚本
============================================================
对 FEVER 数据集进行 ≥50 条数据的批量测试，对比三种方法：
  1. Baseline : DeepSeek 直接判断
  2. RAG      : 检索增强（FEVER 数据集检索）
  3. CoT      : Chain-of-Thought 推理

评价指标：
  - 分类指标：Accuracy, Precision, Recall, F1-score
  - 分析指标：Hallucination Rate (幻觉率)
  - 三种方法对比

用法:
  python eval.py                          # 默认 60 条
  python eval.py --n_samples 100          # 指定 100 条
  python eval.py --methods Baseline,CoT   # 只跑指定方法
  python eval.py --skip_rag               # 跳过 RAG（节省时间）
============================================================
"""

import sys
import os
import time
import json
import argparse
from datetime import datetime
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import List, Dict, Tuple, Optional

# 将项目根目录加入 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scripts.fever_loader import load_test_data, load_retrieval_corpus
from scripts.judge import DeepSeekFactChecker, aggregate_and_label
from scripts.retriever import init_retrieval_index, retrieve_for_claim

# ============================================================
# 评价指标计算（纯 Python，无需 sklearn）
# ============================================================

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]


def compute_confusion_matrix(
    y_true: List[str], y_pred: List[str]
) -> Dict[str, Dict[str, int]]:
    """计算混淆矩阵"""
    matrix = {true_lbl: {pred_lbl: 0 for pred_lbl in LABELS}
              for true_lbl in LABELS}
    for t, p in zip(y_true, y_pred):
        t = _norm_label(t)
        p = _norm_label(p)
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
    return matrix


def _norm_label(label: str) -> str:
    """标准化标签"""
    label = label.upper().strip()
    for lbl in LABELS:
        if lbl in label:
            return lbl
    return "NOT ENOUGH INFO"


def compute_metrics(
    y_true: List[str], y_pred: List[str]
) -> Dict:
    """
    计算全部分类指标，返回:
    {
        "accuracy": float,
        "macro_precision": float,
        "macro_recall": float,
        "macro_f1": float,
        "per_class": { label: {precision, recall, f1, support} },
        "hallucination_rate": float,
        "hallucination_details": { ... },
    }
    """
    y_true = [_norm_label(t) for t in y_true]
    y_pred = [_norm_label(p) for p in y_pred]

    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / n if n > 0 else 0.0

    # 混淆矩阵
    cm = compute_confusion_matrix(y_true, y_pred)

    # Per-class metrics
    per_class = {}
    macro_p, macro_r, macro_f1 = 0.0, 0.0, 0.0
    active_classes = 0

    for lbl in LABELS:
        tp = cm[lbl][lbl]
        fp = sum(cm[other][lbl] for other in LABELS if other != lbl)
        fn = sum(cm[lbl][other] for other in LABELS if other != lbl)
        support = tp + fn  # 真实该类的样本数

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[lbl] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
            "tp": tp, "fp": fp, "fn": fn,
        }

        if support > 0:
            macro_p += precision
            macro_r += recall
            macro_f1 += f1
            active_classes += 1

    macro_p = macro_p / active_classes if active_classes > 0 else 0.0
    macro_r = macro_r / active_classes if active_classes > 0 else 0.0
    macro_f1 = macro_f1 / active_classes if active_classes > 0 else 0.0

    # ---- 幻觉率 ----
    # 定义：模型做出错误判断的比例
    # - 总体幻觉率 = 1 - Accuracy
    # - SUPPORTS hallucination = 事实为 REFUTES/NEI → 预测 SUPPORTS（虚假支持）
    # - REFUTES hallucination  = 事实为 SUPPORTS/NEI → 预测 REFUTES（虚假反驳）
    total_hallucination = 1.0 - accuracy

    # 虚假支持：真实 ≠ SUPPORTS 但预测 = SUPPORTS
    false_support = sum(1 for t, p in zip(y_true, y_pred) if t != "SUPPORTS" and p == "SUPPORTS")
    # 虚假反驳：真实 ≠ REFUTES 但预测 = REFUTES
    false_refute = sum(1 for t, p in zip(y_true, y_pred) if t != "REFUTES" and p == "REFUTES")
    # 信息不足误判：真实 ≠ NEI 但预测 = NEI
    false_nei = sum(1 for t, p in zip(y_true, y_pred) if t != "NOT ENOUGH INFO" and p == "NOT ENOUGH INFO")

    hallucination_details = {
        "total_rate": round(total_hallucination, 4),
        "false_support_count": false_support,
        "false_support_rate": round(false_support / n, 4) if n > 0 else 0.0,
        "false_refute_count": false_refute,
        "false_refute_rate": round(false_refute / n, 4) if n > 0 else 0.0,
        "false_nei_count": false_nei,
        "false_nei_rate": round(false_nei / n, 4) if n > 0 else 0.0,
    }

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "hallucination_rate": round(total_hallucination, 4),
        "hallucination_details": hallucination_details,
    }


# ============================================================
# 评估运行器
# ============================================================

class Evaluator:
    """批量评估器（支持并发 API 调用）"""

    def __init__(self, max_workers: int = 5):
        self.predictor = None
        self.max_workers = max_workers
        self._print_lock = Lock()

    def _get_predictor(self) -> DeepSeekFactChecker:
        if self.predictor is None:
            print("  [连接 DeepSeek API]")
            self.predictor = DeepSeekFactChecker()
        return self.predictor

    def _safe_print(self, *args, **kwargs):
        with self._print_lock:
            print(*args, **kwargs, flush=True)

    def _baseline_one(self, args: Tuple[int, str]) -> Tuple[int, str]:
        i, claim = args
        predictor = self._get_predictor()
        try:
            result = predictor.predict(claim=claim)
            pred = result["label"]
            self._safe_print(f"  Baseline [{i+1}]: {claim[:60]}... → {pred}")
            return i, pred
        except Exception as exc:
            self._safe_print(f"  Baseline [{i+1}]: {claim[:60]}... → ERROR: {exc}")
            return i, "NOT ENOUGH INFO"

    def run_baseline(self, claims: List[str]) -> List[str]:
        n = len(claims)
        predictions = [""] * n
        tasks = list(enumerate(claims))
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = {ex.submit(self._baseline_one, t): t for t in tasks}
            for f in as_completed(futures):
                i, pred = f.result()
                predictions[i] = pred
        return predictions

    def _rag_one(self, args: Tuple[int, Dict]) -> Tuple[int, str, Dict]:
        i, s = args
        claim = s["claim"]
        predictor = self._get_predictor()
        try:
            evidences = retrieve_for_claim(claim, top_k=5)
            if not evidences:
                result = predictor.predict(claim=claim)
                pred = result["label"]
                self._safe_print(f"  RAG [{i+1}]: {claim[:60]}... → {pred} (无匹配)")
                return i, pred, {"claim": claim, "evidences": [], "label": pred}
            else:
                final_label, details = aggregate_and_label(claim, evidences, predictor)
                self._safe_print(f"  RAG [{i+1}]: {claim[:60]}... → {final_label} (检索{len(evidences)}条)")
                return i, final_label, {
                    "claim": claim,
                    "evidences": [{"source": d["source"], "sentence": d["sentence"][:200]} for d in details[:5]],
                    "label": final_label,
                }
        except Exception as exc:
            self._safe_print(f"  RAG [{i+1}]: {claim[:60]}... → ERROR: {exc}")
            return i, "NOT ENOUGH INFO", {"claim": claim, "evidences": [], "label": "NOT ENOUGH INFO"}

    def run_rag(self, samples: List[Dict]) -> Tuple[List[str], List[Dict]]:
        n = len(samples)
        predictions = [""] * n
        details_list = [{} for _ in range(n)]
        tasks = list(enumerate(samples))
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = {ex.submit(self._rag_one, t): t for t in tasks}
            for f in as_completed(futures):
                i, pred, detail = f.result()
                predictions[i] = pred
                details_list[i] = detail
        return predictions, details_list

    def _cot_one(self, args: Tuple[int, Dict]) -> Tuple[int, str, str]:
        i, s = args
        claim = s["claim"]
        predictor = self._get_predictor()
        try:
            evidences = retrieve_for_claim(claim, top_k=3)
            evidence_text = None
            if evidences:
                evidence_text = "\n".join(
                    [f"[{e['source']}] {e['sentence']}" for e in evidences[:3]]
                )
            result = predictor.predict_cot(claim=claim, evidence=evidence_text)
            pred = result["label"]
            self._safe_print(f"  CoT [{i+1}]: {claim[:60]}... → {pred}")
            return i, pred, result.get("response", "")
        except Exception as exc:
            self._safe_print(f"  CoT [{i+1}]: {claim[:60]}... → ERROR: {exc}")
            return i, "NOT ENOUGH INFO", ""

    def run_cot(self, samples: List[Dict]) -> Tuple[List[str], List[str]]:
        n = len(samples)
        predictions = [""] * n
        responses = [""] * n
        tasks = list(enumerate(samples))
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = {ex.submit(self._cot_one, t): t for t in tasks}
            for f in as_completed(futures):
                i, pred, resp = f.result()
                predictions[i] = pred
                responses[i] = resp
        return predictions, responses

    def evaluate(
        self,
        samples: List[Dict],
        methods: List[str] = None,
    ) -> Dict:
        """
        主评估流程：对 samples 运行所有指定方法，返回完整结果
        """
        if methods is None:
            methods = ["Baseline", "RAG", "CoT"]

        claims = [s["claim"] for s in samples]
        y_true = [s["label"] for s in samples]

        results = {"samples": samples, "methods": {}}

        # --------------------------------------------------
        # Baseline
        # --------------------------------------------------
        if "Baseline" in methods:
            print("\n" + "=" * 60)
            print(f"  任务一：Baseline — 大模型直接事实判断 (并发={self.max_workers})")
            print("=" * 60)
            t0 = time.time()
            y_pred = self.run_baseline(claims)
            elapsed = time.time() - t0
            metrics = compute_metrics(y_true, y_pred)
            metrics["elapsed_seconds"] = round(elapsed, 1)
            metrics["avg_seconds_per_sample"] = round(elapsed / len(claims), 2)
            results["methods"]["Baseline"] = {
                "predictions": y_pred,
                "metrics": metrics,
            }

        # --------------------------------------------------
        # RAG
        # --------------------------------------------------
        if "RAG" in methods:
            print("\n" + "=" * 60)
            print(f"  任务二：RAG — 检索增强事实校验 (并发={self.max_workers})")
            print("=" * 60)
            t0 = time.time()
            y_pred, details = self.run_rag(samples)
            elapsed = time.time() - t0
            metrics = compute_metrics(y_true, y_pred)
            metrics["elapsed_seconds"] = round(elapsed, 1)
            metrics["avg_seconds_per_sample"] = round(elapsed / len(claims), 2)
            results["methods"]["RAG"] = {
                "predictions": y_pred,
                "details": details,
                "metrics": metrics,
            }

        # --------------------------------------------------
        # CoT
        # --------------------------------------------------
        if "CoT" in methods:
            print("\n" + "=" * 60)
            print(f"  任务三：CoT — Chain-of-Thought 事实校验 (并发={self.max_workers})")
            print("=" * 60)
            t0 = time.time()
            y_pred, responses = self.run_cot(samples)
            elapsed = time.time() - t0
            metrics = compute_metrics(y_true, y_pred)
            metrics["elapsed_seconds"] = round(elapsed, 1)
            metrics["avg_seconds_per_sample"] = round(elapsed / len(claims), 2)
            results["methods"]["CoT"] = {
                "predictions": y_pred,
                "responses": responses,
                "metrics": metrics,
            }

        return results


# ============================================================
# 结果输出
# ============================================================

def print_classification_report(metrics: Dict, method_name: str):
    """打印单个方法的分类报告"""
    print(f"\n{'─' * 60}")
    print(f"  【{method_name}】分类报告")
    print(f"{'─' * 60}")
    print(f"  Accuracy          : {metrics['accuracy']:.2%}")
    print(f"  Macro Precision   : {metrics['macro_precision']:.2%}")
    print(f"  Macro Recall      : {metrics['macro_recall']:.2%}")
    print(f"  Macro F1-score    : {metrics['macro_f1']:.2%}")
    print()

    # 表头
    header = f"  {'Class':<20s} {'Precision':>10s} {'Recall':>10s} {'F1-score':>10s} {'Support':>8s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for lbl in LABELS:
        pc = metrics["per_class"][lbl]
        print(f"  {lbl:<20s} {pc['precision']:>10.2%} {pc['recall']:>10.2%} {pc['f1']:>10.2%} {pc['support']:>8d}")

    # Hallucination
    hd = metrics.get("hallucination_details", {})
    print(f"\n  【幻觉分析】")
    print(f"  总体幻觉率 (1-Acc)        : {metrics['hallucination_rate']:.2%}")
    print(f"  虚假支持 (False SUPPORTS) : {hd.get('false_support_count', 0)} 条 ({hd.get('false_support_rate', 0):.2%})")
    print(f"  虚假反驳 (False REFUTES)  : {hd.get('false_refute_count', 0)} 条 ({hd.get('false_refute_rate', 0):.2%})")
    print(f"  信息不足误判 (False NEI)  : {hd.get('false_nei_count', 0)} 条 ({hd.get('false_nei_rate', 0):.2%})")


def print_comparison_table(all_results: Dict):
    """打印三种方法对比表"""
    method_names = list(all_results["methods"].keys())
    if len(method_names) < 2:
        return

    print(f"\n{'=' * 70}")
    print(f"  📊 方法对比总览")
    print(f"{'=' * 70}")

    metrics_keys = [
        ("Accuracy", "accuracy"),
        ("Macro Precision", "macro_precision"),
        ("Macro Recall", "macro_recall"),
        ("Macro F1-score", "macro_f1"),
        ("Hallucination Rate", "hallucination_rate"),
    ]

    # 表头
    col_w = 22
    header = f"  {'指标':<{col_w}s}"
    for mn in method_names:
        header += f" {mn:>14s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for metric_cn, metric_key in metrics_keys:
        row = f"  {metric_cn:<{col_w}s}"
        for mn in method_names:
            val = all_results["methods"][mn]["metrics"].get(metric_key, 0)
            row += f" {val:>14.2%}"
        print(row)

    # F1 per class
    print(f"\n  {'─' * 60}")
    print(f"  Per-Class F1-score 对比")
    print(f"  {'─' * 60}")
    header2 = f"  {'Class':<20s}"
    for mn in method_names:
        header2 += f" {mn:>14s}"
    print(header2)
    print("  " + "-" * (len(header2) - 2))
    for lbl in LABELS:
        row = f"  {lbl:<20s}"
        for mn in method_names:
            f1 = all_results["methods"][mn]["metrics"]["per_class"][lbl]["f1"]
            row += f" {f1:>14.2%}"
        print(row)

    # 时间对比
    print(f"\n  {'─' * 60}")
    print(f"  耗时对比")
    print(f"  {'─' * 60}")
    time_header = f"  {'':<20s}"
    for mn in method_names:
        time_header += f" {mn:>14s}"
    print(time_header)
    print("  " + "-" * (len(time_header) - 2))
    row_total = f"  {'总耗时(秒)':<20s}"
    row_avg = f"  {'平均(秒/条)':<20s}"
    for mn in method_names:
        m = all_results["methods"][mn]["metrics"]
        row_total += f" {m.get('elapsed_seconds', 0):>14.1f}"
        row_avg += f" {m.get('avg_seconds_per_sample', 0):>14.2f}"
    print(row_total)
    print(row_avg)


def save_results(all_results: Dict, n_samples: int, output_dir: str = None):
    """保存结果到 JSON 文件"""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"eval_results_{n_samples}_{timestamp}.json")

    # 清理不便于序列化的内容（如过长的 response）
    clean = {"n_samples": n_samples, "timestamp": timestamp, "methods": {}}
    for mn, md in all_results["methods"].items():
        clean["methods"][mn] = {
            "predictions": md.get("predictions", []),
            "metrics": md["metrics"],
        }

    # 保存每条样本的预测详情
    samples_out = []
    for i, s in enumerate(all_results["samples"]):
        row = {"id": s["id"], "claim": s["claim"], "label": s["label"]}
        for mn in all_results["methods"]:
            preds = all_results["methods"][mn].get("predictions", [])
            if i < len(preds):
                row[f"{mn}_pred"] = preds[i]
        samples_out.append(row)
    clean["samples"] = samples_out

    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)
    print(f"\n📁 结果已保存至: {path}")
    return path


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="大模型事实校验 — 批量评估")
    parser.add_argument("--n_samples", type=int, default=60,
                        help="测试样本数 (默认 60)")
    parser.add_argument("--methods", type=str, default="Baseline,RAG,CoT",
                        help="要运行的方法，用逗号分隔 (默认 Baseline,RAG,CoT)")
    parser.add_argument("--skip_rag", action="store_true",
                        help="跳过 RAG 以节省时间")
    parser.add_argument("--skip_cot", action="store_true",
                        help="跳过 CoT 以节省时间")
    parser.add_argument("--workers", type=int, default=5,
                        help="并发 API 调用数 (默认 5，设为 1 则串行)")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子 (默认随机，指定数字可复现)")
    parser.add_argument("--no_save", action="store_true",
                        help="不保存结果文件")
    args = parser.parse_args()

    # 解析方法列表
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.skip_rag and "RAG" in methods:
        methods.remove("RAG")
    if args.skip_cot and "CoT" in methods:
        methods.remove("CoT")

    print("=" * 60)
    print("  大模型事实校验 — 批量评估")
    print(f"  样本数量: {args.n_samples}")
    print(f"  评估方法: {', '.join(methods)}")
    print("=" * 60)

    # 1. 加载检索库（train, ~145K）并构建索引
    print("\n📂 加载检索库（FEVER train）...")
    corpus = load_retrieval_corpus()
    init_retrieval_index(corpus)

    # 2. 加载测试数据（paper_dev, ~10K，与检索库分离）
    print("\n📂 加载测试集（FEVER paper_dev）...")
    samples = load_test_data(n_samples=args.n_samples, seed=args.seed)
    print(f"  测试集 {len(samples)} 条  |  检索库 {len(corpus):,} 条  |  无数据泄露")
    dist = Counter(s["label"] for s in samples)
    for lbl in LABELS:
        print(f"    {lbl}: {dist.get(lbl, 0)} 条")

    # 2. 运行评估
    print(f"\n⚡ 并发数: {args.workers} (线程池)")
    evaluator = Evaluator(max_workers=args.workers)
    all_results = evaluator.evaluate(samples, methods=methods)

    # 3. 输出各方法报告
    for mn in methods:
        print_classification_report(all_results["methods"][mn]["metrics"], mn)

    # 4. 方法对比
    if len(methods) >= 2:
        print_comparison_table(all_results)

    # 5. 保存结果
    if not args.no_save:
        save_results(all_results, len(samples))

    print("\n✅ 评估完成！")


if __name__ == "__main__":
    main()
