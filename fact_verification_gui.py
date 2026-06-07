import json
import os
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor, as_completed
from tkinter import ttk, messagebox

from scripts.retriever import init_retrieval_index, retrieve_for_claim
from scripts.judge import DeepSeekFactChecker, aggregate_and_label
from scripts.fever_loader import load_test_data, load_retrieval_corpus

# API Key 持久化文件
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

predictor = None
cot_full_response = None
verify_button = None
status_label = None
_retriever_ready = False
_retriever_lock = threading.Lock()


def _load_api_key() -> str:
    """从配置文件加载 API Key"""
    try:
        with open(_CONFIG_PATH, "r") as f:
            return json.load(f).get("api_key", "")
    except Exception:
        return ""


def _save_api_key(key: str):
    """保存 API Key 到配置文件"""
    with open(_CONFIG_PATH, "w") as f:
        json.dump({"api_key": key}, f)


def get_predictor(api_key: str = None):
    global predictor
    if predictor is None:
        key = api_key or _load_api_key()
        if not key:
            raise ValueError("请先设置 API Key")
        predictor = DeepSeekFactChecker(api_key=key)
    return predictor


def reset_predictor():
    """切换 API Key 时重置预测器"""
    global predictor
    predictor = None


def _ensure_retriever():
    """懒加载检索库 + 向量索引（首次调用时加载，后续复用）"""
    global _retriever_ready
    if _retriever_ready:
        return
    with _retriever_lock:
        if _retriever_ready:
            return
        set_status("正在加载检索库 (145K)...")
        root.update_idletasks()
        corpus = load_retrieval_corpus()
        init_retrieval_index(corpus)
        _retriever_ready = True
        set_status("检索库就绪")


def show_cot_details():
    """打开新窗口显示完整 CoT 推理过程"""
    if cot_full_response is None:
        return
    
    detail_window = tk.Toplevel(root)
    detail_window.title("完整 Chain-of-Thought 推理过程")
    detail_window.geometry("900x600")
    
    # 标题
    tk.Label(detail_window, text="完整推理过程（Chain-of-Thought）", 
             font=("Arial", 13, "bold")).pack(anchor="w", padx=15, pady=10)
    
    # 文本框 + 滚动条
    text_frame = tk.Frame(detail_window)
    text_frame.pack(fill="both", expand=True, padx=15, pady=10)
    
    scrollbar = tk.Scrollbar(text_frame)
    scrollbar.pack(side="right", fill="y")
    
    text_widget = tk.Text(text_frame, height=20, width=100, font=("Courier", 10), 
                         yscrollcommand=scrollbar.set, wrap="word")
    text_widget.pack(side="left", fill="both", expand=True)
    scrollbar.config(command=text_widget.yview)
    
    # 显示内容
    text_widget.insert("1.0", cot_full_response)
    text_widget.config(state="disabled")  # 只读
    
    # 关闭按钮
    tk.Button(detail_window, text="关闭", command=detail_window.destroy, 
             font=("Arial", 11)).pack(pady=10)


def display_output_text(text, show_cot_button=False):
    """更新输出区域，支持显示 CoT 按钮"""
    # 清空旧内容
    output_text.config(state="normal")
    output_text.delete("1.0", "end")
    output_text.insert("1.0", text)
    output_text.config(state="disabled")

    # 如果需要显示 CoT 详情按钮
    if show_cot_button:
        cot_btn.config(state="normal")
    else:
        cot_btn.config(state="disabled")


# -------------------------------
# 真实验证函数
# -------------------------------
def verify_claim():
    claim = claim_input.get("1.0", "end-1c").strip()
    method = method_var.get()
    if not claim:
        display_output_text("请输入要验证的陈述。", show_cot_button=False)
        return

    set_status("正在验证，请稍候...")
    verify_button.config(state="disabled")

    thread = threading.Thread(target=run_verification, args=(claim, method), daemon=True)
    thread.start()


def run_verification(claim: str, method: str):
    global cot_full_response
    try:
        if method == "Baseline":
            try:
                predictor = get_predictor()
            except Exception as exc:
                root.after(0, display_output_text, f"模型加载失败：{type(exc).__name__}: {exc}", False)
                root.after(0, reset_ui)
                return

            result = predictor.predict(claim=claim)
            root.after(0, display_output_text, f"Label: {result['label']}", False)
            root.after(0, reset_ui)
            return

        if method == "RAG":
            try:
                predictor = get_predictor()
                root.after(0, set_status, "加载检索库...")
                _ensure_retriever()
            except Exception as exc:
                root.after(0, display_output_text, f"初始化失败：{type(exc).__name__}: {exc}", False)
                root.after(0, reset_ui)
                return

            evidences = retrieve_for_claim(claim, top_k=5)
            if not evidences:
                result = predictor.predict(claim=claim)
                root.after(0, display_output_text, f"Label: {result['label']}\n（检索库无匹配，退化为 Baseline）", False)
            else:
                evidence_text = "\n".join(
                    f"[{e['source']}] (sim={e['similarity']:.2f}) {e['sentence'][:150]}"
                    for e in evidences[:5]
                )
                final_label, _ = aggregate_and_label(claim, evidences, predictor)
                root.after(0, display_output_text,
                    f"Label: {final_label}\n\n📚 检索证据 ({len(evidences)} 条):\n{evidence_text}", False)
            root.after(0, reset_ui)
            return

        if method == "CoT":
            try:
                predictor = get_predictor()
                root.after(0, set_status, "加载检索库...")
                _ensure_retriever()
            except Exception as exc:
                root.after(0, display_output_text, f"初始化失败：{type(exc).__name__}: {exc}", False)
                root.after(0, reset_ui)
                return

            evidences = retrieve_for_claim(claim, top_k=3)
            evidence_text = None
            ev_display = ""
            if evidences:
                evidence_text = "\n".join(
                    f"[{e['source']}] {e['sentence']}" for e in evidences[:3]
                )
                ev_display = "\n".join(
                    f"  [{e['source']}] (sim={e['similarity']:.2f}) {e['sentence'][:120]}"
                    for e in evidences[:3]
                )
                ev_display = f"\n\n📚 检索证据 ({len(evidences)} 条):\n{ev_display}"
            else:
                ev_display = "\n（检索库无匹配，纯知识推理）"

            result = predictor.predict_cot(claim=claim, evidence=evidence_text)
            cot_full_response = result['response']
            root.after(0, display_output_text,
                f"Label: {result['label']}{ev_display}\n\n💡 点击下方按钮查看完整推理过程", True)
            root.after(0, reset_ui)
            return

        root.after(0, display_output_text, "未知方法，请选择 Baseline、RAG 或 CoT。", False)
        root.after(0, reset_ui)

    except Exception as exc:
        root.after(0, display_output_text, f"❌ 验证出错：{type(exc).__name__}: {exc}", False)
        root.after(0, reset_ui)


def reset_ui():
    set_status("")
    verify_button.config(state="normal")


def set_status(text: str):
    status_label.config(text=text)

# -------------------------------
# 批量评估
# -------------------------------

def _norm_label(label: str) -> str:
    """标准化标签为 SUPPORTS / REFUTES / NOT ENOUGH INFO"""
    label = label.upper().strip()
    for lbl in ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]:
        if lbl in label:
            return lbl
    return "NOT ENOUGH INFO"


def _compute_batch_metrics(y_true, y_pred):
    """纯 Python 计算分类指标"""
    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
    n = len(y_true)

    # 混淆矩阵
    cm = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        t, p = _norm_label(t), _norm_label(p)
        cm[t][p] += 1

    correct = sum(cm[lbl][lbl] for lbl in labels)
    accuracy = correct / n if n > 0 else 0.0

    per_class = {}
    macro_p = macro_r = macro_f1 = 0.0
    active = 0
    for lbl in labels:
        tp = cm[lbl][lbl]
        fp = sum(cm[o][lbl] for o in labels if o != lbl)
        fn = sum(cm[lbl][o] for o in labels if o != lbl)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[lbl] = (precision, recall, f1, support)
        if support > 0:
            macro_p += precision
            macro_r += recall
            macro_f1 += f1
            active += 1

    macro_p /= active if active > 0 else 1
    macro_r /= active if active > 0 else 1
    macro_f1 /= active if active > 0 else 1

    # 幻觉率
    false_support = sum(1 for t, p in zip(y_true, y_pred) if t != "SUPPORTS" and p == "SUPPORTS")
    false_refute = sum(1 for t, p in zip(y_true, y_pred) if t != "REFUTES" and p == "REFUTES")
    hallucination_rate = 1.0 - accuracy

    return {
        "accuracy": accuracy, "macro_p": macro_p, "macro_r": macro_r, "macro_f1": macro_f1,
        "per_class": per_class, "hallucination_rate": hallucination_rate,
        "false_support": false_support, "false_refute": false_refute,
    }


def open_batch_eval_window():
    """打开批量评估配置与运行窗口"""
    bw = tk.Toplevel(root)
    bw.title("批量评估")
    bw.geometry("950x750")
    bw.resizable(True, True)

    # --- 配置区 ---
    config_frame = tk.LabelFrame(bw, text="评估配置", font=("Arial", 11, "bold"))
    config_frame.pack(fill="x", padx=15, pady=10)

    tk.Label(config_frame, text="样本数量:", font=("Arial", 11)).grid(row=0, column=0, padx=10, pady=8, sticky="w")
    n_var = tk.IntVar(value=60)
    tk.Spinbox(config_frame, from_=10, to=200, increment=10, textvariable=n_var,
               width=8, font=("Arial", 11)).grid(row=0, column=1, padx=5, pady=8, sticky="w")

    tk.Label(config_frame, text="（建议 ≥50，FEVER 完整数据集 ~15.5万条）", font=("Arial", 9),
             fg="gray").grid(row=0, column=2, padx=5, pady=8, sticky="w")

    method_vars = {
        "Baseline": tk.BooleanVar(value=True),
        "RAG": tk.BooleanVar(value=True),
        "CoT": tk.BooleanVar(value=True),
    }
    ck_frame = tk.Frame(config_frame)
    ck_frame.grid(row=1, column=0, columnspan=3, padx=10, pady=5, sticky="w")
    for mn, mv in method_vars.items():
        tk.Checkbutton(ck_frame, text=mn, variable=mv, font=("Arial", 11)).pack(side="left", padx=15)

    # --- 进度条 ---
    progress_frame = tk.Frame(bw)
    progress_frame.pack(fill="x", padx=15, pady=5)
    progress_bar = ttk.Progressbar(progress_frame, mode="determinate", length=900)
    progress_bar.pack(fill="x")
    progress_label = tk.Label(progress_frame, text="", font=("Arial", 10), fg="gray")
    progress_label.pack(anchor="w")

    # --- 结果区 ---
    result_frame = tk.LabelFrame(bw, text="评估结果", font=("Arial", 11, "bold"))
    result_frame.pack(fill="both", expand=True, padx=15, pady=10)

    result_text = tk.Text(result_frame, height=24, width=100, font=("Consolas", 10),
                          wrap="word", state="disabled")
    result_scrollbar = tk.Scrollbar(result_frame, command=result_text.yview)
    result_text.configure(yscrollcommand=result_scrollbar.set)

    result_text.pack(side="left", fill="both", expand=True, padx=(0, 0))
    result_scrollbar.pack(side="right", fill="y")

    # --- 按钮区 ---
    btn_frame = tk.Frame(bw)
    btn_frame.pack(fill="x", padx=15, pady=10)

    def append_result(line: str):
        result_text.config(state="normal")
        result_text.insert("end", line + "\n")
        result_text.see("end")
        result_text.config(state="disabled")

    run_button = tk.Button(btn_frame, text="开始评估", font=("Arial", 12),
                           bg="#4CAF50", fg="white", width=12)
    run_button.pack(side="left", padx=10)

    save_button = tk.Button(btn_frame, text="保存结果", font=("Arial", 12),
                            bg="#FF9800", fg="white", width=10, state="disabled")
    save_button.pack(side="left", padx=10)

    close_button = tk.Button(btn_frame, text="关闭", font=("Arial", 12),
                             command=bw.destroy, width=10)
    close_button.pack(side="right", padx=10)

    # 用可变容器存储评估结果
    eval_data = {"results": None, "samples": None, "metrics": None}

    def run_batch():
        n_samples = n_var.get()
        selected = [mn for mn, mv in method_vars.items() if mv.get()]
        if not selected:
            messagebox.showwarning("提示", "请至少选择一个评估方法。")
            return

        run_button.config(state="disabled")
        result_text.config(state="normal")
        result_text.delete("1.0", "end")
        result_text.config(state="disabled")

        thread = threading.Thread(target=_do_batch_eval,
                                  args=(bw, n_samples, selected, append_result,
                                        progress_bar, progress_label, run_button,
                                        save_button, eval_data),
                                  daemon=True)
        thread.start()

    run_button.config(command=run_batch)

    def save_results():
        """保存评估结果到 JSON 文件"""
        if eval_data["metrics"] is None:
            messagebox.showwarning("提示", "请先完成评估再保存。")
            return

        from tkinter import filedialog
        from datetime import datetime
        import os

        default_name = f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        default_dir = os.path.join(os.path.dirname(__file__), "data")
        os.makedirs(default_dir, exist_ok=True)
        path = filedialog.asksaveasfilename(
            initialdir=default_dir,
            initialfile=default_name,
            defaultextension=".json",
            filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")],
        )
        if not path:
            return

        metrics = eval_data["metrics"]
        samples = eval_data["samples"]

        output = {
            "timestamp": datetime.now().isoformat(),
            "n_samples": len(samples) if samples else 0,
            "methods": {},
            "samples": [],
        }

        for mn, m in metrics.items():
            output["methods"][mn] = {
                "accuracy": m["accuracy"],
                "macro_precision": m["macro_p"],
                "macro_recall": m["macro_r"],
                "macro_f1": m["macro_f1"],
                "hallucination_rate": m["hallucination_rate"],
                "per_class": {
                    lbl: {
                        "precision": m["per_class"][lbl][0],
                        "recall": m["per_class"][lbl][1],
                        "f1": m["per_class"][lbl][2],
                        "support": m["per_class"][lbl][3],
                    }
                    for lbl in ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
                },
            }

        for s in (samples or []):
            output["samples"].append({
                "id": s["id"],
                "claim": s["claim"],
                "label": s["label"],
            })

        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        append_result(f"\n📁 结果已保存至: {path}")
        messagebox.showinfo("保存成功", f"评估结果已保存到:\n{path}")

    save_button.config(command=save_results)


def _do_batch_eval(bw, n_samples, methods, append_result, progress_bar, progress_label,
                   run_button, save_button, eval_data):
    """后台执行批量评估（并发 API 调用）"""
    try:
        # 1. 加载检索库
        append_result("📂 加载检索库（FEVER train）...")
        corpus = load_retrieval_corpus()
        init_retrieval_index(corpus)
        append_result(f"   检索库: {len(corpus):,} 条")

        # 2. 加载测试集
        append_result("📂 加载测试集（FEVER paper_dev）...")
        samples = load_test_data(n_samples=n_samples)
        y_true = [s["label"] for s in samples]
        append_result(f"   测试集: {len(samples)} 条  (检索库/测试集分离，无数据泄露)")

        from collections import Counter
        dist = Counter(y_true)
        append_result(f"   SUPPORTS: {dist.get('SUPPORTS', 0)}  REFUTES: {dist.get('REFUTES', 0)}  NEI: {dist.get('NOT ENOUGH INFO', 0)}")

        all_metrics = {}
        total = len(samples)
        n_methods = len(methods)
        step_idx = 0
        MAX_WORKERS = 5
        progress_lock = threading.Lock()
        completed_count = [0]  # mutable for closure

        def _run_method_concurrent(method_name, task_fn, task_items):
            """并发执行某方法的所有样本，task_fn(sample) -> (idx, pred)"""
            nonlocal step_idx
            y_pred = [""] * total
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = {ex.submit(task_fn, item): item for item in task_items}
                for f in as_completed(futures):
                    idx, pred = f.result()
                    y_pred[idx] = pred
                    with progress_lock:
                        completed_count[0] += 1
                        pct = (step_idx * total + completed_count[0]) / (total * n_methods) * 100
                        sample = samples[idx]
                        bw.after(0, lambda p=pct, i=completed_count[0], pr=pred, c=sample["claim"][:50], mn=method_name: (
                            progress_bar.configure(value=p),
                            progress_label.configure(text=f"{mn} [{i}/{total}] {c}... → {pr}")
                        ))
            return y_pred

        # ── Baseline ──
        if "Baseline" in methods:
            append_result("\n" + "=" * 50)
            append_result(f"  任务一：Baseline (并发={MAX_WORKERS})")
            append_result("=" * 50)
            predictor = get_predictor()

            completed_count[0] = 0
            y_pred = _run_method_concurrent("Baseline",
                lambda s: (s[0], _safe_predict(predictor, samples[s[0]]["claim"])),
                list(enumerate(samples)))

            metrics = _compute_batch_metrics(y_true, y_pred)
            all_metrics["Baseline"] = metrics
            _print_method_report(append_result, "Baseline", metrics)
            step_idx += 1

        # ── RAG ──
        if "RAG" in methods:
            append_result("\n" + "=" * 50)
            append_result(f"  任务二：RAG (并发={MAX_WORKERS})")
            append_result("=" * 50)
            predictor = get_predictor()

            completed_count[0] = 0
            y_pred = _run_method_concurrent("RAG",
                lambda s: (s[0], _safe_rag(predictor, samples[s[0]]["claim"])),
                list(enumerate(samples)))

            metrics = _compute_batch_metrics(y_true, y_pred)
            all_metrics["RAG"] = metrics
            _print_method_report(append_result, "RAG", metrics)
            step_idx += 1

        # ── CoT ──
        if "CoT" in methods:
            append_result("\n" + "=" * 50)
            append_result(f"  任务三：CoT (并发={MAX_WORKERS})")
            append_result("=" * 50)
            predictor = get_predictor()

            completed_count[0] = 0
            y_pred = _run_method_concurrent("CoT",
                lambda s: (s[0], _safe_cot(predictor, samples[s[0]]["claim"])),
                list(enumerate(samples)))

            metrics = _compute_batch_metrics(y_true, y_pred)
            all_metrics["CoT"] = metrics
            _print_method_report(append_result, "CoT", metrics)

        # ── 方法对比 ──
        if len(all_metrics) >= 2:
            _print_comparison(append_result, all_metrics)

        eval_data["samples"] = samples
        eval_data["metrics"] = all_metrics

        progress_bar["value"] = 100
        progress_label.config(text="✅ 评估完成！")
        append_result("\n✅ 批量评估完成！")
        save_button.config(state="normal")

    except Exception as exc:
        append_result(f"\n❌ 评估出错: {type(exc).__name__}: {exc}")
        import traceback
        append_result(traceback.format_exc())
    finally:
        run_button.config(state="normal")


def _safe_predict(predictor, claim: str) -> str:
    try:
        return predictor.predict(claim=claim)["label"]
    except Exception:
        return "NOT ENOUGH INFO"


def _safe_rag(predictor, claim: str) -> str:
    try:
        evidences = retrieve_for_claim(claim, top_k=5)
        if not evidences:
            return predictor.predict(claim=claim)["label"]
        final_label, _ = aggregate_and_label(claim, evidences, predictor)
        return final_label
    except Exception:
        return "NOT ENOUGH INFO"


def _safe_cot(predictor, claim: str) -> str:
    try:
        evidences = retrieve_for_claim(claim, top_k=3)
        evidence_text = None
        if evidences:
            evidence_text = "\n".join(f"[{e['source']}] {e['sentence']}" for e in evidences[:3])
        return predictor.predict_cot(claim=claim, evidence=evidence_text)["label"]
    except Exception:
        return "NOT ENOUGH INFO"


def _print_method_report(append_result, method_name, metrics):
    """打印单个方法报告"""
    append_result(f"\n  Accuracy          : {metrics['accuracy']:.2%}")
    append_result(f"  Macro Precision   : {metrics['macro_p']:.2%}")
    append_result(f"  Macro Recall      : {metrics['macro_r']:.2%}")
    append_result(f"  Macro F1-score    : {metrics['macro_f1']:.2%}")
    append_result("")
    labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
    append_result(f"  {'Class':<22s} {'Precision':>10s} {'Recall':>10s} {'F1-score':>10s} {'Support':>8s}")
    append_result("  " + "-" * 62)
    for lbl in labels:
        p, r, f1, s = metrics["per_class"][lbl]
        append_result(f"  {lbl:<22s} {p:>10.2%} {r:>10.2%} {f1:>10.2%} {s:>8d}")
    append_result(f"\n  【幻觉分析】")
    append_result(f"  总体幻觉率 (1-Acc)        : {metrics['hallucination_rate']:.2%}")
    append_result(f"  虚假支持 (False SUPPORTS) : {metrics['false_support']} 条")
    append_result(f"  虚假反驳 (False REFUTES)  : {metrics['false_refute']} 条")


def _print_comparison(append_result, all_metrics):
    """打印方法对比表"""
    methods = list(all_metrics.keys())
    append_result("\n" + "=" * 70)
    append_result("  📊 方法对比总览")
    append_result("=" * 70)

    metric_items = [
        ("Accuracy", "accuracy"), ("Macro Precision", "macro_p"),
        ("Macro Recall", "macro_r"), ("Macro F1-score", "macro_f1"),
        ("Hallucination Rate", "hallucination_rate"),
    ]

    append_result(f"  {'指标':<22s}" + "".join(f" {m:>14s}" for m in methods))
    append_result("  " + "-" * (22 + 14 * len(methods)))
    for cn, ck in metric_items:
        row = f"  {cn:<22s}"
        for m in methods:
            row += f" {all_metrics[m][ck]:>14.2%}"
        append_result(row)

    append_result(f"\n  Per-Class F1-score:")
    append_result(f"  {'Class':<22s}" + "".join(f" {m:>14s}" for m in methods))
    append_result("  " + "-" * (22 + 14 * len(methods)))
    for lbl in ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]:
        row = f"  {lbl:<22s}"
        for m in methods:
            f1 = all_metrics[m]["per_class"][lbl][2]
            row += f" {f1:>14.2%}"
        append_result(row)


# -------------------------------
# 动态调整输入框宽度
# -------------------------------
def adjust_text_width(event=None):
    lines = claim_input.get("1.0", "end-1c").split("\n")
    max_len = max(len(line) for line in lines) if lines else 0
    new_width = min(max_len + 5, 200)  # 限制最大宽度 200 个字符
    claim_input.config(width=new_width)

# -------------------------------
# 主窗口
# -------------------------------
root = tk.Tk()
root.title("大模型事实校验  —  DeepSeek API")
root.geometry("1000x750")
root.resizable(True, True)

# -------------------------------
# API Key 设置栏
# -------------------------------
api_frame = tk.Frame(root)
api_frame.pack(fill="x", padx=20, pady=(10, 0))

tk.Label(api_frame, text="API Key:", font=("Arial", 11)).pack(side="left")

api_key_var = tk.StringVar(value=_load_api_key())
api_entry = tk.Entry(api_frame, textvariable=api_key_var, font=("Arial", 11),
                     width=45, show="*")
api_entry.pack(side="left", padx=5)

api_status = tk.Label(api_frame, text="", font=("Arial", 10), fg="gray")
api_status.pack(side="left", padx=10)

def on_api_save():
    key = api_key_var.get().strip()
    if not key:
        api_status.config(text="请输入 Key", fg="red")
        return
    _save_api_key(key)
    reset_predictor()
    try:
        get_predictor(api_key=key)
        api_status.config(text="✅ 已连接 DeepSeek", fg="green")
    except Exception as e:
        api_status.config(text=f"❌ {e}", fg="red")

def on_api_toggle_show():
    if api_entry.cget("show") == "*":
        api_entry.config(show="")
        show_btn.config(text="隐藏")
    else:
        api_entry.config(show="*")
        show_btn.config(text="显示")

save_btn = tk.Button(api_frame, text="连接", command=on_api_save,
                     font=("Arial", 10), bg="#4CAF50", fg="white", width=6)
save_btn.pack(side="left", padx=5)

show_btn = tk.Button(api_frame, text="显示", command=on_api_toggle_show,
                     font=("Arial", 10), width=5)
show_btn.pack(side="left")

# 启动时自动连接
if _load_api_key():
    try:
        get_predictor()
        api_status.config(text="✅ 已连接 DeepSeek", fg="green")
    except Exception:
        api_status.config(text="⚠ Key 无效，请重新设置", fg="orange")

# 输入框标签
tk.Label(root, text="请输入需要判断的事实（陈述句）:", font=("Arial", 12)).pack(anchor="w", padx=20, pady=10)

# 输入框 + 滚动条 Frame
input_frame = tk.Frame(root)
input_frame.pack(fill="x", padx=20, pady=5)

# 滚动条
scrollbar = tk.Scrollbar(input_frame)
scrollbar.pack(side="right", fill="y")

# 多行输入框
claim_input = tk.Text(input_frame, height=3, width=80, font=("Arial", 12), wrap="word", yscrollcommand=scrollbar.set)
claim_input.pack(side="left", fill="x", expand=True)
scrollbar.config(command=claim_input.yview)

# 绑定按键事件调整宽度
claim_input.bind("<KeyRelease>", adjust_text_width)

# 验证方法选择
method_var = tk.StringVar(value="Baseline")
tk.Label(root, text="选择验证方法:", font=("Arial", 12)).pack(anchor="w", padx=20, pady=10)

methods_frame = tk.Frame(root)
methods_frame.pack(anchor="w", padx=20, pady=5)

tk.Radiobutton(methods_frame, text="基于大模型的直接事实判断（Baseline）", variable=method_var, value="Baseline").pack(anchor="w")
tk.Radiobutton(methods_frame, text="基于检索增强的事实校验（RAG）", variable=method_var, value="RAG").pack(anchor="w")
tk.Radiobutton(methods_frame, text="基于推理的事实校验（CoT）", variable=method_var, value="CoT").pack(anchor="w")

# 提交按钮
btn_frame = tk.Frame(root)
btn_frame.pack(pady=15)

verify_button = tk.Button(btn_frame, text="验证事实", command=verify_claim, font=("Arial", 12), bg="#4CAF50", fg="white")
verify_button.pack(side="left", padx=10)

batch_eval_button = tk.Button(btn_frame, text="批量评估", command=open_batch_eval_window,
                               font=("Arial", 12), bg="#2196F3", fg="white")
batch_eval_button.pack(side="left", padx=10)

# 状态提示标签
status_label = tk.Label(root, text="", font=("Arial", 11), fg="gray")
status_label.pack(anchor="w", padx=20, pady=2)

# 输出结果区域（可滚动 Text）
output_frame = tk.Frame(root)
output_frame.pack(pady=10, padx=20, anchor="w", fill="both", expand=True)

output_scrollbar = tk.Scrollbar(output_frame)
output_scrollbar.pack(side="right", fill="y")

output_text = tk.Text(output_frame, height=10, font=("Microsoft YaHei", 11), fg="#1a1a2e",
                      wrap="word", yscrollcommand=output_scrollbar.set, state="disabled")
output_text.pack(side="left", fill="both", expand=True)
output_scrollbar.config(command=output_text.yview)

# CoT 详情按钮（初始隐藏）
cot_btn = tk.Button(root, text="查看完整 CoT 推理", command=show_cot_details,
                    font=("Arial", 11), bg="#2196F3", fg="white", state="disabled")
cot_btn.pack(pady=(0, 10))

root.mainloop()