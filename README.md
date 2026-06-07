# 大模型事实校验 — 课程大作业二

基于 FEVER 数据集的事实校验系统，对比三种方法在事实验证任务上的表现。

## 三种方法

| 方法 | 说明 | 准确率 |
|------|------|:--:|
| **Baseline** | DeepSeek-V3 直接利用自身知识判断 | 57.7% |
| **RAG** | 语义向量检索 + 证据增强判断 | 42.8% |
| **CoT** | 检索证据 + Chain-of-Thought 逐步推理 | **64.3%** |

> 三轮 600 条真随机采样平均。CoT 比 Baseline 稳定提升 **+6.5pp**，标准差仅 ±0.05pp。

## 技术栈

| 组件 | 选型 |
|------|------|
| 大语言模型 | DeepSeek-V3 (`deepseek-chat`) |
| 向量检索 | `all-MiniLM-L6-v2` (384维)，145K 训练集向量索引 |
| 数据集 | FEVER v1.0 (train + paper_dev) |
| 评估 | Python CLI + Tkinter GUI，5 并发 ThreadPoolExecutor |

## 项目结构

```
├── scripts/
│   ├── judge.py              DeepSeek API 事实验证（Baseline / RAG / CoT）
│   ├── retriever.py          语义向量检索器（VectorIndex + 余弦相似度搜索）
│   └── fever_loader.py       FEVER 数据集加载（检索库/测试集分离）
├── data/
│   ├── fever_train.jsonl     检索库（145,449 条，33MB）
│   ├── fever_dev.jsonl       测试集（9,999 条，2MB）
│   ├── vector_index.npz      向量索引缓存（首次运行自动生成，207MB）
│   └── *eval_results*.json   历史评估结果（2 轮）
├── charts/                   实验数据可视化图表（6 张，基于实际 JSON 生成）
├── eval.py                   命令行批量评估（5 并发，--workers/--seed/--methods）
├── fact_verification_gui.py  Tkinter 图形界面（单条验证含检索证据 + 批量评估含并发）
├── demo.py                   快速演示脚本
├── 实验报告.md                完整实验报告（含三轮可复现数据 + 错误分析）
├── requirements.txt          依赖
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 设置 API Key

**Windows:**
```cmd
set DEEPSEEK_API_KEY=sk-xxxxxxxx
```

**Linux/macOS:**
```bash
export DEEPSEEK_API_KEY=sk-xxxxxxxx
```

注册获取: https://platform.deepseek.com

### 3. 运行

```bash
# 命令行批量评估（默认 60 条，5 并发）
python eval.py --n_samples 600

# 指定并发数 + 固定种子复现
python eval.py --n_samples 600 --workers 8 --seed 42

# 只跑 Baseline + CoT（跳过慢的 RAG）
python eval.py --n_samples 100 --methods Baseline,CoT

# 图形界面（单条验证 + 批量评估）
python fact_verification_gui.py

# 快速演示（需先设 API Key）
python demo.py
```

## 评估指标

- **Accuracy**：总体正确率（三轮平均：Bl 57.7% / RAG 42.8% / CoT 64.3%）
- **Per-Class Precision / Recall / F1**：SUPPORTS / REFUTES / NEI 各类别细致评估
- **Macro F1**：三类平均（CoT 62% > Baseline 53% > RAG 40%）
- **Hallucination Rate**：模型错误判断率，含 False SUPPORTS / False REFUTES 细分

## 实验结论

1. **CoT 全面最优**：三轮随机采样验证，CoT 平均 64.3% vs Baseline 57.7%，稳定 +6.5pp，标准差 ±0.05pp
2. **RAG 结构缺陷**：证据不加推理框架直接注入 → 模型过度保守，SUPPORTS Recall 仅 12-13%，NEI 预测占 83%
3. **NEI 是根本挑战**：所有方法 NEI Recall < 30%。LLM 天然倾向给出确定判断而非承认「不知道」
4. **推理深度 = 准确率增益**：CoT 的三步推理（分析→查证→结论）是把证据从噪声转化为信号的关键

详见 [实验报告.md](实验报告.md) 
