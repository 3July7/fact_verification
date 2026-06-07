"""
DeepSeek API 事实验证器

通过 DeepSeek API 进行事实校验（Baseline / RAG / CoT）。
新用户免费 1000 万 token。

使用前: set DEEPSEEK_API_KEY=sk-xxxxxxxx
注册: https://platform.deepseek.com
"""

import os
import re
import requests
from typing import Dict, List, Tuple


class DeepSeekFactChecker:
    """DeepSeek API 版本的事实校验器"""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "请设置 DEEPSEEK_API_KEY 环境变量:\n"
                "  set DEEPSEEK_API_KEY=sk-xxxxxxxx\n"
                "  注册获取: https://platform.deepseek.com"
            )

        self.api_url = "https://api.deepseek.com/v1/chat/completions"
        self.model = "deepseek-chat"
        print(f"DeepSeek API 就绪 (model: {self.model})")

    def _call_api(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> str:
        """调用 DeepSeek API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }

        try:
            resp = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except requests.exceptions.RequestException as e:
            print(f"  [API ERROR] {e}")
            return ""

    # ========================================
    # 标签解析（与 judge.py 一致）
    # ========================================

    @staticmethod
    def _parse_label(output: str) -> str:
        text = output.upper()
        m = re.search(r'LABEL\s*:\s*(SUPPORTS|REFUTES|NOT\s*ENOUGH\s*INFO)', text)
        if m:
            return 'NOT ENOUGH INFO' if 'NOT' in m.group(1) else m.group(1).strip()
        m = re.search(r'ANSWER\s*:\s*(SUPPORTS|REFUTES|NOT\s*ENOUGH\s*INFO)', text)
        if m:
            return 'NOT ENOUGH INFO' if 'NOT' in m.group(1) else m.group(1).strip()
        lines = [l.strip() for l in output.strip().split('\n') if l.strip()]
        if lines:
            last = lines[-1].upper()
            for lbl in ['NOT ENOUGH INFO', 'SUPPORTS', 'REFUTES']:
                if last == lbl:
                    return lbl
        if 'NOT ENOUGH INFO' in text or 'NOTENOUGHINFO' in text:
            return 'NOT ENOUGH INFO'
        if 'SUPPORTS' in text:
            return 'SUPPORTS'
        if 'REFUTES' in text:
            return 'REFUTES'
        if re.search(r'\b(TRUE|CORRECT|YES|ACCURATE|FACTUAL)\b', text):
            return 'SUPPORTS'
        if re.search(r'\b(FALSE|INCORRECT|WRONG|MISTAKE)\b', text):
            return 'REFUTES'
        return 'NOT ENOUGH INFO'

    @staticmethod
    def _extract_cot_label(output: str) -> str:
        text = output.upper()
        m = re.search(
            r'FINAL\s*ANSWER\s*:\s*(SUPPORTS|REFUTES|NOT\s*ENOUGH\s*INFO)',
            text
        )
        if m:
            label = m.group(1).strip()
            return 'NOT ENOUGH INFO' if 'NOT' in label else label
        return DeepSeekFactChecker._parse_label(output)

    # ========================================
    # 公共提示词
    # ========================================

    _FEWSHOT = """Examples:

Claim: The Eiffel Tower is located in Paris.
Label: SUPPORTS

Claim: Water freezes at 100 degrees Celsius.
Label: REFUTES

Claim: The Eiffel Tower is the tallest structure in Europe.
Label: NOT ENOUGH INFO

Claim: Beijing is the capital of China.
Label: SUPPORTS

Claim: The Sun revolves around the Earth.
Label: REFUTES

Claim: AI will surpass human intelligence by 2030.
Label: NOT ENOUGH INFO
"""

    # ========================================
    # 任务一/二：直接判断（Baseline / RAG）
    # ========================================

    def predict(self, claim: str, evidence: str = None) -> Dict[str, str]:
        if evidence:
            prompt = f"""{evidence}

{self._FEWSHOT}
Claim: {claim}
Label:"""
        else:
            prompt = f"""You are a fact-checking system. Given a claim, you must verify it using your world knowledge.

{self._FEWSHOT}
Now verify this claim:
Claim: {claim}
Label:"""

        output = self._call_api(prompt, max_tokens=80)
        label = self._parse_label(output)
        return {"label": label, "response": output}

    # ========================================
    # 任务三：CoT 逐步推理
    # ========================================

    def predict_cot(self, claim: str, evidence: str = None) -> Dict[str, str]:
        if evidence:
            prompt = f"""You are a fact-checking system. Think step by step, then give your final answer.

Important: The evidence below may not be relevant. If unrelated, ignore it and use your own knowledge.

Evidence information:
{evidence}

{self._FEWSHOT}
Now verify this claim step by step:
Claim: {claim}

Step 1: Analyze what the claim states.
Step 2: Check if the evidence is relevant, and against known facts.
Step 3: Reach a conclusion.

Final Answer:"""
        else:
            prompt = f"""You are a fact-checking system. Think step by step, then give your final answer.

{self._FEWSHOT}
Now verify this claim step by step using your knowledge:
Claim: {claim}

Step 1: Analyze what the claim states.
Step 2: Check against known facts.
Step 3: Reach a conclusion.

Final Answer:"""

        output = self._call_api(prompt, max_tokens=256)
        label = self._extract_cot_label(output)
        return {"label": label, "response": output}


# ========================================
# RAG 证据聚合
# ========================================

def aggregate_and_label(claim: str,
                        evidences: List[Dict],
                        predictor: DeepSeekFactChecker
                        ) -> Tuple[str, List[Dict]]:
    """合并所有证据为一段文本，一次 API 调用完成判断"""
    if not evidences:
        result = predictor.predict(claim=claim)
        return result["label"], []

    evidence_text = "\n".join(
        f"[{e['source']}] {e['sentence']}" for e in evidences
    )
    result = predictor.predict(claim=claim, evidence=evidence_text)
    for e in evidences:
        e["label"] = result["label"]
    return result["label"], evidences


# ========================================
# 测试
# ========================================

if __name__ == "__main__":
    import sys

    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("请先设置 API Key:")
        print("  set DEEPSEEK_API_KEY=sk-xxxxxxxx")
        print("  (注册: https://platform.deepseek.com)")
        sys.exit(1)

    checker = DeepSeekFactChecker()

    r = checker.predict(claim="The Eiffel Tower is located in Berlin.")
    print(f"Baseline: {r['label']}")

    r2 = checker.predict(claim="The Eiffel Tower is located in Berlin.",
                         evidence="The Eiffel Tower is a landmark in Paris, France.")
    print(f"RAG:      {r2['label']}")

    r3 = checker.predict_cot(claim="The Eiffel Tower is located in Berlin.")
    print(f"CoT:      {r3['label']}")
