"""Prompt construction for each reasoning method."""
from __future__ import annotations

from typing import Dict, List, Optional

from .data import Example

SYSTEM = "You are a helpful assistant that solves grade-school math word problems."
COT_SUFFIX = 'Let\'s think step by step. At the end, write "The answer is" followed by the final number.'
DIRECT_SUFFIX = 'Do not show your work. Reply with only "The answer is" followed by the final number.'

# fs_cot_sc = few-shot CoT + self-consistency (majority vote over sampled solutions)
METHODS = ["direct", "zs_cot", "fs_cot", "fs_cot_sc"]


def build_messages(method: str, question: str, shots: Optional[List[Example]] = None) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM}]
    if method == "direct":
        msgs.append({"role": "user", "content": f"{question}\n\n{DIRECT_SUFFIX}"})
    elif method == "zs_cot":
        msgs.append({"role": "user", "content": f"{question}\n\n{COT_SUFFIX}"})
    elif method in ("fs_cot", "fs_cot_sc"):
        assert shots, "few-shot methods need demonstrations"
        for s in shots:
            msgs.append({"role": "user", "content": f"{s.question}\n\n{COT_SUFFIX}"})
            msgs.append({"role": "assistant", "content": s.solution})
        msgs.append({"role": "user", "content": f"{question}\n\n{COT_SUFFIX}"})
    else:
        raise ValueError(f"unknown method: {method}")
    return msgs
