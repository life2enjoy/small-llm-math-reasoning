"""Answer extraction and scoring."""
from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional

NUM = r"-?\d[\d,]*(?:\.\d+)?"
_ANSWER_IS = re.compile(r"answer is[:\s]*\$?\s*(" + NUM + ")", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*\$?(" + NUM + r")\s*\}")
_ANY = re.compile(NUM)


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def extract_answer(text: str) -> Optional[float]:
    """Prefer 'The answer is N', then \\boxed{N}, then the last number in the text."""
    for pattern in (_ANSWER_IS, _BOXED):
        found = pattern.findall(text)
        if found:
            return _to_float(found[-1])
    found = _ANY.findall(text)
    return _to_float(found[-1]) if found else None


def is_correct(pred: Optional[float], gold: float) -> bool:
    return pred is not None and abs(pred - gold) < 1e-4


def majority_vote(preds: List[Optional[float]]) -> Optional[float]:
    valid = [round(p, 4) for p in preds if p is not None]
    return Counter(valid).most_common(1)[0][0] if valid else None
