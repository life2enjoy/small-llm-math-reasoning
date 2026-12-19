"""Dataset loading for GSM8K and SVAMP."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from itertools import islice
from typing import List, Optional


@dataclass
class Example:
    id: str
    question: str
    answer: float
    solution: Optional[str] = None  # cleaned chain-of-thought (GSM8K only)


def format_number(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


def _gsm8k_final(answer: str) -> float:
    return float(answer.split("####")[-1].strip().replace(",", ""))


def clean_gsm8k_solution(answer: str) -> str:
    """Strip calculator annotations (<<3*4=12>>) and end with a fixed answer sentence."""
    body = answer.split("####")[0]
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe answer is {format_number(_gsm8k_final(answer))}."


def load_examples(name: str, split: str = "test", limit: Optional[int] = None) -> List[Example]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    from datasets import load_dataset

    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        return [
            Example(f"gsm8k-{split}-{i}", r["question"], _gsm8k_final(r["answer"]), clean_gsm8k_solution(r["answer"]))
            for i, r in enumerate(islice(ds, limit))
        ]
    if name == "svamp":
        ds = load_dataset("ChilleD/SVAMP", split=split)
        examples = []
        for r in islice(ds, limit):
            body = r["Body"].strip()
            if not body.endswith((".", "?", "!")):
                body += "."
            examples.append(Example(r["ID"], f"{body} {r['Question'].strip()}", float(r["Answer"])))
        return examples
    raise ValueError(f"unknown dataset: {name}")


def fewshot_examples(k: int, seed: int = 0) -> List[Example]:
    """Fixed k demonstrations sampled from the GSM8K *train* split (never the test set)."""
    train = load_examples("gsm8k", "train")
    return random.Random(seed).sample(train, k)
