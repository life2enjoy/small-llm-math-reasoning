"""Build a self-distillation (rejection-sampling) SFT set from the model's own correct solutions.

For each GSM8K *train* problem, sample k zero-shot-CoT solutions from the base model and keep
the ones whose final answer matches the gold answer (at most --keep per problem, deduplicated).
This gives the second LoRA run a training set of solutions written by the base model.

    python -m mathllm.self_distill --model Qwen/Qwen2.5-1.5B-Instruct --out data/qwen1.5b_rft.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_examples
from .evaluate import extract_answer, is_correct
from .infer import generate_vllm
from .prompts import build_messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--keep", type=int, default=2, help="max correct solutions kept per problem")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.samples < 1 or args.keep < 1:
        p.error("--samples and --keep must be positive")

    from transformers import AutoTokenizer

    train = load_examples("gsm8k", "train", args.limit)
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template(build_messages("zs_cot", ex.question), tokenize=False, add_generation_prompt=True)
               for ex in train]
    gens = generate_vllm(args.model, prompts, args.samples, args.temperature, 0.95, args.max_new_tokens, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rows, n_solved = 0, 0
    with out.open("w", encoding="utf-8") as f:
        for ex, outs in zip(train, gens):
            kept = []
            for o in outs:
                o = o.strip()
                # require the explicit answer sentence so the model also learns the output format
                if "answer is" in o[-80:].lower() and is_correct(extract_answer(o), ex.answer) and o not in kept:
                    kept.append(o)
                if len(kept) == args.keep:
                    break
            n_solved += bool(kept)
            for sol in kept:
                f.write(json.dumps({"id": ex.id, "question": ex.question, "solution": sol, "answer": ex.answer},
                                   ensure_ascii=False) + "\n")
                n_rows += 1
    print(f"problems with >=1 correct sample: {n_solved}/{len(train)} ({n_solved / len(train):.1%}); "
          f"wrote {n_rows} training rows to {out}")


if __name__ == "__main__":
    main()
