"""Run a model on a math dataset with a given prompting method and score it.

Example:
    python -m mathllm.infer --model Qwen/Qwen2.5-3B-Instruct --dataset gsm8k --method fs_cot
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

from .data import fewshot_examples, load_examples
from .evaluate import extract_answer, is_correct, majority_vote
from .prompts import METHODS, build_messages


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model id or local path")
    p.add_argument("--lora", default=None, help="path to a PEFT LoRA adapter applied on top of --model")
    p.add_argument("--tag", default=None, help="name used in result paths; defaults to the model name")
    p.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "svamp"])
    p.add_argument("--method", default="zs_cot", choices=METHODS)
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N problems")
    p.add_argument("--n-shots", type=int, default=8)
    p.add_argument("--sc-samples", type=int, default=5, help="samples per problem for self-consistency")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    return p.parse_args()


def load_vllm(model, seed, lora=None):
    """Load the base model and optionally register a LoRA adapter for generation."""
    from vllm import LLM

    lora_options = {}
    lora_request = None
    if lora:
        from vllm.lora.request import LoRARequest

        adapter_dir = Path(lora).resolve()
        config = json.loads((adapter_dir / "adapter_config.json").read_text())
        lora_options = {"enable_lora": True, "max_lora_rank": max(8, config["r"]), "max_loras": 1}
        lora_request = LoRARequest("adapter", 1, str(adapter_dir))

    llm = LLM(
        model=model,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        seed=seed,
        **lora_options,
    )
    return llm, lora_request


def generate_vllm(model, prompts, n, temperature, top_p, max_new_tokens, seed, lora=None) -> List[List[str]]:
    from vllm import SamplingParams

    llm, lora_request = load_vllm(model, seed, lora)
    params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed)
    outputs = llm.generate(prompts, params, lora_request=lora_request)
    return [[sample.text for sample in result.outputs] for result in outputs]


def main():
    args = parse_args()
    from transformers import AutoTokenizer

    tag = args.tag or Path(args.model.rstrip("/")).name + ("-LoRA" if args.lora else "")
    out_dir = Path(args.out) / tag / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples(args.dataset, "test", args.limit)
    shots = None
    if args.method in ("fs_cot", "fs_cot_sc"):
        shots = fewshot_examples(args.n_shots, args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [
        tok.apply_chat_template(build_messages(args.method, ex.question, shots), tokenize=False, add_generation_prompt=True)
        for ex in examples
    ]

    use_voting = args.method == "fs_cot_sc"
    n, temperature, top_p = 1, 0.0, 1.0
    if use_voting:
        n, temperature, top_p = args.sc_samples, 0.7, 0.95
    max_new = 64 if args.method == "direct" else args.max_new_tokens

    print(f"[{tag}] {args.dataset}/{args.method}: {len(examples)} problems, n={n}")

    t0 = time.time()
    gens = generate_vllm(args.model, prompts, n, temperature, top_p, max_new, args.seed, args.lora)
    elapsed = time.time() - t0

    correct = 0
    with (out_dir / f"{args.method}.jsonl").open("w", encoding="utf-8") as f:
        for example, solutions in zip(examples, gens):
            answers = [extract_answer(solution) for solution in solutions]
            prediction = majority_vote(answers) if use_voting else answers[0]
            matched = is_correct(prediction, example.answer)
            correct += matched
            row = {
                "id": example.id,
                "question": example.question,
                "gold": example.answer,
                "pred": prediction,
                "correct": matched,
                "outputs": solutions,
                "sample_preds": answers,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = {"model": args.model, "lora": args.lora, "tag": tag, "dataset": args.dataset, "method": args.method,
               "n_problems": len(examples), "correct": correct, "accuracy": correct / len(examples),
               "seconds": round(elapsed, 1), "backend": "vllm", "n_shots": args.n_shots if shots else 0,
               "samples": n}
    (out_dir / f"{args.method}.metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[{tag}] {args.dataset}/{args.method}: accuracy = {metrics['accuracy']:.4f} "
          f"({correct}/{len(examples)}) in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
