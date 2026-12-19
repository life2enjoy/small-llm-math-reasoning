"""LoRA fine-tuning on GSM8K train solutions (chain-of-thought SFT).

The training prompt matches the zs_cot inference prompt, so the fine-tuned model is
evaluated with `--method zs_cot` against the same base model.

Example:
    python -m mathllm.train_lora --model Qwen/Qwen2.5-1.5B-Instruct --output checkpoints/qwen2.5-1.5b-gsm8k-lora
"""
from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from .data import Example, load_examples
from .prompts import build_messages


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-len", type=int, default=768)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--limit", type=int, default=None, help="use only N training examples (for smoke tests)")
    p.add_argument("--data", default=None,
                   help="jsonl with question/solution rows (e.g. from mathllm.self_distill); "
                        "default: human-written GSM8K train solutions")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    return args


class SFTDataset(Dataset):
    """Tokenized chat examples; loss is computed only on the assistant's solution tokens."""

    def __init__(self, tok, examples, max_len):
        self.items = []
        for ex in examples:
            msgs = build_messages("zs_cot", ex.question)
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": ex.solution}], tokenize=False)
            prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            input_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
            prompt_length = min(len(prompt_ids), len(input_ids))
            labels = [-100] * prompt_length + input_ids[prompt_length:]
            self.items.append({"input_ids": input_ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id):
    def collate(batch):
        batch_shape = (len(batch), max(len(item["input_ids"]) for item in batch))
        input_ids = torch.full(batch_shape, pad_id, dtype=torch.long)
        labels = torch.full(batch_shape, -100, dtype=torch.long)
        attention_mask = torch.zeros(batch_shape, dtype=torch.long)
        for i, item in enumerate(batch):
            length = len(item["input_ids"])
            input_ids[i, :length] = torch.tensor(item["input_ids"])
            labels[i, :length] = torch.tensor(item["labels"])
            attention_mask[i, :length] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}

    return collate


def main():
    args = parse_args()
    out = Path(args.output)
    if args.data:
        with open(args.data, encoding="utf-8") as f:
            rows = map(json.loads, islice(f, args.limit))
            examples = [Example(row["id"], row["question"], float(row["answer"]), row["solution"])
                        for row in rows]
    else:
        examples = load_examples("gsm8k", "train", args.limit)
    if not examples:
        raise SystemExit("No training examples found.")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train = SFTDataset(tok, examples, args.max_len)
    print(f"training examples: {len(train)}")

    targs = TrainingArguments(
        output_dir=str(out / "trainer"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10, save_strategy="no",
        bf16=True, report_to="none", remove_unused_columns=False, seed=0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train, data_collator=make_collator(tok.pad_token_id))
    trainer.train()

    out.mkdir(parents=True, exist_ok=True)
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")


if __name__ == "__main__":
    main()
