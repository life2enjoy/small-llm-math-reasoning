"""Compare the base Qwen model and a LoRA adapter on a few math problems."""

import argparse
from pathlib import Path

from .evaluate import extract_answer, is_correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lora", type=Path, required=True, help="adapter directory from train_lora")
    parser.add_argument("--ids", nargs="+", default=["gsm8k-test-36", "gsm8k-test-241", "gsm8k-test-374"])
    parser.add_argument("--custom", help="one additional question to try")
    args = parser.parse_args()
    if not (args.lora / "adapter_config.json").is_file():
        parser.error("--lora must point to a directory containing adapter_config.json")

    from transformers import AutoTokenizer
    from vllm import SamplingParams

    from .data import load_examples
    from .infer import load_vllm
    from .prompts import build_messages

    test = {example.id: example for example in load_examples("gsm8k")}
    for example_id in args.ids:
        if example_id not in test:
            parser.error(f"unknown GSM8K test ID: {example_id}")
    problems = [(example_id, test[example_id].question, test[example_id].answer) for example_id in args.ids]
    if args.custom:
        problems.append(("custom", args.custom, None))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm, adapter = load_vllm(args.model, seed=0, lora=args.lora)
    greedy = SamplingParams(temperature=0.0, max_tokens=512, seed=0)

    print("The default GSM8K examples were selected to show cases where LoRA helped.")
    for example_id, question, gold in problems:
        print(f"\n{example_id}\n{question}")
        prompt = tokenizer.apply_chat_template(
            build_messages("zs_cot", question),
            tokenize=False,
            add_generation_prompt=True,
        )
        for label, request in (("Base model", None), ("With LoRA", adapter)):
            result = llm.generate([prompt], greedy, lora_request=request, use_tqdm=False)
            solution = result[0].outputs[0].text.strip()
            answer = extract_answer(solution)
            print(f"\n{label}\n{solution}\nExtracted answer: {answer}")
            if gold is not None:
                verdict = "correct" if is_correct(answer, gold) else "incorrect"
                print(f"Gold answer: {gold:g} ({verdict})")


if __name__ == "__main__":
    main()
