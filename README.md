# Math Reasoning with Small Language Models

**English** · [한국어](README.ko.md)

Deep neural networks course project · December 2026

How much can prompting and fine-tuning improve grade-school math reasoning in 1B–3B language models? This project benchmarks four Qwen2.5 and Llama 3.2 models on GSM8K and SVAMP, then compares two ways to fine-tune Qwen2.5-1.5B with LoRA on a single RTX 3090.

## Results

**Fine-tuning on answer-verified, self-generated solutions raised Qwen2.5-1.5B from 69.3% to 73.8% on GSM8K (+4.5 percentage points) and from 80.0% to 81.0% on SVAMP (+1.0 point).**

| Qwen2.5-1.5B-Instruct · zero-shot CoT | GSM8K (1,319) | SVAMP (300) |
| --- | ---: | ---: |
| Base instruct model | 69.3% (914/1,319) | 80.0% (240/300) |
| LoRA on human-written solutions | 61.9% (817/1,319) | 69.3% (208/300) |
| LoRA on answer-verified model solutions | **73.8% (974/1,319)** | **81.0% (243/300)** |

![Bar chart comparing the base model and both LoRA variants on GSM8K and SVAMP](reports/fig_lora.png)

Across the prompting runs, Qwen2.5-3B-Instruct with 8-shot chain-of-thought and self-consistency scored highest on both benchmarks, reaching **88.2% on GSM8K** and **92.3% on SVAMP**.

[All 36 experiment results](reports/accuracy_table.md) · [Metrics CSV](reports/all_metrics.csv) · [Prompting chart](reports/fig_prompting.png) · [Training loss](reports/fig_loss.png)

## Experimental setup

- **Prompting.** Four instruct models (Qwen2.5 1.5B and 3B, Llama 3.2 1B and 3B) each ran with direct answers, zero-shot chain-of-thought (CoT), 8-shot CoT, and 8-shot CoT with self-consistency. The self-consistency run sampled five completions and voted over their extracted numeric answers.
- **Fine-tuning.** Both adapters started from the same Qwen2.5-1.5B-Instruct checkpoint and trained for one epoch with LoRA rank 16, updating 18.5M parameters (1.18%). The human-written run used 7,473 GSM8K training solutions. For the rejection-sampling fine-tuning (RFT) run, the base model generated four solutions per training problem. Up to two distinct solutions with a matching final answer were kept, yielding 12,542 solutions across 6,799 problems.
- **Evaluation.** Accuracy measures whether the extracted numeric answer matches the reference. All demonstrations and fine-tuning examples came from GSM8K train. The evaluation used the held-out GSM8K test split and the SVAMP test split provided by ChilleD.

The two LoRA runs used different numbers of problems and training solutions. The RFT filter checked final answers, so the experiment measures answer accuracy and leaves the correctness of intermediate reasoning unverified.

## Reproduce the experiments

The original runs used Linux, Python 3.10, an NVIDIA RTX 3090 (24 GB), and vLLM 0.6.3.post1. Run the commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m mathllm.infer --model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset gsm8k --method zs_cot --limit 5 --out smoke_results
```

<details>
<summary>Run the full prompting benchmark</summary>

Request access to both Llama 3.2 model repositories on Hugging Face and authenticate locally with `huggingface-cli login` before running the Llama models.

```bash
for model in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct \
             meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct; do
  for dataset in gsm8k svamp; do
    for method in direct zs_cot fs_cot fs_cot_sc; do
      python -m mathllm.infer --model "$model" --dataset "$dataset" --method "$method"
    done
  done
done
```

</details>

<details>
<summary>Train the LoRA adapters and evaluate them</summary>

```bash
model=Qwen/Qwen2.5-1.5B-Instruct
human=checkpoints/qwen2.5-1.5b-gsm8k-lora
rft=checkpoints/qwen2.5-1.5b-gsm8k-rft-lora

python -m mathllm.train_lora --model "$model" --output "$human"

python -m mathllm.self_distill --model "$model" --out data/qwen1.5b_rft.jsonl
python -m mathllm.train_lora --model "$model" \
  --data data/qwen1.5b_rft.jsonl --output "$rft"

for dataset in gsm8k svamp; do
  python -m mathllm.infer --model "$model" --dataset "$dataset" --method zs_cot \
    --lora "$human/adapter"
  python -m mathllm.infer --model "$model" --dataset "$dataset" --method zs_cot \
    --lora "$rft/adapter" --tag Qwen2.5-1.5B-Instruct-RFT-LoRA
done
```

</details>

Each evaluation writes per-problem predictions and a metrics JSON file to `results/<tag>/<dataset>/`. After the full runs, generate new tables and charts with `python -m mathllm.report --out reproduced_reports`. The training-loss chart reads the histories written by the two training runs.

## Demo

The terminal preview shows three GSM8K cases selected because the RFT adapter corrected a base-model error, followed by a custom problem.

<details>
<summary>View the terminal demo</summary>

![Terminal preview comparing the base model and the RFT LoRA adapter](demo/preview.gif)

</details>

Run the same comparison after training the RFT adapter:

```bash
python -m mathllm.demo --lora checkpoints/qwen2.5-1.5b-gsm8k-rft-lora/adapter \
  --custom 'A bakery sells muffins at 3 for $4. Lena buys 18 muffins and pays with a $50 bill. How much change does she get?'
```

## Code and data

| Files | Role |
| --- | --- |
| [`infer.py`](mathllm/infer.py), [`prompts.py`](mathllm/prompts.py), [`evaluate.py`](mathllm/evaluate.py) | Batched vLLM inference, prompt templates, numeric scoring, and self-consistency voting |
| [`train_lora.py`](mathllm/train_lora.py), [`self_distill.py`](mathllm/self_distill.py) | PEFT training with solution-only loss and rejection-sampled training data |
| [`data.py`](mathllm/data.py), [`report.py`](mathllm/report.py), [`demo.py`](mathllm/demo.py) | Dataset loading, experiment summaries, and a side-by-side terminal comparison |

Upstream datasets and models are available at [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP), [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25), and [Llama 3.2](https://huggingface.co/collections/meta-llama/llama-32).
