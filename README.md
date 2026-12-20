# Math Reasoning with Small Language Models

[한국어](README.ko.md)

A benchmark of how prompting and parameter-efficient fine-tuning affect numeric answer accuracy on grade-school math word problems. It compares four 1B–3B instruction-tuned Qwen2.5 and Llama 3.2 models on GSM8K and SVAMP, then tests two LoRA training sets for Qwen2.5-1.5B-Instruct on a single RTX 3090.

## Results

**LoRA trained on answer-filtered model outputs improved Qwen2.5-1.5B-Instruct by 4.5 percentage points on GSM8K and 1.0 point on SVAMP.** Both adapters and the original model were evaluated with the same zero-shot chain-of-thought prompt.

| Qwen2.5-1.5B-Instruct | GSM8K test (1,319) | SVAMP test (300) |
| --- | ---: | ---: |
| Original instruct model | 69.3% (914/1,319) | 80.0% (240/300) |
| LoRA on human-written solutions | 61.9% (817/1,319) | 69.3% (208/300) |
| LoRA on answer-filtered model solutions | **73.8% (974/1,319)** | **81.0% (243/300)** |

![Accuracy of the original Qwen2.5-1.5B-Instruct model and both LoRA adapters on GSM8K and SVAMP](reports/fig_lora.png)

The strongest prompting configuration was Qwen2.5-3B-Instruct with 8-shot CoT and self-consistency, at **88.2% on GSM8K** and **92.3% on SVAMP**.

[All 36 evaluations](reports/accuracy_table.md) · [Metrics CSV](reports/all_metrics.csv) · [Prompting comparison](reports/fig_prompting.png) · [Training loss](reports/fig_loss.png)

## Methods

- **Prompting.** Compared direct answers, zero-shot chain-of-thought (CoT), 8-shot CoT, and 8-shot CoT with self-consistency across four models and two test splits (32 evaluations). Self-consistency uses majority voting over numeric answers extracted from five sampled responses. Few-shot examples come from GSM8K train.
- **Fine-tuning.** Both LoRA runs start from the same instruct checkpoint, train for one epoch at rank 16, and update 18.5M parameters (1.18%). One run uses 7,473 human-written solutions. For rejection-sampling fine-tuning (RFT), the model generates four responses per training problem and retains up to two distinct responses with the correct final answer. This yields 12,542 solutions from 6,799 GSM8K training problems.
- **Evaluation.** Accuracy is based on the extracted final number on GSM8K test and the ChilleD SVAMP test split. The two LoRA runs used different training-set sizes. Answer filtering checks the final number, leaving the validity of intermediate reasoning unmeasured.

## Run

The original model runs used Linux, Python 3.10, an RTX 3090 (24 GB), and vLLM 0.6.3.post1.

```bash
git clone https://github.com/life2enjoy/small-llm-math-reasoning.git
cd small-llm-math-reasoning
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m mathllm.infer --model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset gsm8k --method zs_cot --limit 5 --out smoke_results
```

<details>
<summary>Run all prompting configurations</summary>

Request access to both Llama 3.2 models on Hugging Face and authenticate with `hf auth login` before running the Llama commands.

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
<summary>Train and evaluate both LoRA adapters</summary>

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

python -m mathllm.report --results results --out reproduced_reports
python -m mathllm.demo --lora "$rft/adapter"
```

Each run writes per-problem predictions and metrics under `results/<tag>/<dataset>/`. The report command defaults to `reproduced_reports/` and reads training histories under `checkpoints/` for the loss chart.

</details>

### Regenerate reports on CPU

From the repository root, install `pandas` and `matplotlib` in a Python environment. The published CSV is enough to regenerate the accuracy table and both benchmark charts.

```bash
python -m pip install pandas matplotlib
python -m mathllm.report --metrics-csv reports/all_metrics.csv --out reproduced_reports
```

## Data and demo

The run commands download data from [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP). See the model cards for weights and terms. [Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Qwen2.5 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) · [Llama 3.2](https://huggingface.co/collections/meta-llama/llama-32)

The [terminal demo](demo/preview.gif) illustrates three GSM8K cases where the RFT adapter corrected an error and one custom problem. The GSM8K excerpts are from OpenAI under the [MIT license](demo/GSM8K-LICENSE).

*Originally developed for a university Deep Neural Networks course in December 2026.*
