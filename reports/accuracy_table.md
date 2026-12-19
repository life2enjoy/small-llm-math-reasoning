# Full benchmark results

Numeric answer accuracy on the test splits. Self-consistency uses five samples per problem. A dash indicates an unevaluated setting. The [metrics CSV](all_metrics.csv) contains counts and inference times for all 36 runs.

## GSM8K (1,319 problems)

| Model | Direct | Zero-shot CoT | 8-shot CoT | 8-shot CoT + self-consistency |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 11.5% | 69.3% | 69.7% | 74.2% |
| Qwen2.5-3B-Instruct | 15.8% | 85.7% | 85.5% | 88.2% |
| Llama-3.2-1B-Instruct | 5.9% | 39.4% | 38.1% | 41.8% |
| Llama-3.2-3B-Instruct | 9.9% | 73.2% | 70.5% | 76.0% |
| Qwen2.5-1.5B + LoRA (human-written) | — | 61.9% | — | — |
| Qwen2.5-1.5B + LoRA (RFT) | — | 73.8% | — | — |

## SVAMP (300 problems)

| Model | Direct | Zero-shot CoT | 8-shot CoT | 8-shot CoT + self-consistency |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 53.3% | 80.0% | 78.3% | 83.0% |
| Qwen2.5-3B-Instruct | 57.3% | 90.0% | 89.3% | 92.3% |
| Llama-3.2-1B-Instruct | 41.3% | 55.7% | 45.7% | 50.0% |
| Llama-3.2-3B-Instruct | 58.7% | 80.7% | 79.0% | 85.0% |
| Qwen2.5-1.5B + LoRA (human-written) | — | 69.3% | — | — |
| Qwen2.5-1.5B + LoRA (RFT) | — | 81.0% | — | — |
