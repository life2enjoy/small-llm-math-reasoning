# Math Reasoning with Small Language Models

**한국어** · [English](README.md)

프롬프팅과 미세조정으로 10억~30억 개 파라미터 규모의 언어 모델이 푸는 수학 문장제의 정확도를 얼마나 높일 수 있을까? Qwen2.5와 Llama 3.2 계열 모델 4종을 GSM8K와 SVAMP에서 평가하고, RTX 3090 한 장으로 Qwen2.5-1.5B의 두 가지 LoRA 미세조정 방식을 비교했다.

## 주요 결과

**모델이 생성한 풀이 중 최종 답이 일치하는 풀이를 골라 미세조정한 결과, Qwen2.5-1.5B의 정확도가 GSM8K에서 69.3%에서 73.8%로(+4.5%p), SVAMP에서 80.0%에서 81.0%로(+1.0%p) 올랐다.**

| Qwen2.5-1.5B-Instruct · 제로샷 CoT | GSM8K (1,319문제) | SVAMP (300문제) |
| --- | ---: | ---: |
| 미세조정 전 모델 | 69.3% (914/1,319) | 80.0% (240/300) |
| 사람이 작성한 풀이로 학습한 LoRA | 61.9% (817/1,319) | 69.3% (208/300) |
| 최종 답을 확인한 모델 생성 풀이로 학습한 LoRA | **73.8% (974/1,319)** | **81.0% (243/300)** |

![GSM8K와 SVAMP에서 미세조정 전 모델과 두 LoRA 어댑터의 정확도를 비교한 막대그래프](reports/fig_lora.png)

프롬프팅 실험에서는 8개 예시를 제시하는 CoT에 자기 일관성 투표를 적용한 Qwen2.5-3B-Instruct가 두 벤치마크에서 가장 높은 정확도를 기록했다. **GSM8K 88.2%, SVAMP 92.3%**였다.

[36개 실험 결과표](reports/accuracy_table.md) · [지표 CSV](reports/all_metrics.csv) · [프롬프팅 비교 그래프](reports/fig_prompting.png) · [학습 손실 그래프](reports/fig_loss.png)

## 실험 설계

- **프롬프팅.** Qwen2.5 1.5B·3B와 Llama 3.2 1B·3B의 지시형 모델을 대상으로 직접 답변, 제로샷 단계별 추론(Chain-of-Thought, CoT), 8샷 CoT, 8샷 CoT와 자기 일관성(self-consistency)을 비교했다. 자기 일관성 조건에서는 문제마다 답변 5개를 샘플링하고, 추출한 숫자 답에 다수결을 적용했다.
- **미세조정.** 두 어댑터 모두 동일한 Qwen2.5-1.5B-Instruct 체크포인트에서 시작해 LoRA 랭크 16으로 1에포크 학습했다. 학습 대상 파라미터는 약 1,850만 개로 전체의 1.18%다. 사람이 작성한 풀이를 사용한 실험은 GSM8K 학습 풀이 7,473개를 사용했다. 기각 샘플링 기반 미세조정(Rejection Sampling Fine-Tuning, RFT) 실험은 모델이 학습 문제마다 풀이 4개를 생성한 뒤, 최종 답이 정답과 일치하는 서로 다른 풀이를 문제당 최대 2개까지 남겼다. 이렇게 6,799개 문제에서 풀이 12,542개를 선별했다.
- **평가.** 모델 응답에서 추출한 숫자가 정답과 일치하면 정답으로 처리했다. 프롬프트 예시와 미세조정 데이터는 GSM8K 학습 세트에서 가져왔다. 평가는 GSM8K 테스트 세트와 ChilleD가 제공하는 SVAMP 테스트 세트로 진행했다.

두 LoRA 실험은 학습에 사용한 문제와 풀이 수가 달랐다. RFT 풀이 선별과 테스트 채점은 최종 숫자 답의 일치 여부를 기준으로 했다.

## 실험 재현

실험 환경은 Linux, Python 3.10, NVIDIA RTX 3090(24GB), vLLM 0.6.3.post1이다. 저장소 루트에서 다음 명령을 실행하면 GSM8K 문제 5개로 추론을 확인할 수 있다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m mathllm.infer --model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset gsm8k --method zs_cot --limit 5 --out smoke_results
```

<details>
<summary>전체 프롬프팅 벤치마크 실행</summary>

Llama 3.2 모델을 실행하려면 Hugging Face에서 두 모델의 접근 권한을 받은 뒤 `hf auth login`으로 인증한다.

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
<summary>LoRA 어댑터 학습 및 평가</summary>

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

평가를 실행하면 문제별 예측과 지표 JSON이 `results/<tag>/<dataset>/`에 저장된다. 전체 실험을 마친 뒤 `python -m mathllm.report --out reproduced_reports`를 실행하면 표와 그래프를 다시 만들 수 있다. 학습 손실 그래프에는 두 미세조정 실행에서 저장한 학습 기록이 사용된다.

`pandas`와 `matplotlib`이 설치된 환경에서 `python -m mathllm.report --metrics-csv reports/all_metrics.csv --out reproduced_reports`를 실행하면 공개 CSV로 정확도 표와 그래프를 다시 만들 수 있다.

## 데모

터미널 데모에서는 미세조정 전 모델이 틀리고 RFT 어댑터가 맞힌 GSM8K 문제 3개와 데모용으로 작성한 문제 1개를 비교한다.

<details>
<summary>터미널 데모 보기</summary>

![미세조정 전 모델과 RFT LoRA 어댑터의 풀이를 비교한 터미널 미리보기](demo/preview.gif)

GSM8K 문제는 OpenAI의 [MIT 라이선스](demo/GSM8K-LICENSE)를 따른다.

</details>

RFT 어댑터 학습을 마친 뒤 아래 명령으로 데모를 실행할 수 있다.

```bash
python -m mathllm.demo --lora checkpoints/qwen2.5-1.5b-gsm8k-rft-lora/adapter \
  --custom 'A bakery sells muffins at 3 for $4. Lena buys 18 muffins and pays with a $50 bill. How much change does she get?'
```

## 코드와 데이터

| 파일 | 역할 |
| --- | --- |
| [`infer.py`](mathllm/infer.py), [`prompts.py`](mathllm/prompts.py), [`evaluate.py`](mathllm/evaluate.py) | vLLM 배치 추론, 프롬프트 구성, 숫자 답안 채점 및 자기 일관성 투표 |
| [`train_lora.py`](mathllm/train_lora.py), [`self_distill.py`](mathllm/self_distill.py) | 풀이 토큰에만 손실을 적용하는 PEFT 학습 및 기각 샘플링을 통한 학습 데이터 생성 |
| [`data.py`](mathllm/data.py), [`report.py`](mathllm/report.py), [`demo.py`](mathllm/demo.py) | 데이터셋 로딩, 실험 결과 집계 및 모델 비교 데모 |

원본 데이터셋과 모델은 Hugging Face에서 확인할 수 있다. [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP) · [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25) · [Llama 3.2](https://huggingface.co/collections/meta-llama/llama-32)

*심층신경망 기말 프로젝트 · 2026년 12월*
