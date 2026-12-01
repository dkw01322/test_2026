# 백본을 제공받았을 때: 연결부 학습 규약

`src/provided_backbones.py`는 비전 인코더와 **텍스트 causal LM**을 제공받았을 때 쓰는 어댑터다. `transformers` 설치나 가중치 다운로드 없이 사용할 수 있으며, 제공 모델의 호출 규약이 맞는지 먼저 확인한다. 실제 대형 Qwen/InternVL 체크포인트로 실행한 결과는 아니다. 작은 동일 인터페이스 모델로 패킹·경사·생성을 검증했다.

## 제공 모델을 연결하는 최소 코드

```python
from torch import nn
import torch
from src.provided_backbones import ProvidedBackboneVLM, train_connector_step

# vision_encoder와 language_model은 문제에서 제공된 객체라고 가정한다.
# Dv는 비전 특징 차원, Dlm은 언어모델 임베딩 차원이다.
Dv = 768
Dlm = language_model.get_input_embeddings().weight.shape[1]
projector = nn.Sequential(nn.Linear(Dv, Dlm), nn.GELU(), nn.Linear(Dlm, Dlm))
model = ProvidedBackboneVLM(vision_encoder, language_model, projector)
optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad), lr=1e-3
)

# image_inputs: Tensor 또는 {'pixel_values': Tensor, ...}.
# text_ids: prompt + answer + EOS. prompt와 padding의 labels는 -100.
batch = dict(vision_inputs=image_inputs, text_ids=text_ids,
             text_valid=text_attention_mask.bool(), labels=answer_labels)
loss = train_connector_step(model, optimizer, batch)

# 추론에는 prompt만 전달한다. 정답 문장을 넘기면 평가 누수다.
predicted_ids = model.generate(image_inputs, prompt_ids, prompt_mask.bool(),
                              eos_id=tokenizer.eos_token_id, max_new_tokens=16)
```

위 코드는 **제공 객체를 끼워 넣는 사용법**이다. 별도 객체 없이 실행되는 전체 학습 예제는 `python -m src.vlm_bridge`다. 실제 제공 모델에 맞게 `Dv`, processor, 출력 필드를 수정한다.

## 먼저 확인할 인터페이스

| 확인 위치 | 필요한 규약 | 변경하는 곳 |
|---|---|---|
| 이미지 전처리 | RGB, 크기, 정규화, dtype, device | 제공 processor를 유지 |
| 비전 출력 | `[N,V,Dv]` | `feature_extractor` 함수 |
| CNN 출력 | `[N,C,H,W]`이면 `flatten(2).transpose(1,2)` | 자동 추측하지 않음 |
| CLS 포함 | CLS를 유지할지 제거할지 명시 | `feature_extractor` |
| 가변 길이 이미지 | `[N,V]`에서 True가 유효 토큰 | `visual_valid` |
| 연결부 출력 | `[N,V,Dlm]` | `projector` |
| 언어모델 | `get_input_embeddings()` 및 `inputs_embeds` 지원 | LM 어댑터 |
| 정답 위치 | 이미지·질문·패딩=-100, 답·EOS=정답 ID | `labels` 생성 |
| 출력 | `.loss`, `.logits` | 제공 반환 객체 확인 |

토큰 개수를 줄이는 resampler를 쓰면 그 **출력 토큰**에 맞는 valid mask가 필요하다. 원래 이미지의 mask를 그대로 전달하지 않는다.

## 두 어댑터 중 하나만 선택

| 경로 | 손실과 causal shift의 주체 |
|---|---|
| `ProvidedBackboneVLM` | HF 스타일 LM에 `labels`를 전달. LM 내부가 shift·CE 수행 |
| `vlm_bridge.HFDecoderAdapter` + `VLMBridge` | LM의 logits만 사용. 바깥 학습 코드가 shift·CE 수행 |

두 방식을 섞어 정답을 두 번 이동하지 않는다. 입력 t 위치의 출력으로 t+1 토큰을 예측한다는 원칙은 같다.

## 파라미터 동결은 경사 통과와 다르다

1. `requires_grad_(False)`는 해당 **가중치**의 경사를 막는다.
2. 연결부 출력은 동결 LM을 통과해 loss에 영향을 준다. 따라서 LM 연산의 입력 미분은 필요하다.
3. LM 전체를 `torch.no_grad()`로 감싸면 연결부까지 경사가 끊긴다.
4. 동결 비전 인코더 앞에 학습할 요소가 없다면 그 부분은 `no_grad()`로 계산해도 된다.
5. 동결 백본의 Dropout/BatchNorm이 움직이지 않도록 `eval()`도 유지한다. 연결부는 `train()`이다.

## 원래 VLM 모델을 그대로 미세조정하는 경우

완성된 Qwen2.5-VL/InternVL을 제공받으면 해당 모델의 processor와 forward 규약을 먼저 따른다. 전용 image placeholder, 이미지별 token 개수, 위치 ID, 이미지·비디오 grid 정보가 있을 수 있다. 기존 모델 안에 연결부가 이미 있는데 바깥에 visual prefix를 또 붙이면 중복 삽입이다. 이 문서의 일반 prefix 어댑터를 무조건 덧씌우지 않는다.

QLoRA, 분산 학습, 원 모델의 전체 MRoPE·비디오 처리, KV-cache 최적화는 이 예제의 검증 범위 밖이다. 선형 LoRA의 학습 원리는 `vlm_bridge.LoRALinear`에서 다룬다.

## 저장할 내용

최소한 모델 `state_dict`, 연결부 종류와 차원, tokenizer 어휘/특수 토큰, 전처리 설정, 클래스·답변 정의, 학습 epoch를 함께 저장한다. 백본을 별도로 제공받는 경우에는 그 백본의 이름과 revision도 기록해야 같은 가중치에 연결부를 복원할 수 있다.

참고: [PyTorch autograd](https://docs.pytorch.org/docs/stable/notes/autograd.html), [Qwen2.5-VL](https://arxiv.org/abs/2502.13923), [InternVL3.5](https://arxiv.org/abs/2508.18265).
