# VLM 연결부: 입력을 맞추고 정답 토큰으로 학습시키기

이 파일의 대응 코드는 [`src/vlm_bridge.py`](../src/vlm_bridge.py)이다. 제공된 비전 백본과 언어모델 사이의 연결부를 학습하는 시험을 목표로 한다. **동작하는 작은 VLM 전체**가 포함되어 있지만 Qwen2.5-VL의 전체 모델·가중치·성능 재현 코드는 아니다.

## 1. 먼저 읽을 코드와 실행

```bash
python -m src.vlm_bridge
python -m src.vlm_bridge --connector merge --steps 100
python -m src.vlm_bridge --connector query --steps 100
python -m src.vlm_bridge --mode lora --steps 100
python -m src.vlm_bridge --mode full --steps 100
python -m unittest discover -s tests -p test_vlm_bridge.py -v
```

CPU 기본 실행은 외부 다운로드 없이 다음을 수행한다.

1. 작은 causal LM에 색상 단어가 있는 문맥과 정답 문장을 학습시킨다.
2. 사전학습된 LM과 비전 백본을 동결한다. 이 단계의 비전 백본은 랜덤 초기화된 작은 patch encoder로, 데모 색상 구분에는 충분한 신호를 보존한다.
3. RGB 이미지의 patch feature를 LM 입력 공간으로 옮기는 연결부를 학습한다.
4. 별도 난수 seed의 검증 이미지에서 색상 단어를 생성하고 EOS에서 종료한다.
5. 검증 손실 최선 가중치를 저장·복원하고 출력이 일치하는지 확인한다.

시험에서 LM이 이미 주어진다면 **1번 toy 사전학습은 생략**한다. 데모의 결과는 학습 경로가 연결되었다는 증거이며 자연영상 이해나 원 논문 성능을 입증하지 않는다.

## 2. 전체 흐름과 텐서 규약

```mermaid
flowchart TD
    A["이미지 → 비전 백본"] --> B["visual tokens · 유효 mask"]
    B --> C["연결부: Linear / MLP / query / 2×2 병합"]
    C --> D["visual + prompt + answer embeddings"]
    E["텍스트 토큰화"] --> D
    D --> F["causal LM"]
    F --> G["정답 토큰만 next-token CE"]
```

| 데이터 | 형태 | 의미 |
|---|---|---|
| 이미지 | `[B,3,H,W]` 또는 `list[3,H_i,W_i]` | float, 데모는 `[0,1]` |
| 비전 특징 | `[B,P_max,D_v]` | 각 이미지의 patch feature, 나머지는 padding |
| 비전 유효 mask | `[B,P_max]`, bool | `True`가 실제 patch |
| 연결부 출력 | `[B,K_max,D_text]` | LM token embedding과 마지막 차원 동일 |
| 프롬프트/정답 IDs | `[B,L]`, long | `0=PAD`, 정답에는 EOS 포함 |
| LM 입력 | `[B,T,D_text]` | 샘플별 실제 토큰을 붙인 후 우측 padding |
| attention mask | `[B,T]`, bool | padding만 제외; causal 규칙은 attention 내부에서 추가 |
| labels | `[B,T]`, long | visual·prompt·padding은 `-100`, answer만 원래 token ID |
| logits | `[B,T,Vocab]` | softmax 전 점수 |

단순한 `[B,K,D_text]` 변환만으로 의미 정렬이 완료되는 것은 아니다. 정답을 예측하는 손실이 연결부에 전달되어야 이미지 특징을 언어모델이 사용할 수 있는 표현으로 바꾼다.

## 3. 시험에서 가장 중요한 세 가지 구분

### 동결과 `no_grad`는 다르다

```python
for parameter in lm.parameters():
    parameter.requires_grad_(False)

visual = connector(vision_features)
logits = lm(inputs_embeds=visual_and_text, attention_mask=mask)
loss.backward()  # LM 가중치는 안 바뀌어도 connector까지 gradient가 도달해야 한다.
```

**LM 전체 forward를 `torch.no_grad()`로 감싸면 안 된다.** 연결부가 만든 입력 embedding의 gradient까지 끊기기 때문이다. 비전 백본도 동결하고 그 앞에 학습 모듈이 없다면 비전 특징 추출은 `no_grad`로 수행해도 된다. 또한 동결된 백본의 Dropout/BatchNorm 동작을 멈추려면 `eval()`이 필요하다. 코드의 `VLMBridge.train()`이 이를 보존한다.

### attention mask와 loss mask는 다르다

- attention mask: 어떤 토큰의 **정보를 읽을 수 있는지** 정한다. visual과 prompt는 읽어야 한다.
- label `-100`: 어떤 토큰을 **직접 정답으로 맞혀야 하는지** 정한다. visual과 prompt 자체는 보통 정답 생성 손실에 넣지 않는다.
- causal mask: 미래 answer token을 현재 위치에서 미리 읽지 못하게 한다.

visual/prompt의 label을 `-100`으로 만들었다고 attention mask까지 0으로 바꾸면 이미지·질문이 언어모델에서 가려진다.

### shift는 딱 한 번

입력에 `[... 질문, red, EOS]`가 들어가면 질문 마지막 위치의 logit이 `red`를 예측해야 한다.

```python
loss = cross_entropy(
    logits[:, :-1].reshape(-1, vocab_size),
    labels[:, 1:].reshape(-1),
    ignore_index=-100,
)
```

이 파일의 `TinyCausalLM`과 `HFDecoderAdapter`는 **logits만 반환하고 위 loss가 shift**한다. 반대로 HF 모델에 `labels=`를 전달하여 모델의 `outputs.loss`를 사용한다면 많은 causal LM이 내부에서 shift하므로 외부에서 또 shift하지 않는다. 반드시 제공 모델의 계약을 확인한다.

## 4. 연결부 네 가지와 선택 기준

| 연결부 | token 수 | 필요한 상황 | 남는 한계 |
|---|---|---|---|
| `TokenProjector(..., kind="linear")` | 유지 | 차원 변환을 간결히 구현 | 비선형 변환 능력 제한 |
| `TokenProjector(..., kind="mlp")` | 유지 | 일반적인 이미지→언어 특징 정렬 | 고해상도이면 LM 문맥 비용 증가 |
| `QueryResampler` | 학습 query 수로 고정 | 가변 patch 수를 일정한 개수로 요약 | 작은 query 수가 세부 정보를 잃을 수 있음 |
| `SpatialMergeProjector` | 대략 1/4 | 인접한 2×2 patch를 묶어 압축 | 공간 grid와 patch 순서가 필요 |

`QueryResampler`의 `nn.MultiheadAttention`은 `key_padding_mask=True`가 **차단**이다. 이 파일의 자체 causal attention의 `allowed=True`는 **허용**이다. 다른 API의 bool mask를 그대로 재사용하지 않는다.

### Qwen2.5-VL과의 연결

원 논문의 비전-언어 merger는 인접한 네 patch feature를 묶고 MLP로 언어 임베딩 차원에 맞춘다. 고해상도 입력에서 token 수를 줄이는 목적이다. 본 코드의 `SpatialMergeProjector`는 이 연산을 읽고 수정할 수 있게 구현했다.

| 항목 | 이 코드의 범위 |
|---|---|
| 인접 2×2 feature 병합 + MLP | 구현, TL/TR/BL/BR 순서를 명시적으로 검사 |
| 가변 이미지 해상도와 token mask | 구현, 서로 다른 크기의 이미지를 list로 처리 |
| 이미지-텍스트 next-token 학습 | 구현 |
| Qwen 원본 vision transformer, window attention, 2D RoPE | 이 모듈에는 없음 |
| 시간·높이·너비를 다루는 MRoPE, 비디오 temporal patchification | 없음 |
| 공식 processor의 resize/flatten 순서와 checkpoint 호환 | 보장하지 않음 |
| 원본 학습 데이터 규모·학습 recipe·평가 재현 | 수행하지 않음 |

실제 원본 Qwen2.5-VL에 임의로 이 merger를 끼워 넣을 수 있다는 의미가 아니다. 원본 `grid_thw`, token 정렬, 위치 ID와 processor 계약을 함께 맞춰야 한다. 작은 패치가 무엇을 의미하는지, 순서가 맞는지, 언어모델 차원으로 언제 변하는지를 구현할 수 있는 것이 시험 준비의 목표다.

## 5. 제공 백본에 연결하는 계약

`VLMBridge(vision, connector, lm)`의 각 객체는 다음 인터페이스를 만족하면 교체할 수 있다.

```python
features, valid, grids = vision(images)
# features [B,P,Dv], valid [B,P], grids=[(H_p,W_p), ...]
visual, visual_valid = connector(features, valid, grids)
# visual [B,K,Dt], visual_valid [B,K]
embedding = lm.get_input_embeddings()
logits = lm(inputs_embeds=packed_embeddings, attention_mask=packed_valid)
```

제공된 vision encoder가 `BaseModelOutput`을 반환하면 `outputs.last_hidden_state`를 사용한다. CLS가 포함되어 있으면 제거 여부를 문제의 계약에 맞춘다. CNN feature map `[B,C,H,W]`이면 `flatten(2).transpose(1,2)`로 patch sequence를 만든다. 공간 병합을 할 경우 반드시 `(H,W)`도 보존한다.

제공된 HF **텍스트 causal LM**을 `HFDecoderAdapter(given_lm)`로 감싸면 logits 반환 계약에 맞출 수 있다. 이 어댑터는 `transformers`를 import하거나 모델을 다운로드하지 않는다. 실제 HF 모델은 이 실행 환경에서 별도 검증하지 않았다. 큰 모델의 경우 dtype/device도 맞춰야 한다.

```python
# 이미 주어진 백본이 있다고 가정하는 연결 예시. 추가 다운로드 코드는 없음.
lm = HFDecoderAdapter(given_causal_lm)
text_weight = lm.get_input_embeddings().weight
connector = TokenProjector(vision_dim, lm.dim).to(
    device=text_weight.device, dtype=text_weight.dtype
)
model = VLMBridge(given_vision_adapter, connector, lm, mode="bridge")
```

여러 장의 이미지를 한 질문에 넣는 경우 각 이미지의 token을 정해진 순서로 연결하고, 이미지 경계 special token 또는 위치 정보를 문제 계약대로 추가한다. 비디오에서는 frame 순서와 시간 정보가 필요하다. 단순히 모든 프레임의 patch를 평탄화하는 것만으로 시간 위치 표현이 구현된 것은 아니다.

## 6. 학습 범위 변경

| 모드 | 비전 백본 | 연결부 | LM |
|---|---|---|---|
| `bridge` | 동결 | 학습 | 동결, 입력에 대한 미분은 유지 |
| `full` | 학습 | 학습 | 학습 |
| `lora` | 동결 | 학습 | 원 가중치 동결 + Linear의 저랭크 A/B만 학습 |

LoRA는 `W x + (alpha/r) B A x`로 구현했다. B를 0으로 초기화하므로 처음에는 기존 Linear와 출력이 같다. 첫 backward에서 A의 gradient가 0인 것은 B=0의 결과이며 오류가 아니다. tiny LM의 명시적 Linear 구조에서 검증했다. 다른 라이브러리의 attention 내부가 `.weight`를 직접 읽으면 단순 모듈 교체가 작동하지 않을 수 있으므로 제공 모델의 LoRA 적용 지점을 확인한다.

## 7. 실제 파일과 checkpoint

다음 JSON을 만들면 `load_image_text_json`이 상대 경로 이미지와 텍스트를 읽는다.

```json
[
  {"image": "images/red_01.png", "prompt": "what color ?", "answer": "red"},
  {"image": "images/blue_01.png", "prompt": "what color ?", "answer": "blue"}
]
```

```python
from src.vlm_bridge import *

# 시험 데이터에 필요한 어휘로 토크나이저를 구성한다. 실제 제공 tokenizer가 있다면 사용한다.
tokenizer = SimpleTokenizer()
images, prompts, answers = load_image_text_json("train.json", tokenizer)
val_images, val_prompts, val_answers = load_image_text_json("val.json", tokenizer)
# model은 제공된 백본 또는 make_demo_model()로 만든 학습 가능한 VLMBridge이다.
model, history = train_bridge(
    model, images, prompts, answers, steps=200, batch_size=8,
    validation=(val_images, val_prompts, val_answers),
    checkpoint="outputs/bridge.pt",
)
predictions = model.generate(val_images, val_prompts)
texts = [tokenizer.decode(ids) for ids in predictions]
```

기본 단어 목록에 없는 단어는 UNK가 된다. 과제 어휘로 `SimpleTokenizer(words=...)`를 구성하거나 제공된 tokenizer를 연결한다. 학습·검증은 이미지 단위 또는 동일 원본/장면 단위로 분리한다. 같은 이미지의 변형을 서로 다른 split에 넣으면 성능 추정이 부풀 수 있다.

`train_bridge`는 검증 손실 최선 가중치를 복원하고 `eval()` 모델을 반환한다. `batch_size=None`은 전체 train batch, 숫자를 주면 무작위 mini-batch 학습이다. validation은 전체를 한 번에 평가하므로 큰 데이터에는 DataLoader 기반 배치 평가가 필요하다. checkpoint는 모델 가중치·검증 손실·학습 기록·선택적 metadata를 저장하며 optimizer 상태를 이용한 중단 지점 재개 기능은 제공하지 않는다. **CLI 데모는 구조·연결부·학습 모드·어휘 순서를 metadata에 저장**하므로 다음과 같이 자동 복원한다.

```python
model, tokenizer, state = load_demo_checkpoint("outputs/bridge.pt")
```

사용자 백본을 전달하는 일반 `train_bridge`에서는 `metadata={...}`로 필요한 구성을 함께 저장할 수 있다. 그 경우 `load_bridge_checkpoint(model, path)`에 **동일한 구조·연결부·학습 모드·토크나이저 어휘 순서**로 만든 모델을 전달한다. 임의의 외부 Python 클래스 자체를 직렬화하지 않는다.

## 8. 시험장에서 확인할 항목

1. image float/CHW, token ID long, 같은 device인가?
2. vision output에 CLS·padding·다중 이미지 구간이 섞여 있는가?
3. connector 마지막 차원과 LM input embedding 차원이 같은가?
4. visual과 prompt를 attention에서 볼 수 있는가?
5. labels는 visual/prompt/pad가 -100이고 answer/EOS만 남았는가?
6. causal shift가 한 번만 수행되는가?
7. LM이 동결되어도 connector의 gradient는 0이 아닌가?
8. optimizer에 학습할 파라미터가 실제로 포함되어 있는가?
9. 생성은 정답 문장을 입력하지 않고 prompt부터 시작하는가?
10. checkpoint를 새 객체에 불러도 출력이 동일한가?

## 참고 원문

- [Qwen2.5-VL Technical Report, §2.1](https://arxiv.org/html/2502.13923v1)
- [Transformers v4.51.3 Qwen2.5-VL 구현](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
- [LoRA 원 논문](https://arxiv.org/abs/2106.09685)

기존 `QwenLM/Qwen2.5-VL` 저장소 URL은 현재 Qwen3-VL로 이동하므로 버전이 명확한 Qwen2.5 논문과 구현 파일을 참고한다.
