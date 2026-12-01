# CLIP: 시험 입력 규약부터 학습·분류·복원까지

이 구현의 목표는 **이미지와 문장을 각각 인코딩하고, 같은 의미의 두 벡터를 가까이 학습한 뒤 텍스트로 분류기를 만드는 전체 과정**을 직접 완성하는 것이다. 실행 파일은 [`src/clip_scratch.py`](../src/clip_scratch.py)이다. 원 CLIP의 사전학습 가중치를 사용하는 코드가 아니며, 대규모 CLIP 성능을 재현하는 코드도 아니다.

## 1. 바로 실행

저장소 루트에서 실행한다. `torch`, `numpy`, `Pillow`가 설치되어 있으면 외부 다운로드가 필요 없다.

```bash
python -m src.clip_scratch --epochs 30
python -m src.clip_scratch --epochs 30 --loss-mode diagonal
python -m src.clip_scratch --epochs 30 --holdout-compositions
python -m unittest discover -s tests -p test_clip.py -v
```

기본 예제는 4색(red, green, blue, yellow) × 4형태(circle, square, triangle, diamond)의 16개 조합이다. 학습 256장, 검증 64장, 테스트 128장을 서로 다른 난수 seed로 생성한다. 각 이미지의 위치·크기·색 밝기·배경 잡음이 달라진다. CPU 1스레드를 기본으로 사용한다.

## 2. 시험에서 먼저 적을 입력·출력 계약

| 지점 | 형태/자료형 | 의미 |
|---|---|---|
| `train_x` | `uint8 [N,H,W,3]` 또는 `float [N,3,H,W]` | 원본 RGB 또는 [0,1]로 정규화한 RGB |
| `train_captions` | 길이 N의 `list[str]` | 이미지 순서와 같은 문장 순서 |
| `tokenizer(captions)` | `long [N,L]` | PAD/UNK/BOS/EOS를 포함한 토큰 ID |
| `encode_image(images)` | `float [N,d]` | 정규화된 이미지 특징 |
| `encode_text(ids)` | `float [N,d]` | 정규화된 텍스트 특징 |
| `forward(images,ids)` | `float [N,M]` | 이미지 N개와 텍스트 M개 사이 유사도 |
| 학습 `logits` | `[N,N]` | 배치 안 모든 이미지–문장 조합 |
| `build_classifier(...)` | `[d,K]` | K개 클래스의 정규화된 텍스트 벡터 |
| 분류 `image_features @ classifier` | `[N,K]` | 이미지별 클래스 점수 |

**N은 배치 크기, L은 문장 길이, d는 공동 임베딩 차원, K는 분류할 클래스 수**이다. 배치 N과 클래스 수 K를 혼동하면 학습은 실행되어도 다른 목적함수가 된다.

## 3. 요구된 함수 그대로 호출하기

```python
from src.clip_scratch import (
    Tokenizer, train_model, build_classifier, predict, load_checkpoint,
    make_shape_data, CATEGORIES,
)

train_x, train_captions, _ = make_shape_data(16, seed=100)
val_x, val_captions, _ = make_shape_data(4, seed=200)
test_x, _, test_labels = make_shape_data(8, seed=300)

tokenizer = Tokenizer(train_captions, max_length=8)
model = train_model(
    train_x, train_captions, tokenizer,
    validation_data=(val_x, val_captions),
    checkpoint="outputs/clip_best.pt",
)
assert model.training is False
classifier = build_classifier(model, tokenizer, CATEGORIES)
predicted, logits = predict(model, test_x, classifier)

restored_model, restored_tokenizer = load_checkpoint("outputs/clip_best.pt")
restored_classifier = build_classifier(restored_model, restored_tokenizer, CATEGORIES)
```

필수 인자 세 개만 전달해도 학습한다. 검증 데이터가 없으면 각 캡션에 해당하는 표본 중 약 20%를 내부 분리한다. 실제 촬영 데이터에서 같은 영상의 연속 프레임이 양쪽에 섞이지 않게 하려면 **촬영 세션·물체 단위로 미리 분리한 후** `validation_data`를 명시한다. 토크나이저 어휘는 학습용 캡션에서 만든다.

실제 이미지 파일을 사용할 때는 같은 크기의 RGB 배열로 읽어 `train_x`에 넣는다.

```python
import numpy as np
from PIL import Image

def read_rgb(path, size=32):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize(
            (size, size), resample=Image.Resampling.BILINEAR
        )).copy()

# paths와 captions는 같은 인덱스가 하나의 이미지-문장 쌍이어야 한다.
# train_x = np.stack([read_rgb(path) for path in paths])  # uint8 NHWC
```

수정할 수 있는 입력 형식은 `prepare_images` 한 곳에 모았다. 기본 자동 규칙은 `uint8 → NHWC`, `float → NCHW`이다. float NHWC라면 `prepare_images(x, layout="NHWC")`로 먼저 바꾼 후 학습 함수에 넘긴다. 정규화하지 않은 float 0–255는 오류로 처리한다.

## 4. 네 부분을 연결하는 원리

### 토크나이저

소문자 단어로 나눈 후 어휘 ID로 변환하고, BOS와 EOS를 붙인다. 짧은 문장은 PAD로 채운다. 긴 문장은 본문만 자르고 EOS를 유지한다. 보지 못한 단어는 UNK로 매핑한다.

UNK는 새로운 개념을 이해하는 장치가 아니다. 예를 들어 어휘에 없는 색 이름은 다른 미등록 단어와 같은 ID가 된다. 입력 캡션을 더 길게 바꾸면 `max_length`를 먼저 확인한다. 서로 다른 캡션이 잘려 같은 토큰열이 되면 학습 정보가 소실된다.

### 이미지·텍스트 인코더

이미지는 작은 CNN과 투영층을 통과한다. 텍스트는 학습 가능한 Embedding과 마스크 평균, MLP를 통과한다. 평균에서는 PAD를 합계와 개수 양쪽에서 제외한다. 이 구현의 평균 풀링은 단어 순서를 구별하지 못하므로, 관계·부정·어순이 중요한 문장으로 확장할 때는 Transformer/GRU 등으로 교체한다.

각 특징을 L2 정규화한 후 내적하면 코사인 유사도가 된다. 이미지와 텍스트의 중간 차원은 달라도 되지만, **마지막 공동 임베딩 차원 d는 같아야 한다.**

### 대칭 대조 손실

이미지 특징 `[N,d]`와 텍스트 특징의 전치 `[d,N]`를 곱해 `[N,N]` 점수를 얻는다. 행 방향은 이미지에서 문장 찾기, 열 방향은 문장에서 이미지 찾기다. 원형의 대각선 정답 방식은 다음과 같다.

```python
labels = torch.arange(N, device=logits.device)
loss = (
    cross_entropy(logits, labels)
    + cross_entropy(logits.T, labels)
) / 2
```

CrossEntropyLoss 앞에 softmax를 직접 적용하지 않는다. 함수가 로그 확률 연산을 포함한다. `logit_scale`은 역온도를 로그 형태로 학습하며 과도하게 커지지 않도록 제한한다.

이 시험 데이터에서는 `a red circle` 같은 문장이 배치 안에 여러 번 등장할 수 있다. 대각선만 정답이면 의미가 같은 다른 문장도 오답으로 취급된다. 따라서 기본 `multi_positive`는 같은 토큰열의 문장을 모두 양성으로 처리한다. 이는 이 데이터에 맞춘 확장이며 원 CLIP의 대각선 목적함수와 구별한다. 시험이 대각선 CE를 명시하면 `loss_mode="diagonal"`을 쓴다.

multi-positive는 모든 양성에 균등한 확률을 주므로 양성이 m개라면 이상적 행 손실도 `log(m)`이다. 기본 검증 배치는 클래스당 4개여서 이론적 하한이 약 1.386이다. **이 경우 loss가 0으로 내려가지 않는 것 자체는 버그가 아니다.**

### 텍스트 분류기

클래스 이름을 문장으로 만들고 텍스트 인코더에 넣는다. 예를 들어 `red circle`을 `a red circle`로 바꾸고, 클래스 벡터를 열 방향으로 쌓는다. 이미지와의 유사도가 가장 높은 클래스를 선택한다. 분류 헤드를 별도로 학습할 필요가 없다.

템플릿 여러 개를 사용하면 템플릿별 벡터를 정규화하고 평균한 뒤 다시 정규화한다. 단, 시험용 단어 어휘에는 학습하지 않은 `photo`, `picture` 등이 없을 수 있다. 형식만 그럴듯한 템플릿을 추가해도 새로운 의미가 자동으로 생기지 않는다.

## 5. zero-shot을 정확히 구분하기

- 기본 예제: 학습한 16개 조합의 새 이미지 평가다. 텍스트로 분류기를 만드는 **zero-shot 방식의 추론 절차**는 구현하지만, 새로운 클래스에 대한 zero-shot 성능을 증명하지 않는다.
- `--holdout-compositions`: red circle, green square, blue triangle, yellow diamond를 학습·검증에서 제외한다. 각 색과 형태 자체는 다른 조합에서 관찰한다. 테스트에서는 16개 클래스를 모두 후보로 두고 제외한 4개 조합의 정확도를 따로 출력한다.
- 미학습 조합 일반화와 새로운 단어·현실 사진·새로운 형태의 인식은 다른 문제다. 작은 합성 예제의 수치를 실제 CLIP 성능으로 해석하면 안 된다.

## 6. 학습 완결성 체크

`train_model`은 모델/optimizer 생성, shuffle된 미니배치, gradient 초기화, 순전파, 손실 계산, 역전파, gradient clipping, 파라미터 갱신, `eval()` 검증, best 저장, early stopping, best 가중치 복구를 수행한다. 마지막 반환 모델은 `eval()`이다.

배치 이미지와 토큰은 하나의 TensorDataset에 함께 들어가므로 shuffle해도 쌍이 유지된다. 마지막 배치가 1개가 되는 경우에는 그 배치만 버린다. 배치 1에서는 대조할 다른 쌍이 없어 학습 신호가 사라지기 때문이다.

검증과 `predict`는 예제 규모에 맞춰 전체 입력 배치를 한 번에 처리한다. 특히 검증 대조 logits의 메모리는 N²에 비례한다. 큰 데이터에 적용할 때는 검증 배치 정책을 정하고, 분류 추론은 이미지 배치별로 나누어 실행한다. 검증 배치 구성이 달라지면 대조 손실 값도 달라질 수 있으므로 고정된 정책으로 비교한다.

체크포인트에는 구조 설정, 어휘, 모델 가중치, epoch, 검증 손실, optimizer 상태를 저장한다. `load_checkpoint`는 추론을 위한 복원 함수다. 학습 재개 기능이 필요하면 optimizer 상태와 다음 epoch를 명시적으로 복구하는 별도 루프를 추가한다.

## 7. 원 논문과 이 코드의 경계

| 항목 | 이 코드 |
|---|---|
| 서로 다른 이미지·텍스트 인코더 | 구현 |
| 공동 공간 투영·L2 정규화·온도 | 구현 |
| 대칭 이미지↔텍스트 대조 손실 | 구현 |
| 텍스트 기반 클래스 벡터·프롬프트 평균 | 구현 |
| 원 논문의 ResNet/ViT 이미지 백본 | 작은 CNN으로 대체 |
| 원 논문의 BPE·causal Transformer·EOT 특징 | 단어 어휘·마스크 평균으로 대체 |
| 대규모 사전학습·분산 대조 학습 | 포함하지 않음 |
| 반복 캡션 multi-positive | 합성 시험 데이터용 추가 옵션 |

논문 근거: [CLIP 논문](https://arxiv.org/abs/2103.00020), [원 저자 구현](https://github.com/openai/CLIP/blob/main/clip/model.py). 논문은 이미지-텍스트 쌍을 이용한 대조 학습과 자연어로 만드는 분류기를 제안한다. 이 예제는 그 학습·추론 흐름을 작은 독립 모델로 연습하도록 작성했다.

## 8. 실제 확인한 결과

PyTorch 2.5.1 CPU, seed=7, 기본 합성 데이터에서 30 epoch를 실행했다. 학습 loss는 4.1727 → 1.4795, 검증 loss는 3.8181 → 1.3919였으며, 16개 관찰 조합의 독립 합성 테스트 이미지 정확도는 1.0000이었다. 저장 파일을 다시 읽은 모델의 예측이 동일했다. 이 수치는 예제 연결 상태를 확인하는 결과이며, GPU/실제 촬영 데이터 성능 검증은 아니다.

단위 테스트는 토크나이저의 EOS/UNK/PAD, 이미지 layout과 범위, PAD 추가 불변성, 특징 정규화, 양쪽 인코더 gradient, 대칭 손실과 양성 그룹, 분류기 축, 학습 반환 eval 상태, 자동 분할, 저장·복원 일치를 확인한다.

추가로 `--holdout-compositions --epochs 30`도 실행했다. 이 설정의 전체 16개 후보 테스트 정확도는 0.9609, 학습에서 제외한 4개 조합의 정확도는 0.8438이었다. 별도 체크포인트 재로딩도 일치했다. 한 번의 고정 seed 합성 실험이므로 일반적인 미학습 조합 성능의 통계적 보장은 아니다.
