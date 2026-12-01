# YOLO v1: 주어진 학습 코드의 오류를 고치는 순서

파일: `src/yolo_v1.py` / 검증: `tests/test_yolo.py`

이 예제는 **데이터 읽기 → 라벨 인코딩 → 작은 CNN → YOLO v1 손실 → 학습 → 최선 모델 저장·복원 → decoding/NMS → 평가**까지 실행된다. 원 논문의 대형 backbone이나 공개 가중치, Pascal VOC 성능을 재현하는 코드는 아니다. 시험에서 다른 tiny 구조가 주어져도 입출력 계약과 디버깅 순서를 비교할 수 있도록 만든 축소 구현이다.

## 1. 실제 오류를 숫자와 축으로 해석하기

보고한 오류:

```text
boxes = pred[..., : B*5].view(n, S, S, B, 5)
RuntimeError: shape '[64, 4, 4, 2, 5]' is invalid for input of size 13312
```

확정할 수 있는 사실은 두 가지다.

- 요청한 shape의 원소 수는 `64 * 4 * 4 * 2 * 5 = 10240`이다.
- 실제 slice 결과에는 `13312 = 64 * 4 * 4 * 13`개의 원소가 있다.

**특히 유력한 재현 조건은 head가 NCHW를 반환했는데, 손실이 NHWC로 해석한 경우다.** 예를 들어 B=2, C=3이면 출력 채널은 13이다. `pred.shape == (64,13,4,4)`일 때 `pred[..., :10]`은 채널 축을 자르지 않는다. 길이가 4인 마지막 가로 축에서 10개까지 요청하므로 아무것도 줄어들지 않는다.

```python
import torch

pred_nchw = torch.zeros(64, 13, 4, 4)
wrong_slice = pred_nchw[..., :10]
print(wrong_slice.shape, wrong_slice.numel())  # [64,13,4,4], 13312

# 마지막 축을 채널 축으로 옮긴 후, 2개 박스에 해당하는 10개 값만 선택한다.
pred = pred_nchw.permute(0, 2, 3, 1).contiguous()  # [64,4,4,13]
box_values = pred[..., :2*5]                     # [64,4,4,10]
boxes = box_values.reshape(pred.shape[0], 4, 4, 2, 5)
classes = pred[..., 2*5:]                       # [64,4,4,3]
```

**C=3이었다는 사실이나 이 원인이 유일하다는 것은 로그만으로 확정할 수 없다.** 그러나 주어진 13312를 정확히 재현하는 구체적인 후보이므로, 먼저 `pred.shape`과 출력 채널의 의미를 확인하는 것이 합리적이다. 모델이 이미 `[N,S,S,13]`을 반환한다면 마지막 축을 10개로 slice했을 때 10240개가 되어야 한다. 이 경우에는 실행 중인 `B`, `S`, 코드 버전, slice 이전 shape, 클래스/박스 배치 순서를 추가 확인한다.

`view`를 `reshape`로 바꾸는 것만으로 원소 수 불일치는 해결되지 않는다. `reshape`는 비연속 메모리 문제에는 도움이 되지만 축의 의미를 고치거나 클래스 값을 자동으로 제거하지 않는다.

## 2. 코드 전체가 공유해야 하는 계약

| 구간 | 이 코드의 규약 | 혼동하기 쉬운 점 |
|---|---|---|
| 모델 입력 | float32 `[N,3,H,W]`, 값 0~1 | 이미지 파일/NumPy는 흔히 HWC/uint8 |
| 이미지별 GT | `[Mi,4]` 정규화 `cx,cy,w,h` | xyxy나 픽셀 좌표와 섞으면 손실은 돌아가도 의미가 틀림 |
| 이미지별 class | `[Mi]` long, 0~C-1 | background class를 추가하지 않음 |
| 모델 raw 출력 | `[N,S,S,5B+C]` | Conv2d는 원래 NCHW를 반환 |
| 박스 부분 | `[N,S,S,B,5]` | 마지막 5개는 x,y,w,h,confidence |
| 클래스 부분 | `[N,S,S,C]` | v1은 박스마다 클래스 C개가 있는 구조가 아님 |
| GT 셀 인코딩 | xy는 셀 상대, wh는 이미지 상대 | xy와 wh에 모두 S를 곱하면 오류 |
| loss 반환 | scalar | backward 가능한 tensor여야 함 |
| 추론 박스 | `[M,4]` normalized xyxy | 원본 이미지 표시에 W/H 및 전처리 역변환 필요 |

여기서는 박스→클래스 순서를 택했다. 다른 정답 구현은 클래스→박스 순서일 수 있다. 어느 순서든 가능하지만 **head, target, loss, decoder가 일치해야 한다.**

## 3. 시험장에서 먼저 점검할 12가지

| 의심되는 오류 | 확인할 것 | 수정 방향 |
|---|---|---|
| 이미지 채널이 마지막 축 | `images.shape` | NHWC→NCHW `permute(0,3,1,2)` |
| 이미지가 uint8/0~255 | `dtype`, `min`, `max` | float 변환 후 255로 나누기; 이미 0~1이면 중복 나누지 않기 |
| Conv head를 NHWC처럼 slice | `pred.shape` | NCHW→NHWC `permute(0,2,3,1)` |
| head 채널 수 오류 | 마지막 채널과 B/C 설정 | v1은 `5*B+C`; `B*(5+C)`와 구분 |
| 입력 H/W와 grid S 혼동 | backbone 출력과 head 출력 | 최종 공간 크기 S×S를 일치시키기; 이 예제는 adaptive pooling |
| 마지막 배치에서 reshape 실패 | 현재 `images.shape[0]` | `n=pred.shape[0]`; 정해진 batch_size를 하드코딩하지 않기 |
| 셔플 후 라벨 불일치 | 같은 Dataset 항목에서 image/box/class가 나오는지 | 원본 `train_l[idx]`를 별도 추측 인덱스로 붙이지 않기 |
| 물체 개수가 달라 stack 실패 | 각 이미지의 Mi | 이미지 stack, boxes/labels는 list로 유지하는 collate |
| 픽셀 xyxy를 정규화 cxcywh로 오인 | GT의 좌표 의미와 범위 | W/H로 정규화하고 center/width/height를 명시적으로 변환 |
| 행/열과 x/y 혼동 | `row=floor(cy*S)`, `col=floor(cx*S)` | tensor index는 `[row,col]`, 좌표는 `(x,y)` |
| 빈 셀에도 좌표/분류 loss 적용 | object mask, responsible mask | 좌표는 책임 박스만, 분류는 object 셀만 |
| no_grad/detach 범위 과다 | 학습 loss의 grad_fn | 책임 선택/IoU target만 detach; 모델 예측 전체를 detach하지 않기 |

shape 출력은 처음 한 batch에 집중한다. 수천 번 출력하면 제한 시간에 로그만 늘어난다.

```python
images, boxes, labels = next(iter(train_loader))
print(images.shape, images.dtype, images.min().item(), images.max().item())
print([tuple(b.shape) for b in boxes[:3]])
print([tuple(y.shape) for y in labels[:3]])
pred = model(images)
print("prediction:", pred.shape)
print("expected final channel:", 5 * config.boxes + config.classes)
assert pred.shape[1:] == (config.grid, config.grid, config.channels)
```

## 4. 라벨 인코딩은 왜 이런가

객체 중심이 속한 셀 하나를 찾아 라벨을 배정한다. 예를 들어 S=4, 중심 `(0.65,0.35)`이면 `col=2`, `row=1`이다. 해당 셀 안의 위치는 `x=0.65*4-2`, `y=0.35*4-1`이 된다. 폭과 높이는 전체 이미지 대비 크기를 그대로 사용한다.

v1은 셀마다 클래스 확률 하나를 공유하므로 한 셀의 여러 GT를 손실 없이 저장할 수 없다. 이 구현은 기본적으로 충돌을 오류로 알린다. `collision='largest'`는 큰 박스만 남기는 명시적인 타협이다. 조용히 마지막 라벨로 덮어쓰면 문제를 알아채기 어렵다. S를 키워도 모든 충돌이 사라진다는 보장은 없다.

## 5. 손실에서 구분할 세 가지 mask

- **object mask**: 해당 셀에 정답 객체가 있는가?
- **responsible mask**: 해당 셀의 B개 예측 중 현재 GT와 IoU가 가장 높은 박스인가?
- **no-object predictor mask**: 책임 박스를 제외한 predictor인가? 이 예제에서는 `~responsible`로 정의한다.

좌표 오차는 책임 박스에만 적용한다. width/height는 제곱근 공간에서 비교한다. 클래스 오차는 객체가 있는 셀에만 적용한다. confidence는 책임 박스에서 현재 IoU를 목표로 하고 나머지 predictor에서 0을 목표로 한다. confidence target의 IoU는 detach하여, confidence 항이 좌표를 우회해서 바꾸지 않게 한다.

이 코드의 손실은 SSE 기반이다. `CrossEntropyLoss`, BCE, IoU loss로 교체하면 구현 자체는 가능하지만 원래 v1과 달라진다. 시험 문제에 손실 정의가 주어지면 그 정의를 우선한다. no-object 항을 빈 셀에만 적용하는 교육용 코드도 있으므로, 문제의 mask 정의와 반드시 비교한다.

## 6. 이 예제와 원 논문의 차이

| 항목 | 이 예제 |
|---|---|
| backbone | 3개 stride-2 Conv + adaptive pooling + 1×1 head; 작은 교육용 구조 |
| 원 논문의 마지막 linear activation | 기본은 bounded 변형: xywh/conf sigmoid, class softmax. `--output-mode linear`로 raw 출력을 사용 가능 |
| linear 모드 음수 wh | NaN을 막는 signed-sqrt 확장. 원 논문의 학습 결과 재현을 주장하지 않음 |
| 학습 설정 | CPU에서 빠른 확인을 위한 Adam, 작은 합성 데이터; ImageNet pretrain/대규모 증강 없음 |
| 클래스 | 합성 예제는 4색×4모양 조합 16개. 실제 데이터에서는 `--classes C` 수정 |
| 평가 | greedy matching precision/recall, **mAP 계산 아님** |
| 좌표 전처리 | 직접 resize; letterbox를 추가한다면 박스 좌표 변환·역변환을 함께 구현해야 함 |

원 논문의 구조를 정확히 묻는 필기 답안에 이 축소 backbone이나 bounded activation을 그대로 적지 않는다.

## 7. 실행·저장·재사용

저장소 루트에서:

```bash
python -m src.yolo_v1 --epochs 8 --checkpoint outputs/yolo.pt
python -m unittest discover -s tests -p test_yolo.py -v
```

실제 데이터 폴더:

```text
DATA/
  train/images/a.png
  train/labels/a.txt
  val/images/b.png
  val/labels/b.txt
```

라벨 파일 예: `2 0.50 0.45 0.30 0.20` — class 2, 정규화 cxcywh.
이미지에 물체가 없으면 내용이 빈 라벨 파일을 만든다. 파일이 누락된 경우와 빈 이미지를 구분한다.

```bash
python -m src.yolo_v1 --data-root DATA --classes 4 --grid 4 --boxes 2 --image-size 128 --epochs 30
```

체크포인트에는 model state, optimizer state, config, epoch, validation loss가 저장된다. 학습 함수는 최선 validation loss 체크포인트를 복원하여 eval 모델을 반환한다. optimizer는 보관하지만 CLI에 학습 재개 옵션을 제공하는 것은 아니다.

```python
import torch
from src.yolo_v1 import load_model, prepare_images, decode_predictions

model = load_model("outputs/yolo.pt", device="cpu")
images = prepare_images(my_batch, layout="NHWC")  # uint8 [N,H,W,3] 예시
with torch.no_grad():
    outputs = decode_predictions(model(images), model.config, score_threshold=0.1)
# outputs[i]에는 boxes, scores, labels가 있다.
```

학습률·크기·클래스 수·활성화를 바꾸면 검출 점수 분포도 바뀐다. threshold를 고정해 놓고 “검출 없음 = 코드 오류”로 판단하지 말고, loss, GT 좌표, score 분포, 예측 box를 함께 확인한다.

## 8. 검증 결과와 의미

CPU / PyTorch 2.5.1에서 다음을 확인했다.

- 9개 테스트 통과: 실제 shape 오류 재현/수정, NHWC→NCHW, 마지막 작은 배치, target 인코딩/복원, 충돌 정책, 책임 IoU, 빈 GT의 loss 마스킹/유한한 역전파, NMS/decoder, 실제 이미지·txt loader, 체크포인트 동일 출력.
- 고정 seed 7, 합성 train 128/val 32, 8 epoch: train loss `4.1360 → 1.5502`, best validation loss `1.5656`.
- 같은 8 epoch 모델의 threshold 0.02 검출은 TP=0/FP=0/FN=29였다. loss 하락만으로 충분한 검출 학습을 주장할 수 없다.
- 40 epoch를 요청한 추가 실행은 patience=5에 의해 27 epoch에서 종료되었다. best validation loss `1.2639`, 같은 threshold에서 TP=18/FP=304/FN=11이었다. 이 수치는 실제 검출 성능이나 원 논문 성능을 의미하지 않는다.

이 검증의 목적은 **코드의 전체 실행과 명시한 수학적 계약의 일치**다. 실무 모델로 쓰려면 더 많은 데이터, 적절한 validation, augmentation, 충분한 학습과 mAP 평가가 필요하다.

## 참고 원문

- [YOLO v1 논문](https://arxiv.org/abs/1506.02640): §2 Unified Detection, §2.2 Training, §2.3 Inference.
- [PyTorch AdaptiveAvgPool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html): 출력 공간 크기를 명시하는 pooling.
