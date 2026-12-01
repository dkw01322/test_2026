# PointNet: 점군 분류·점별 분할·가변 점 수 오류 수정

코드: [src/pointnet.py](../src/pointnet.py) · 검증: [tests/test_pointnet.py](../tests/test_pointnet.py)

이 자료는 2시간에 2문제를 푸는 시험을 위한 자체 연습이다. 아래 유형이 실제로 출제된다는 뜻은 아니다. 작은 데이터에서 전체 학습 흐름을 완성하고, 점의 축·순서·패딩·라벨 문제를 수정하는 데 집중한다.

## 먼저 실행

```bash
python -m src.pointnet --task both --epochs 20
python -m src.pointnet --task classification --epochs 10 --no-tnet
python -m src.pointnet --task segmentation --epochs 10 --no-tnet
python -m unittest tests.test_pointnet -v
```

기본 데이터는 구면 표면·상자 내부·평면·선의 네 가지 점군이다. 분할 정답은 정규화된 좌표에서 `x >= 0`인 점과 나머지 점이다. 분류와 점별 분할의 경로를 확인하는 합성 문제이며, 자연 물체의 의미적 부위를 학습하는 데이터는 아니다.

## 1. 무엇을 구현할 수 있어야 하나

| 실습 단위 | 이미 구현한 함수/클래스 | 작업의 의미 |
|---|---|---|
| 가변 길이 배치 | `point_collate` | 점 개수가 다르므로 pad하고 실제 점 mask 생성 |
| 점군 정규화 | `normalize_points` | 중심 이동·최대 반지름 스케일링, 패딩 제외 |
| 점별 특징 | `shared_mlp` | 모든 점에 동일한 가중치를 적용 |
| 순서 무관 집계 | `masked_max` | 점 N축을 제거하여 전체 물체 특징 생성 |
| 입력 정렬 | `TransformNet(3)` | 각 샘플의 3×3 행렬 예측, 좌표에 적용 |
| 특징 정렬 | `TransformNet(width)` | 특징 공간의 행렬 예측 |
| 정렬 벌점 | `orthogonal_regularizer` | 행렬이 정보가 심하게 붕괴하는 방향으로 변하는 것을 억제 |
| 전체 분류 | `TinyPointNet.classifier` | 점군 하나에 class 하나 |
| 점별 분할 | `TinyPointNet.segmenter` | local+global 특징을 사용해 점마다 class 예측 |
| 분할 평가 | `segmentation_confusion`, `mean_iou` | 패딩을 제외한 confusion·dataset mIoU |
| 전체 실행 | `fit`, `load_model`, `predict` | 학습·검증·최적 상태 저장·재로딩·추론 |

## 2. 축과 의미를 먼저 고정

| 변수 | 크기·자료형 | 의미 |
|---|---|---|
| 샘플 `points` | `[Mi,3]`, float32 | Mi개 점의 x,y,z; 점 개수는 샘플마다 다름 |
| 배치 `points` | `[B,Nmax,3]`, float32 | 우측에 점 패딩 |
| `valid` | `[B,Nmax]`, bool | True가 실제 점 |
| `class_ids` | `[B]`, long | 점군 전체의 클래스 |
| `point_labels` | `[B,Nmax]`, long | 각 점의 클래스, 패딩·미라벨=-100 |
| `input_transform` | `[B,3,3]` | 행벡터 `points @ T`로 적용 |
| `local` | `[B,Nmax,width]` | 점별 특징 |
| `global_feature` | `[B,128]` | 점축 max pooling 결과 |
| 분류 출력 | `[B,C]` | softmax 이전 logits |
| 분할 출력 | `[B,Nmax,P]` | softmax 이전 logits |

`nn.Linear`는 마지막 축에 적용되므로 B와 N을 그대로 보존한다. 따라서 `[B,N,D]`에 Linear를 적용하는 것이 점마다 다른 모델을 만드는 것은 아니다. `Conv1d(kernel_size=1)`로 바꿀 경우에는 `[B,D,N]`으로 transpose해야 한다.

## 3. 코드 흐름을 읽는 순서

1. **전처리**: 한 샘플의 점을 중심·반지름으로 정규화한다. 여기서는 데이터셋 전체 평균을 fit하지 않는다. 절대 위치나 크기가 예측 목표라면 정규화가 필요한 정보를 없애므로 `--no-normalize`를 사용한다.
2. **입력 T-Net**: 점별 특징을 만들고 max pooling하여 샘플마다 3×3 행렬을 예측한다. 최종 층을 0으로 초기화하고 항등행렬을 더하므로 처음에는 입력을 그대로 통과시킨다.
3. **공유 특징 추출**: 모든 점에 같은 MLP를 적용한다. 특징 T-Net은 이 특징 벡터의 정렬을 학습한다.
4. **전역 집계**: 유효한 점만 대상으로 max를 취한다. 점의 나열 순서는 바뀌어도 집계 결과는 같다.
5. **분류**: 전역 특징만 head에 넣는다.
6. **분할**: 전역 특징을 각 점으로 `expand`한 뒤 점별 local 특징과 연결한다. 각 점의 구별 정보가 유지되어야 한다.
7. **학습**: 선택한 task의 CE와 특징 T-Net 벌점을 더한다. 실제 점만 분할 CE에 참여한다.

분류는 **순열 불변성(permutation invariance)**, 분할은 **순열 등변성(permutation equivariance)**을 기대한다. 분할 입력 점의 순서를 바꾸면 출력 라벨의 순서도 똑같이 바뀌어야 한다. 두 경우를 혼동하여 분할 출력을 정렬해 비교하면 잘못된 검사가 된다.

## 4. 조건이 바뀔 때 함께 고칠 곳

| 변경 조건 | 코드 변경 | 함께 확인할 것 |
|---|---|---|
| 클래스 4→10 | `classes=10` | class_id 범위 `[0,10)`, 출력·checkpoint config |
| 분할 라벨 2→6 | `parts=6` | point_labels 범위, CE, mIoU의 confusion 크기 |
| 점 수 64→1024 | 데이터 점 수만 변경 가능 | 메모리, DataLoader padding 비용, 평균 loss의 정의 |
| 모든 샘플 점 수가 다름 | 현재 `point_collate` 사용 | pooling·정규화·loss·metric에 valid 전달 |
| 입력 XYZ+RGB | 입력 MLP의 차원을 6으로 확장 | 3×3 입력 T-Net은 XYZ에만 적용; RGB를 공간 회전시키지 않음 |
| 입력 XYZ+normal | XYZ와 normal의 처리 경로 분리 | rigid 회전이면 normal에도 회전 적용; 일반 변환은 normal의 변환 규칙 확인 |
| 크기·위치가 라벨과 관련 | 정규화 끄거나 원 통계를 별도 피처로 제공 | 학습과 추론 전처리 동일성 |
| 학습은 분류만 | `task='classification'` | point_labels를 -100으로 채워도 됨 |
| 일부 점만 분할 정답 존재 | 해당 점 이외 `point_labels=-100` | valid는 실제 점 여부, -100은 감독 여부. 두 마스크의 목적은 다름 |
| T-Net 제거 | `input_tnet=False, feature_tnet=False` | 손실에서 변환 벌점이 None을 허용하는지 확인 |
| global max→mean | valid 점수로 나누는 masked mean으로 변경 | 점 밀도·개수 변화에 따른 표현 특성도 달라짐 |

T-Net의 직교 벌점은 `mean_B sum_(i,j)(T T^T-I)^2`다. `sum`을 `mean`으로 바꾸거나 특징 차원을 크게 바꾸면 벌점의 크기도 바뀐다. `regularizer_weight`를 그대로 유지해도 같은 효과라고 가정하지 않는다. 직교에는 반사도 포함되며, 벌점이 회전 불변성을 수학적으로 보장하지는 않는다.

## 5. 실제 파일을 연결하는 완전 예시

```python
from pathlib import Path
import numpy as np

# 이미 가지고 있는 numpy 점군과 라벨을 한 샘플 파일로 저장한다.
path = Path('DATA/train')
path.mkdir(parents=True, exist_ok=True)
points = np.random.default_rng(7).normal(size=(150, 3)).astype(np.float32)
# 이 예시는 좌표 기준 라벨이므로 중심/크기 정규화 이후 정답을 정의한다.
points -= points.mean(axis=0, keepdims=True)
points /= max(np.linalg.norm(points, axis=-1).max(), 1e-6)
point_labels = (points[:, 0] > 0).astype(np.int64)
np.savez(path / 'sample_000.npz', points=points,
         class_id=np.int64(0), point_labels=point_labels)
# DATA/val에도 별도 샘플을 준비한다. 위 파일을 그대로 복사해 검증하지 않는다.
```

```bash
python -m src.pointnet --data-root DATA --task both --classes 4 --parts 2 --epochs 20
```

분류 전용이면 npz에 `point_labels`를 생략해도 되고, 분할 전용이면 `class_id`를 생략해도 된다. `.npy`의 경우 점만 저장하고 같은 위치의 `sample_000.labels.npz`에 라벨을 넣는다. `allow_pickle=False`를 사용하므로 object 배열 대신 샘플별 숫자 배열을 저장한다.

파일 없이 이미 메모리에 있는 점군을 예측하는 방법:

```python
import torch
from src.pointnet import load_model, predict
model = load_model('outputs/pointnet.pt')
clouds = [torch.randn(70, 3), torch.randn(120, 3)]
class_ids, point_ids = predict(model, clouds, normalize=True)
# class_ids.shape == (2,), len(point_ids[0])==70, len(point_ids[1])==120
```

## 6. 45~60분 연습 세 가지

**A. 작은 점군 분류기를 처음부터 완성하기**

입력: `[B,N,3]`, 정답: `[B]`, 클래스 4개. `--no-tnet --task classification`을 기준으로 시작한다. 데이터→shared MLP→max→head→CE→학습→eval 반환을 연결한다. 시간이 남으면 T-Net을 추가한다. 완료 기준은 출력 크기, 유한한 loss/gradient, 별도 seed 검증, 저장·복원이다.

**B. 분류 코드를 점별 분할로 바꾸기**

기존 전역 특징만 사용한 코드에서 local feature를 보존하고, global을 N번 확장해 연결한다. 출력 `[B,N,P]`와 라벨 `[B,N]`을 맞추고, 점을 섞을 때 라벨도 같은 순열로 섞는다. 패딩을 분할 loss와 confusion에서 제외한다. 입력 순열에 따라 출력도 같은 순열로 바뀌는 테스트로 마무리한다.

**C. 가변 점 수·정렬·패딩 오류 수정하기**

길이가 다른 점군을 같은 배치로 넣고, 패딩 때문에 max가 달라지거나 T-Net이 0행렬로 시작하는 오류를 수정한다. `point_collate`·`masked_max`·`TransformNet.final`·벌점 네 부분을 중심으로 본다. 패딩에 큰 수 또는 NaN을 넣어도 실제 점의 예측이 바뀌지 않아야 한다.

## 7. 자주 생기는 오류와 직접 고치는 방법

| 증상 | 원인 | 수정 위치 |
|---|---|---|
| Conv1d가 채널 수 오류 | `[B,N,3]`를 그대로 Conv1d 입력 | `transpose(1,2)` 또는 현재 Linear 방식 사용 |
| 분류 출력에 점 수가 남음 | 특징 D축을 pooling | `[B,N,D]`이면 `max(dim=1)` |
| 패딩을 늘리면 예측 변경 | 0 패딩이 음수 특징보다 커 max에 참여 | max 전에 invalid를 `-inf`로 변경 |
| NaN padding을 0으로 곱해도 NaN | `NaN*0`은 NaN | 연산 전에 `torch.where` 사용 |
| 점별 정확도만 이상함 | 점을 섞고 라벨을 그대로 둠 | 같은 permutation으로 점·라벨 동시 indexing |
| 분할이 모든 점에 같은 결과 | global만 사용, local을 잃음 | local+global을 마지막 특징축으로 concat |
| T-Net 시작부터 점이 전부 붕괴 | 행렬을 0으로 초기화하고 항등항 누락 | `delta + eye(K)` |
| 회전 증강 후 정확도 악화 | 좌표 기준 라벨에 라벨 불변 변환을 가정 | 증강을 끄거나 라벨 변환 규칙 재정의 |
| CE 차원 오류 | `[B,N,P]`를 CE에 직접 넣어 N을 class로 해석 | `logits[supervised]`→`[Mvalid,P]`, label→`[Mvalid]` |
| 검증 지표가 비정상적으로 좋음 | train 점군을 그대로 val에 재사용 | 별도 점군/객체 단위 분할, 중복 제거 |

틀린 코드와 대응 코드를 비교한다.

```python
# 잘못된 max: 음수 특징에서는 padding 0이 최대가 된다.
global_bad = features.max(dim=1).values
# 올바른 max: 실제 점만 후보로 쓴다.
global_ok = features.masked_fill(~valid[..., None], -torch.inf).amax(dim=1)

# 잘못된 분할 정렬: points만 섞고 labels는 그대로 유지.
permutation = torch.randperm(points.shape[0])
points, labels = points[permutation], labels[permutation]

# cross_entropy의 class 축 오해를 피하는 방식:
supervised = valid & (labels != -100)
loss = torch.nn.functional.cross_entropy(logits[supervised], labels[supervised])
```

마지막 코드의 `points/labels`는 단일 샘플, `logits/valid/labels` 손실 예시는 배치라는 점을 구별한다. 시험 답안에서는 변수를 새로 선언해 두 상황의 축을 섞지 않는 편이 안전하다.

## 8. 원 논문과의 차이 및 검증

원리상 유지한 부분은 공유 점별 특징, 대칭 max, 입력·특징 T-Net, 전역/국소 결합이다. 폭은 작게 줄였고 BatchNorm 대신 점별 LayerNorm을 사용한다. 분할에 object category one-hot 조건을 추가하는 ShapeNet식 head, 원 학습률 일정, 원 데이터셋 평가 규칙은 재현하지 않았다. 현재 mIoU는 전체 데이터의 confusion을 합한 dataset-level 방식이다.

Python 3.12/PyTorch 2.5.1 CPU에서 **11개 테스트 통과**. 20 epoch 기본 실행에서 훈련 loss는 1.9737→0.0158로 감소했다. 최적 검증 모델은 16 epoch, loss 0.0211, 전체 분류 정확도 100%, 점별 정확도 99.66%였다. 체크포인트 재로딩 후 예측이 일치했다. 이 수치는 작은 합성 데이터의 동작 검증이며 실제 점군 일반화 성능이 아니다.

원문과 공식 구현: [PointNet 논문](https://arxiv.org/abs/1612.00593), [공식 분류 구현](https://github.com/charlesq34/pointnet/blob/master/models/pointnet_cls.py), [공식 분할 구현](https://github.com/charlesq34/pointnet/blob/master/models/pointnet_seg.py).
