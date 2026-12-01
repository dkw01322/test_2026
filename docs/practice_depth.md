# Depth Anything V1: 깊이 회귀·마스크·상대 손실·teacher/student 실습

관련 코드: [depth_anything_toy.py](../src/depth_anything_toy.py) · [검증 코드](../tests/test_depth.py)

이 자료는 2시간에 두 문제를 푸는 상황에서 **데이터→깊이 모델→loss→학습→저장→추론**을 연결하거나 그 일부를 고치는 연습이다. 원 Depth Anything V1 전체를 재학습하는 과제가 아니다. 실제 다음 시험의 출제 확률은 알 수 없다.

## 1. 논문에서 가져온 것과 구현의 범위

Depth Anything V1은 비라벨 이미지의 teacher 예측을 활용하고, student에 강한 변형을 주며, 사전학습 특징의 정보를 유지하는 보조 목표를 사용한다. 상대 깊이 학습에서는 깊이를 역수 표현으로 바꾸고 이미지별 scale·shift 차이를 제거한다. 원 모델은 DINOv2 인코더와 DPT decoder를 사용한다.

| 요소 | 이 코드 | 원본과의 차이 |
|---|---|---|
| 인코더·디코더 | 3단계 CNN, 해상도별 projection·융합·업샘플 | DPT의 다중 수준 융합 아이디어를 연습. 원 ViT/DPT 구조·가중치 아님 |
| 상대 깊이 주 손실 | median 중심화·평균 절대편차 정규화 후 L1 | `affine_invariant_l1`에서 원문식의 핵심 구현 |
| LS scale/shift | 별도 `scale_shift_align` 함수 | 유용한 일반 연산이지만 원 V1의 median 손실과 다름 |
| teacher/student | 먼저 teacher 학습, 동결, 새 student 학습 | 작은 합성 데이터와 축소 학습. 원 성능 재현 아님 |
| 증강 | photometric perturbation, 선택적 CutMix | 원본의 모든 증강 분포·비율 재현 아님 |
| feature 보조 손실 | cosine + tolerance, 기준 feature는 동결 teacher CNN | 원 DINOv2 semantic prior를 갖추었다고 주장하지 않음 |
| gradient loss | 인접 픽셀의 오차 차분 | 별도 시험용 선택 항. 원 V1의 주 손실과 구별 |

원문: [Depth Anything V1, §3.1–3.3](https://arxiv.org/html/2401.10891v1). V2와 혼합해서 설명하지 않는다.

## 2. 입력·출력의 약속

| 값 | shape / dtype | 의미 |
|---|---|---|
| images | `[N,3,H,W]`, float32 | RGB, 이 예제에서는 0~1 |
| target | `[N,1,H,W]`, float32 | depth 또는 disparity. 둘을 섞지 않음 |
| valid | `[N,1,H,W]`, bool | 깊이 라벨을 믿고 손실을 계산할 픽셀 |
| prediction | `[N,1,H,W]`, float | 모델의 양수 출력. 단위는 라벨·손실에 따라 달라짐 |
| deep feature | `[N,4D,Hf,Wf]`, float | 보조 특징 비교용 인코더 출력 |

깊이 회귀는 분할과 모양이 비슷해도 정답이 **연속 실수**다. target을 `long`으로 바꾸거나 CE를 적용하지 않는다. 반대로 깊이를 구간 분류로 바꾸라는 문제가 나오면 출력 채널·라벨·손실·decode를 모두 다시 정의해야 한다.

`N`은 현재 배치 크기다. 마지막 배치는 작을 수 있으므로 하드코딩하지 않는다. `(H,W)`를 받는 PyTorch와 `(W,H)`를 받는 PIL resize의 차이도 주석에 표시했다.

## 3. 작은 모델을 끝까지 읽는 순서

```python
f1 = enc1(images)                         # [N,D,H,W]
f2 = enc2(f1)                             # [N,2D,ceil(H/2),ceil(W/2)]
f3 = enc3(f2)                             # [N,4D,ceil(H/4),ceil(W/4)]
z = project3(f3)                         # 특징 채널을 D로 통일
z = resize(z, f2의 크기) + project2(f2)  # 거친 문맥 + 중간 해상도 정보
z = fuse2(z)
z = resize(z, f1의 크기) + f1
prediction = softplus(head(fuse1(z)))     # 양수 [N,1,H,W]
```

해상도를 무조건 두 배씩 곱하는 대신 **skip 특징의 실제 크기**로 보간한다. 홀수 입력에서는 ceil 때문에 단순 2배와 정확한 크기가 달라질 수 있다. `align_corners=False`를 일관되게 사용한다.

원 DPT로 바꾸라는 과제라면 제공 ViT의 여러 층 특징, CLS 제거 여부, token→2D grid 재배열, 각 scale의 채널 projection을 확인한다. 이 코드의 CNN만 “DPT”라고 이름 바꾸면 원 구조가 되지는 않는다.

## 4. 절대 깊이와 상대 깊이는 다른 목표다

### 절대 값 손실: `masked_l1`

```python
safe_pred = where(valid, pred, 0)
safe_target = where(valid, target, 0)
loss = abs(safe_pred - safe_target).sum() / valid.sum().clamp_min(1)
```

전체 이미지 픽셀 수가 아니라 **유효 픽셀 수**로 나눈다. mask가 대부분 0인 샘플의 손실이 부당하게 작아지는 문제를 피한다. `NaN * 0`은 NaN이므로 빼기·나누기 전에 invalid 값을 제거한다.

metric depth에 이 손실을 쓰면 출력은 라벨과 같은 단위를 학습한다. depth가 mm라면 임의로 255로 나누지 않는다. 모델 학습을 위해 m로 변환하려면 train/val/inference에 같은 변환을 쓰고 원 단위 복원도 기록한다.

### 원 V1 형태: `affine_invariant_l1`

각 이미지에서 유효 픽셀만 골라 다음과 같이 정규화한다.

```python
center = median(valid_values)
scale = mean(abs(valid_values - center))
normalized = (values - center) / max(scale, eps)
```

예측과 정답을 각각 정규화한 뒤 L1을 계산한다. `prediction = 3 * target + 10`처럼 **양의** scale·shift만 다르면 같은 상대 구조가 된다. 가까움/멀어짐을 뒤집는 음의 scale은 이 성질에 포함되지 않는다.

정답 depth `z`를 inverse depth `1/z`로 바꾸면 값이 클수록 더 가까운 곳이다. depth는 값이 클수록 더 먼 곳이다. 색상 시각화의 밝기만 보고 방향을 추측하지 말고 데이터 계약으로 확인한다.

상대 손실만으로 학습한 값을 곧바로 meter라고 부를 수 없다. 검증에서 정답으로 scale·shift를 맞추는 것은 **상대 구조 평가**이며, 정답이 없는 실제 추론에서 그 보정값을 얻을 수 있다는 뜻이 아니다.

### 일반 연산 문제: `scale_shift_align`

`a * prediction + b`를 target에 least squares로 맞춘다. 평균을 빼면 다음 식이 된다.

```python
a = covariance(prediction, target) / variance(prediction)
b = mean(target) - a * mean(prediction)
```

유효 픽셀이 하나뿐이거나 prediction이 상수이면 scale이 식별되지 않는다. 코드에서는 `a=1`, `b=mean(target)-mean(prediction)`으로 정했다. 모두 invalid인 경우는 손실 0이다. 이 예외 정책을 바꾸는 문제라면 함수와 테스트를 함께 바꾼다.

**원 V1 손실과 LS 정렬은 다른 함수**다. 또한 제약 없는 LS는 음수 a로 방향 반전까지 맞출 수 있다. 양수 scale만 허용하려면 constrained alignment 정책을 별도로 정의해야 한다.

## 5. 경계 손실의 마스크는 두 픽셀을 본다

가로 차분은 `(x,y)`와 `(x+1,y)`를 비교한다. 두 위치 중 하나라도 invalid이면 그 쌍의 손실을 제외한다.

```python
valid_x = valid[..., 1:] & valid[..., :-1]
error = prediction - target
dx = error[..., 1:] - error[..., :-1]
```

depth 자체를 평탄하게 만드는 것과 정답과의 경계 차이를 줄이는 것은 다르다. 얇은 물체 경계가 중요한데 무조건 smoothness만 크게 주면 경계가 사라질 수 있다. 코드의 `gradient_weight`가 이 항의 강도다.

## 6. teacher/student: 무엇을 동결하고 무엇을 변형하는가

1. 라벨이 있는 데이터로 teacher를 학습한다.
2. 최선 검증 체크포인트를 복원하고 teacher를 `eval()` + `requires_grad_(False)`로 둔다.
3. clean unlabeled image를 teacher에 넣어 pseudo target을 만든다.
4. 새 student에는 변형된 이미지를 넣는다.
5. labeled loss와 pseudo loss를 합쳐 student를 학습한다.

```python
with torch.no_grad():
    pseudo, teacher_feature = teacher(clean_image, return_features=True)
student_input = photometric_augment(clean_image)
student_prediction = student(student_input)
loss_u = affine_invariant_l1(student_prediction, pseudo, valid)
```

teacher의 출력이 목표이므로 teacher에서 `no_grad()`를 쓰는 것은 맞다. VLM의 동결 LM처럼 **앞단 학습 모듈로 경사를 전달해야 하는 경우**와 구별한다.

이 코드에서 pseudo mask의 `finite & positive`는 최소한의 유효성 검사다. 그것이 정확도를 보장하는 confidence는 아니다. 확실한 confidence head가 제공되면 threshold를 추가할 수 있지만, 단순히 depth가 크거나 작은 곳이 더 믿을 만하다고 가정하지 않는다.

### CutMix에서 중요한 예외

다른 이미지의 relative prediction은 서로 scale이 다를 수 있다. 따라서 섞은 그림의 두 영역을 **각각 원본 teacher의 target과 정규화·비교**하고 면적으로 가중한다. target 두 개를 합친 뒤 전역 정규화 한 번만 하면 원본별 scale 차이가 왜곡될 수 있다.

`cutmix_unlabeled`는 `target_a`, `target_b`, `mask_a`, `mask_b`를 따로 반환한다. `cutmix_relative_loss`가 두 영역의 손실을 합친다. 고정 직사각형을 사용하는 작은 구현이며 원본 증강 분포의 재현은 아니다.

### feature alignment

`feature_cosine_loss`는 채널 축에서 feature vector의 cosine을 구한다. teacher 특징은 detach하고, 이미 충분히 비슷한 위치는 더 억지로 맞추지 않는 tolerance를 둔다. RGB CutMix를 했다고 unmixed teacher feature를 그대로 그 위치에 비교하면 대응이 어긋난다. 이 코드는 feature 항을 clean image의 별도 forward에서 계산한다.

기본 `feature_weight=0`이다. 활성화해도 원본 DINOv2 semantic feature를 확보한 것은 아니다. 제공된 semantic encoder로 교체하는 경우 feature의 공간 크기·채널·좌표 대응을 먼저 맞춘다.

## 7. 실행 명령

저장소 루트에서 실행한다. 기본 학습에 torch/numpy/Pillow 외 모델 다운로드는 없다.

```bash
# 절대 깊이 supervised toy: 데이터 → 학습 → 최선 저장 → 재로딩
python -m src.depth_anything_toy --mode supervised --epochs 8

# teacher를 먼저 학습한 뒤 새 student 학습
python -m src.depth_anything_toy --mode both --teacher-epochs 8 --epochs 8

# 원 V1 개념에 가까운 상대 disparity + 영역별 CutMix 손실 경로
python -m src.depth_anything_toy --representation disparity --loss median --cutmix

# 선택적 frozen feature 보조항
python -m src.depth_anything_toy --cutmix --feature-weight 0.01

# 실제 RGB/depth npy 데이터. 기본 resize는 24×24이며 Dataset의 size를 수정할 수 있음.
python -m src.depth_anything_toy --data-root DATA --mode supervised --epochs 20

# RGB만 있는 비라벨 이미지 폴더를 teacher/student 학습에 추가
python -m src.depth_anything_toy --data-root DATA --mode student \
    --unlabeled-root DATA/unlabeled/images --epochs 20 --cutmix

# 저장 모델로 원본 해상도 이미지 추론. 부동소수점 npy 저장.
python -m src.depth_anything_toy --checkpoint outputs/depth_student.pt \
    --image sample.png --output outputs/prediction.npy

python -m unittest tests.test_depth -v
```

실데이터 폴더는 다음 이름 관계를 사용한다.

| 입력 | 대응 정답 |
|---|---|
| `DATA/train/images/001.png` | `DATA/train/depths/001.npy` |
| `DATA/val/images/002.png` | `DATA/val/depths/002.npy` |

`.npy`의 0·음수·NaN·Inf는 invalid로 처리한다. 기본 resize는 이미지 bilinear, depth와 mask nearest다. sparse depth의 보간 전략은 문제 조건에 맞게 바꿔야 한다. 단순 bilinear로 0과 유효 depth를 섞으면 잘못된 중간 깊이가 생길 수 있다.

비라벨 데이터는 `RGBOnlyDataset`을 사용하며 깊이 파일이 필요 없다. 해당 DataLoader는 `Tensor[N,3,H,W]`를 그대로 반환한다. `extract_unlabeled_images`는 Tensor와 `(images, ...)` tuple을 구분하여, 실수로 `batch[0]`으로 첫 이미지만 꺼내는 것을 방지한다. 외부 Dataset이 dict를 반환하면 `{'images': Tensor}` 규약을 사용한다. 별도 `--unlabeled-root`를 주지 않은 실데이터 student 실행은 훈련 RGB만 재사용하므로 추가 데이터의 효과를 검증하는 실험은 아니다. 검증 데이터는 계속 정답 깊이가 있는 별도 `val` split을 사용한다.

## 8. 45~60분 단위로 연습할 토이 과제 세 가지

### 과제 A: 깊이 회귀 전체 작성

RGB와 `.npy` 깊이가 주어졌다고 가정한다. Dataset, TinyDepthNet, valid mask, L1+gradient loss, train/val, best checkpoint, 원본 크기 추론을 연결한다. 먼저 `--mode supervised`를 읽고 스스로 다시 구성한다.

변형: target이 meter에서 millimeter로 바뀌거나 1/depth가 되면 값 변환, loss 의미, 출력 역변환, 설명을 함께 수정한다. 모델 출력 shape만 같다고 같은 문제는 아니다.

### 과제 B: 상대 깊이 손실과 오류 수정

`target`의 이미지별 scale이 달라 raw L1 학습이 잘되지 않는 상황이다. median 기반 손실을 구현하고 all-invalid/상수 map/NaN을 처리한다. LS 정렬을 요구하는 문제라면 별도 함수로 바꾼다.

변형: 마스크가 `[N,H,W]`로 제공되면 채널 축을 한 번 추가한다. 무작정 모든 차원을 squeeze하면 N=1일 때 batch 축까지 사라질 수 있다.

### 과제 C: 제공된 teacher를 이용한 student 학습

teacher와 데이터로더가 제공됐다고 가정한다. clean teacher 예측, perturbed student 입력, 영역별 pseudo loss, teacher 동결, labeled+pseudo 합산을 완성한다. teacher와 student가 같은 객체를 참조하지 않는지도 확인한다.

변형: CutMix가 flip/crop으로 바뀌면 image와 pseudo/valid에 동일 기하 변환을 적용한다. 색상 변화만 추가하는 경우에는 깊이 좌표를 바꾸지 않는다.

## 9. 오류 수정표

| 증상 | 흔한 원인 | 고칠 위치·확인 방법 |
|---|---|---|
| loss가 NaN | invalid depth를 빼거나 나눈 뒤 mask 곱함 | `_masked_pair`처럼 산술 전에 `where` |
| invalid가 많을수록 loss가 작음 | 전체 H×W로만 나눔 | valid count 또는 문제에서 정한 per-image reduction |
| 음수 폭의 그림처럼 깊이가 뒤집힘 | depth와 inverse depth를 혼합 | representation과 near/far 의미 확인 |
| 성능은 좋아 보이는데 meter가 안 맞음 | 상대 손실을 metric 평가로 해석 | 목표 단위를 분리하고 calibration 규약 확인 |
| 상수 prediction에서 나눗셈 오류 | LS var 또는 MAD scale이 0 | clamp와 singular fallback |
| mask만 뒤집히지 않음 | image만 flip | `paired_horizontal_flip`로 세 값을 함께 변환 |
| 홀수 크기에서 skip add 오류 | decoder를 무조건 scale_factor=2로 보간 | 실제 skip 크기를 `size=`로 사용 |
| 깊이값이 0~1로 찌그러짐 | depth에도 RGB의 `/255` 적용 | float 원 단위를 보존 |
| teacher가 계속 바뀜 | teacher를 optimizer에 포함하거나 train 모드 유지 | freeze/eval/no_grad, 저장 전후 state 비교 |
| student가 학습 안 됨 | student forward도 no_grad/detach | teacher만 차단, student grad 확인 |
| 비라벨 입력에서 채널/배치 오류 | Tensor 배치에 `[0]`을 적용해 CHW가 됨 | `extract_unlabeled_images`로 배치 형식 구분 |
| CutMix 경계 양쪽의 구조가 어긋남 | 두 원본 target을 전역 1회 정렬 | 영역별 정규화/손실 후 면적 가중 |
| feature loss가 지배함 | 잘못된 채널·좌표 대응, 과한 가중치 | 채널 cosine·동일 위치·tolerance·가중치 점검 |
| 재로딩 후 의미가 바뀜 | representation/loss/config 기록 누락 | checkpoint metadata 확인 |

## 10. 코드 검증 범위

테스트는 affine 복원, median 양의 affine 불변성, 상수·빈 mask·NaN, 유효 인접 차분, paired flip, disparity 방향, CutMix 영역 정렬, teacher detach, NPY 단위, 홀수 해상도, supervised/student 저장·복원, **실제 RGB-only 폴더의 student 경사와 teacher 동결**을 확인한다. 합성 데이터의 loss 감소는 자연영상 깊이 성능이나 student가 teacher를 능가한다는 증거가 아니다.
