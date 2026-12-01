# BEVFormer 실전: 투영 · 다중 카메라 집계 · 시간 정렬 · 점유 분할

대상 논문: [BEVFormer, 2022](https://arxiv.org/abs/2203.17270), [원문 Method](https://arxiv.org/html/2203.17270v2), [공식 저장소](https://github.com/zhiqi-li/BEVFormer).

원 논문은 BEV query가 여러 카메라 특징과 과거 BEV 정보를 읽도록 설계한다. 이 자료는 그 연결을 작은 지면 점유 분할 문제로 만든다. **BEVFormer 전체·원본 가중치·주행 성능을 재현하는 모델이 아니다.** 순수 PyTorch로 좌표 변환, 마스크, bilinear sampling, 학습 가능한 지역 offset, 시간 warp와 학습·복원까지 실제 실행한다.

## 1. 50~60분 구현 문제로 바뀌기 쉬운 단위

아래는 시간 제약과 논문의 핵심 연산을 바탕으로 나눈 **연습 단위**다. 실제 출제 가능성을 확인한 목록은 아니다.

| 과제 형태 | 구현할 부분 | 이 코드에서 찾을 곳 |
|---|---|---|
| “주어진 3D 점을 여러 카메라에 투영하라” | R/t, K, depth, in-image mask | `project_reference_points` |
| “각 BEV 셀에서 영상 특징을 모아라” | 픽셀 좌표 정규화, grid_sample, 유효점 평균/attention | `sample_camera_features`, `SpatialCrossAttention` |
| “참조점 주변 K개를 학습해서 읽어라” | query→offset, 좌표 단위, sample 축 결합 | `SpatialCrossAttention.offset` |
| “과거 BEV를 ego motion에 맞춰라” | 현재→과거 역방향 warp, grid 축, valid mask | `warp_previous_bev` |
| “과거가 없는 샘플도 처리하라” | state=None, history valid, scene reset | `TinyBEVFormer.forward`, `stream_step` |
| “두 시점을 attention으로 결합하라” | 시간 후보 축 softmax, 과거 padding 제외 | `TemporalTwoFrameAttention` |
| “전체 occupancy 학습 코드를 완성하라” | 이미지/보정값/target loader, BCE+Dice, train/eval, save | `NPZBEVDataset`, `train_model` |

완전한 프로젝트 전체를 1시간 안에 처음부터 적는 훈련보다, 위 단위를 바꾼 다음 나머지 경로가 계속 작동하는지 확인하는 연습이 목적이다.

## 2. 바로 실행

저장소 루트에서 실행한다. PyTorch와 NumPy만 필요하며 데이터·가중치 다운로드가 없다.

```bash
# 다중 카메라 + 시간 gate + 학습/검증 + 최선 모델 복원
python -m src.bevformer_toy --epochs 8

# 과거 BEV 없이 공간 집계만 비교
python -m src.bevformer_toy --epochs 8 --spatial-only

# 두 프레임의 같은 셀을 후보로 삼는 작은 시간 attention
python -m src.bevformer_toy --epochs 6 --temporal-fusion attention

# 카메라 수는 가중치의 고정된 입력 채널 수가 아니다.
python -m src.bevformer_toy --cameras 4 --grid 16 --image-size 40 --epochs 8

python -m unittest tests.test_bevformer -v
```

기본 경로는 서로 다른 seed의 훈련 장면 64개, 검증 장면 16개를 사용한다. 물체는 지면의 직사각형이고, 위에서 내려다보는 3대의 원근 카메라로 렌더링한다. 각 영상은 카메라 픽셀의 광선과 지면의 교점에서 색을 계산한다. **타깃 BEV를 입력 텐서에 섞지 않는다.** 현재와 과거는 같은 세계 장면을 조금 다른 ego pose에서 관찰한다.

실제 주행 카메라보다 쉬운 배치이며 동적 물체·가림의 물리적 일관성까지 모델링하지 않는다. 기본 데모의 카메라 한 대를 가리는 변형은 단순 입력 손실이다.

## 3. 좌표계부터 고정한다

| 대상 | 이 예제의 규약 |
|---|---|
| ego/world의 x | 오른쪽. BEV의 열 방향으로 증가 |
| ego/world의 y | 앞쪽. BEV의 행 방향으로 증가 |
| ego/world의 z | 위쪽 |
| camera 좌표 | x=영상 오른쪽, y=영상 아래쪽, z=카메라 앞쪽 |
| `ego_to_camera` | `p_camera = R @ p_ego + t` |
| `world_from_ego` | ego 좌표의 점을 세계 좌표로 보내는 행렬 |
| K | 모델 입력 이미지의 픽셀 단위 fx, fy, cx, cy |
| BEV 범위 | 기본 x/y 모두 [-2,2]m. 값은 격자 경계, 참조점은 셀 중심 |
| 이미지 좌표 | u=x=열, v=y=행, 정수 좌표가 픽셀 중심 |

다른 문제에서 차량 x-forward/y-left 좌표계를 쓰면 이 예제의 이름만 믿고 그대로 넣지 않는다. 좌표축과 행렬 방향을 먼저 맞춘다. `camera_to_ego`를 주었다면 역행렬로 바꾼다. `world_to_camera`를 주었다면 `world_to_camera @ world_from_ego`로 현재 ego→camera를 만든다.

### 핵심 형태 표

| 단계 | 형태 |
|---|---|
| 입력 RGB | `[B,Ncam,3,Himg,Wimg]`, float [0,1] |
| 카메라 작동 여부 | 선택적 bool `[B,Ncam]`의 `camera_valid`. True=사용 가능 |
| K / ego→camera | `[B,Ncam,3,3]` / `[B,Ncam,4,4]` |
| BEV 참조점 | `[B,Q,Z,3]`, Q=Hbev×Wbev |
| 투영 uv / valid | `[B,Ncam,Q,Z,2]` / `[B,Ncam,Q,Z]` |
| offset 적용 좌표 | `[B,Ncam,Q,Z,Ksample,2]` |
| CNN 특징 | `[B,Ncam,C,Hf,Wf]` |
| 샘플 특징 | `[B,Ncam,Q,Z,Ksample,C]` |
| attention 후보 | `[B,Q,Ncam×Z×Ksample,C]` |
| BEV 특징 | `[B,C,Hbev,Wbev]` |
| 점유 logits / target | `[B,1,Hbev,Wbev]` / 동일 크기의 0·1 |

여기서 K 행렬과 `Ksample`은 다른 기호다. 배치 B, 카메라 Ncam, 높이 Z, sample 수를 변수 하나로 재사용하지 않는다.

## 4. 투영과 sampling의 의미

`project_reference_points`는 먼저 점을 카메라 좌표로 바꾸고 K를 곱한다. 마지막으로 동차 좌표의 세 번째 성분으로 나눈다. 원래 camera z를 보존하여 앞쪽 여부를 판정하고, 영상 밖 점은 mask=False로 표시한다.

음수 z를 `clamp_min(eps)`한 뒤 그 값을 가지고 앞쪽 여부를 판단하면 뒤쪽 점이 앞쪽으로 잘못 들어올 수 있다. **분모 안정화와 물리적 유효성 판정은 별개**다.

픽셀 중심 u,v를 `align_corners=False`의 sampling grid로 바꾼다.

```python
grid_x = 2 * (u + 0.5) / image_width - 1
grid_y = 2 * (v + 0.5) / image_height - 1
```

`grid_sample`은 grid의 마지막 두 값을 (x,y)로 해석한다. 이미지의 배열 인덱스는 `[row, col]`이므로 순서를 바꾸기 쉽다. 특징 해상도가 영상의 절반이더라도 동일 공간 범위를 덮으면 위 식의 분모는 **uv를 정의한 원본 이미지 크기**다. 단, crop·letterbox·특징의 중심 offset이 추가되면 해당 변환을 먼저 반영해야 한다.

표본이 전부 무효인 BEV 셀도 존재할 수 있다. mask를 적용한 softmax가 NaN을 만들지 않도록 해당 행의 weight는 전부 0이다. Linear의 bias도 집계 무효 행에서 제거한다. 최종 BEV에는 학습 query의 prior가 남을 수 있지만, 그것을 실제 관측 정보라고 해석해서는 안 된다.

고장·미수신 카메라는 `camera_valid=False`로 제외한다. 검은 영상으로 채우기만 하면 CNN bias와 attention에 여전히 기여할 수 있다. 코드는 무효 카메라의 값을 CNN 전에 0으로 바꾸고, 투영 후보 mask에서도 제외한다. 따라서 무효 영상에 NaN이 있어도 정상 카메라 특징을 오염시키지 않는다. 보정 행렬 K/T 자체는 무효 카메라에서도 유한한 형태를 전달해야 한다.

## 5. 공간 attention에서 바꿀 수 있는 것

BEV query가 높이별 참조점 주변 offset을 예측한다. 코드의 offset 단위는 **입력 이미지 픽셀**이다. 카메라별로 샘플한 feature를 key/value로 바꾸고, query와 key의 내적으로 weight를 계산한다. 카메라·높이·지역 sample을 후보 축으로 합친 뒤 그 축만 softmax한다.

가장 단순한 문제라면 attention 대신 유효한 feature의 평균으로 바꿀 수도 있다.

```python
# candidates [B,Q,M,C], mask [B,Q,M]
weighted = torch.where(mask[..., None], candidates, 0)
pooled = weighted.sum(dim=2) / mask.sum(dim=2, keepdim=True).clamp_min(1)
```

평균으로 변경해도 무효점은 분자와 분모에서 모두 제외해야 한다. 투영 결과가 맞아도 mask를 쓰지 않으면 영상 밖의 padding이 특징에 섞인다. 음수 depth, 여러 카메라에 보이는 셀, 어느 카메라에도 보이지 않는 셀을 별도로 검증한다.

## 6. 시간 warp는 현재 셀에서 과거 값을 읽는다

현재 격자 점 `p_current`가 이전 ego 좌표계에서 어디에 있었는지 구한다.

```python
T_previous_from_current = inverse(T_world_from_previous) @ T_world_from_current
p_previous = T_previous_from_current @ p_current
```

그 위치를 이전 BEV의 sampling grid로 변환한다. 현재 화면으로 이전 feature를 정방향으로 흩뿌리는 연산이 아니다. 현재 ego가 x방향으로 1m 이동했다면, 현재 x=0인 점은 이전 좌표계 x=1에 대응한다. 이 부호를 테스트로 확인한다.

BEV 셀의 metric 경계를 `[-1,1]`에 대응시키면 `align_corners=False`의 셀 중심 규약과 맞는다.

```python
gx = 2 * (x_previous - x_min) / (x_max - x_min) - 1
gy = 2 * (y_previous - y_min) / (y_max - y_min) - 1
```

이 warp는 z 변화가 없는 평면 SE(2) 이동/yaw만 지원한다. roll·pitch·높이 이동을 일반적인 지면 BEV의 동일한 2D 변환으로 처리하면 안 된다. 코드가 이런 입력을 발견하면 오류를 낸다.

`previous_valid`는 과거에 관측 가능했던 셀의 mask다. feature와 mask를 함께 보간하고 유효 기여로 나누므로, 무효 셀의 NaN이나 0이 정상 값의 평균을 오염시키지 않는다. 과거 범위를 벗어나면 과거 정보를 사용하지 않는다.

반환되는 `visible`은 현재 관측과 정렬된 과거의 유효 영역의 합집합이다. 현재 카메라가 잠시 끊겨 과거 특징만 사용한 셀도 다음 상태에 전달할 수 있다. 오래된 정적 정보를 계속 믿지 않으려면 별도의 age/confidence 감소 정책을 추가해야 하며, 이 예제는 age를 추적하지 않는다.

시간 융합은 두 옵션이다.

- **gate**: 현재와 정렬된 과거를 채널별 sigmoid gate로 섞는다.
- **attention**: 같은 셀의 현재·과거를 두 후보로 두고 softmax한다. 무효 과거는 제외하며 과거가 전혀 없으면 현재를 그대로 반환한다.

둘 모두 원 논문의 주변 offset을 읽는 deformable temporal attention과 동일하지 않다. 계산과 마스크를 이해하기 위한 완결된 축소 경로다.

## 7. 이전 프레임을 안전하게 전달하기

학습에서는 각 샘플의 `previous_images`를 같은 모델로 인코딩하고 detach하여 현재와 결합한다. shuffled batch의 이전 반복 결과를 무작정 넘기지 않는다. 서로 다른 장면이 섞이기 때문이다. 과거 BEV 대신 과거 정답 mask를 넣는 것도 일반적인 추론 조건과 달라진다.

```python
# 스트리밍 추론: 행마다 같은 장면이 이어진다는 조건.
probability, state = stream_step(model, images, K, ego_to_camera, world_from_ego, state)
# 새로운 장면·영상·차량이면 반드시 초기화.
state = None
```

현재 코드의 학습은 과거 프레임까지 gradient를 전파하지 않는 짧은 history 방식이다. 전체 시퀀스 역전파가 요구되면 이전 인코딩의 no_grad/detach를 제거하고 메모리와 optimizer.step 시점을 함께 설계해야 한다. 추론 state의 detach는 유지한다.

## 8. 실제 파일 데이터 연결

```text
DATA/
  train/0001.npz, 0002.npz, ...
  val/0001.npz, 0002.npz, ...
```

각 npz에 다음 key를 저장한다. Python object array 없이 숫자 배열로 저장한다.

```python
np.savez(
    "DATA/train/0001.npz",
    images=images,                       # [Ncam,3,Himg,Wimg], float[0,1] 또는 uint8
    camera_valid=camera_valid,           # 선택: [Ncam] bool. 누락이면 모두 유효
    previous_images=previous_images,     # 선택: 시간 경로를 쓰면 pose와 함께 저장
    previous_camera_valid=prev_valid,    # 선택: 현재 시점 mask와 별도로 정의
    intrinsics=K,                        # [Ncam,3,3]
    ego_to_camera=T,                     # [Ncam,4,4]
    current_to_previous=relative_pose,   # [4,4], 선택: previous_images와 한 쌍
    target=occupancy,                    # [1,Hbev,Wbev], float0/1
)
```

```bash
python -m src.bevformer_toy --data-root DATA --grid 24 --epochs 20
```

RGB로 변환할 때 BGR 배열을 그대로 넣지 않는다. 라벨은 BEV 행·열 방향과 범위를 똑같이 맞춘다. train/val은 연속 프레임을 무작위 섞기보다 장면·주행 구간 단위로 나누는 것이 실제 일반화 평가에 적합하다.

## 9. 조건이 조금 바뀌면 함께 고칠 부분

| 변경 | 함께 고칠 것 |
|---|---|
| 카메라 3→8대 | images/K/T의 Ncam과 카메라 순서. 코드의 공간 집계는 Ncam을 자동 사용 |
| 카메라 미수신 | `camera_valid`, 과거는 별도 `previous_camera_valid`. 현재 mask를 과거에 재사용하지 않음 |
| BEV 12×12→24×24 | config, query 개수, target, 과거 BEV. 기존 query checkpoint는 그대로 호환되지 않음 |
| BEV 범위 변경 | 셀 중심·투영·warp 정규화·target 생성 모두 같은 config |
| 높이 수 변경 | `heights`, offset Linear 출력 수. 단순 reshape 변경으로 해결되지 않음 |
| sample 수 변경 | `samples`, offset 출력·후보 축·base offsets |
| 이미지 크기 변경 | 입력 영상과 K를 함께 변환. 픽셀 중심 resize라면 `cx'=(cx+.5)*sx-.5`, fx'=fx*sx 등 |
| 이미지 crop/letterbox | crop offset/padding을 K 또는 uv 변환에 반영 |
| backbone stride 변경 | 이미지와 feature의 공간 범위·중심 offset 계약 확인 |
| 이진→다중 클래스 | head 채널 C, target long[B,H,W], CE, argmax·class별 IoU |
| 현재/과거 카메라 구성이 다름 | 각각의 K/T를 별도 전달하도록 forward_batch 변경 |
| 단순 평균→attention | 후보 축, mask, 전부 무효인 행, gradient 테스트 유지 |
| 과거가 없는 프레임 | previous_bev=None, stream state 초기화 |

## 10. 오류 수정 점검표

| 증상 | 흔한 원인 | 확인·수정 |
|---|---|---|
| BEV가 좌우/상하로 뒤집힘 | u/v와 row/col 또는 ego 축 혼동 | 투영되는 4개 기준점을 직접 확인 |
| 영상 중심도 제대로 맞지 않음 | K를 resize 전 값으로 사용 | 이미지 변환과 K를 함께 적용 |
| 거의 모든 점이 무효 | extrinsic 방향·z축 부호 오류 | 알려진 앞쪽 점의 camera z 확인 |
| 경계가 한 셀씩 어긋남 | 셀 모서리를 중심으로 사용, align_corners 혼용 | +0.5와 분모 규약 확인 |
| 과거를 쓰면 이동이 두 배로 보임 | relative pose 방향 반대 | 현재 x=0→이전 x=+dx 테스트 |
| attention이 NaN | 전부 차단된 행에 일반 softmax | 0 weight 처리를 명시 |
| 카메라 수 증가 후 오류 | Ncam을 head 채널과 혼동·하드코딩 | batch/camera를 펼쳤다가 정확히 복원 |
| 배치마다 장면이 섞임 | shuffle된 직전 batch state를 재사용 | 샘플별 paired history 또는 scene ID 관리 |
| 학습 loss가 비정상적으로 낮음 | target/사후 정보가 이미지 특징에 포함 | 렌더링·라벨 경로 분리 확인 |
| 실제 inference만 실패 | eval/no_grad 누락, 같은 장면이 아닌 state | 추론 함수를 재로딩된 모델로 실행 |

## 11. 원 논문과 이 구현의 경계

| 부분 | 실제 구현 | 이 예제에서 제외/축소 |
|---|---|---|
| 공간 query | 학습 BEV query, 높이별 3D 참조점, 카메라 투영 | 대형 백본·FPN |
| 공간 sampling | 학습 offset, bilinear sampling, invalid mask | 단일 scale/head, content-based attention weight 변형 |
| 시간 | SE(2) warp, history mask, gate 또는 같은 셀 두 후보 attention | 원본 deformable temporal attention·속도 head |
| 출력 | 지면 occupancy logits와 BCE+Dice | 3D bounding boxes, nuScenes 평가 |
| 데이터 | 원근 카메라로 독립 렌더링된 2시점 세계 장면 | 실제 센서 캘리브레이션·동적 가림·왜곡 |

## 12. 실행 확인

CPU PyTorch 2.5.1, 1 thread, seed 7에서 기본 8 epoch를 실행했다.

- 검증 loss: **1.0409 → 0.1349**.
- 합성 지면 점유 Dice: **0.735 → 0.946**.
- 저장·재로딩 logits 일치. 출력 `[2,1,12,12]`.
- **13개 테스트 통과**. 투영·behind-camera·픽셀 중심·all-invalid·warp 부호·NaN 마스크·카메라 미수신·gradient·파일 입력·저장/복원을 포함한다.

이 수치는 작은 합성 과제의 작동 확인이다. 카메라 BEV 인식이나 실제 주행에서의 성능을 주장하는 근거가 아니다.
