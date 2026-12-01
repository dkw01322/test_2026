# VGGT: 여러 영상의 토큰·카메라·깊이·점맵을 연결하는 구현

**추천 연습 단위:** 전체 모델을 암기하기보다 ① frame/global 축 전환, ② 깊이↔점맵↔투영, ③ 기하 손실과 마스크를 각각 40~60분 과제로 연습한다. 이 시간은 연습용 제안이며 출제 여부·배점을 예측한 수치는 아니다.

실행 가능한 완전 코드는 [src/vggt_toy.py](../src/vggt_toy.py), 검증 코드는 [tests/test_vggt.py](../tests/test_vggt.py)다.

## 1. 논문에서 가져온 부분과 축소한 부분

VGGT는 이미지별 attention과 여러 이미지 전체의 attention을 교대로 적용하고, 공통 특징으로 카메라·깊이·점맵 등을 예측한다. 첫 카메라 좌표를 기준으로 정답을 표현하고 점의 평균 거리로 장면 scale을 정규화한다. 원 추적 head는 CoTracker2에 기반한다. 원문: [VGGT 논문 §3](https://arxiv.org/html/2503.11651v1), [공식 저장소](https://github.com/facebookresearch/vggt).

| 요소 | 이 코드에서 실제 구현 | 원본과 다른 점 |
|---|---|---|
| 입력 표현 | Conv patch embedding, 2D 위치 정보, 첫/나머지 camera token | DINOv2 사전학습 특징·register token 없음 |
| 교대 attention | frame self-attention → global self-attention, padding mask | 2개의 작은 블록, 원 모델 규모와 다름 |
| 카메라 | 6D rotation→SO(3), translation, 양수 focal 예측 | 원 quaternion head 대신 6D, principal point는 영상 중심으로 고정 |
| Dense head | patch별 픽셀 Linear 출력으로 depth·XYZ·confidence | 원 DPT 대신 작은 head |
| 좌표와 scale | 첫 카메라 기준 변환, GT 점·깊이·translation의 동일 scale 정규화 | 원본의 전체 전처리·증강·학습 레시피는 아님 |
| 손실 | confidence L1 + log penalty, camera supervision | 원 gradient 항·정교한 loss balancing·추적 학습 없음 |
| 대응 | query feature sampling→correlation→soft-argmax | CoTracker2 및 시간 추적 완제품은 아님 |

**첫 영상에만 다른 camera token을 넣고, 나머지 영상에는 같은 종류의 token을 넣는다.** 이 설계는 기준 시점을 구별하면서 나머지 시점의 임의 순서를 불필요하게 고정하지 않으려는 것이다. 다만 scene의 첫 영상을 바꾸면 정답 좌표계도 바뀌어야 한다.

## 2. 전체 실행

```bash
python -m src.vggt_toy --epochs 8
python -m unittest tests.test_vggt -v
```

기본 데이터는 같은 **3D 텍스처 평면**을 위치가 다른 카메라에서 렌더링한다. RGB 외에 정답 깊이·카메라 정보를 모델 입력으로 넣지 않는다. `PlaneScenes`가 학습/검증 데이터의 seed를 분리하며, 일부 scene의 마지막 view를 패딩으로 만들어 가변 view 마스크도 연습한다.

완료되면 최선 validation loss 상태를 저장·복구하고, 출력 형태와 재로딩 후 일치 여부를 출력한다. 작은 평면과 제한된 카메라 배치에서의 학습 확인이며 자연영상의 일반 3D 복원 성능이 아니다. 단안·다중 뷰의 모호성이 작은 합성 데이터만으로 해결되는 것도 아니다.

## 3. 데이터에서 출력까지의 계약

| 변수 | 형태 | 의미 |
|---|---|---|
| `images` | `[B,V,3,H,W]`, float | B=서로 다른 scene, V=같은 scene의 영상들 |
| `view_valid` | `[B,V]`, bool | True=실제 view. 첫 view는 항상 실제 영상 |
| `patch tokens` | `[B,V,P,D]` | P=(H/patch)×(W/patch). 여기서 P는 픽셀 수가 아님 |
| `camera+patch tokens` | `[B,V,1+P,D]` | camera token을 patch 복원에 섞지 않음 |
| `depth` | `[B,V,H,W]` | 각 카메라의 Z 깊이. scene 기준 scale로 정규화 |
| `points` | `[B,V,H,W,3]` | 모든 view의 점을 첫 카메라 좌표계에 표현 |
| `cameras` | `[B,V,4,4]` | 각 카메라 좌표 → 첫 카메라 좌표 변환 |
| `K` | `[B,V,3,3]` | 해당 영상 크기의 픽셀 단위 intrinsics |
| `valid` | `[B,V,H,W]`, bool | 실제 유효한 기하 정답 픽셀 |

`H/W`는 patch size의 배수로 제한한다. 크기를 바꾸려면 resize 후 K도 함께 바꾸거나, padding 위치와 crop 복원을 명시적으로 추가해야 한다. 이미지의 우측/하단을 pad하는 경우 기존 픽셀 좌표의 K를 임의로 재스케일하지 않는다.

## 4. 구현 과제 A: frame/global attention

```python
# B=scene, V=view, T=토큰, D=채널
frame_input = tokens.reshape(B * V, T, D)
frame_output = frame_attention(frame_input)

# B는 배치에 유지하고 V*T만 하나의 sequence로 합친다.
global_input = frame_output.reshape(B, V * T, D)
global_output = global_attention(global_input)
tokens = global_output.reshape(B, V, T, D)
```

- `frame attention`: 영상 안의 위치 관계를 다룬다. 다른 view를 바꿔도 이 단계만의 첫 view 출력은 변하지 않아야 한다.
- `global attention`: 같은 scene의 여러 view를 서로 참조한다.
- `B*V*T`를 하나의 sequence로 만들면 다른 scene이 서로 정보를 주고받는다. shape만 맞아도 학습 의미는 틀린다.
- mask도 token과 같은 순서로 reshape해야 한다. 패딩 view에 매우 큰 값이나 NaN을 넣어도 유효 view 결과가 변하지 않아야 한다.
- 전체가 padding인 frame은 softmax 분모가 0일 수 있다. `AttentionBlock`은 허용되지 않은 가중치를 0으로 만든 후 안전하게 정규화한다.

**변형 대응:** V가 늘면 global attention의 비용이 커진다. view마다 P가 다른 경우에는 본 코드의 `[V,P]` 직사각 배열을 그대로 쓰지 말고 토큰 패딩·개별 grid 정보·복원 길이를 추가해야 한다.

## 5. 구현 과제 B: 카메라·깊이·점맵

### 깊이에서 카메라 점으로

`p_cam = Z × K^-1 × [u,v,1]`이다. `pixel_grid`에서 u는 열, v는 행이다. depth가 광선의 유클리드 길이라면 K 역투영 광선을 단위벡터로 만들어야 하므로 같은 수식을 그대로 쓸 수 없다.

```python
camera_points = backproject_depth(depth, K)
first_camera_points = transform_points(camera_points, camera_to_first)
```

### 공통 좌표 점에서 영상으로

```python
first_to_camera = torch.linalg.inv(camera_to_first)
uv, visible_region = project_points(points, first_to_camera, K, (H, W))
```

`visible_region`은 카메라 앞쪽이고 영상 범위 안이라는 뜻이다. 다른 물체에 가려졌는지까지 판정하지 않는다. 실제 대응 정답을 만들 때는 해당 위치의 타깃 depth와 투영된 Z도 비교해야 한다.

### 첫 카메라 기준으로 바꾸기

`camera_to_world`가 주어졌다면 `world_to_first @ camera_to_world`로 바꾼다. 첫 카메라 변환은 항등행렬이 된다. 카메라 pose가 world-to-camera인지 camera-to-world인지 확인하지 않고 곱셈 순서를 외우면 가장 많이 틀린다.

### scale 정규화

모든 유효 pointmap 점의 원점으로부터 거리를 평균하여 scene scale을 계산한다. 점·depth·translation을 같은 값으로 나누고 **K와 회전은 그대로** 둔다. 이 관계를 지키면 투영 위치가 유지된다. 정답 정규화에 사용한 scale은 모델의 입력이 아니다.

**변형 대응:** 기준 카메라를 0번에서 q번으로 바꾸면 relative pose, pointmap target, 첫-view 특수 token의 위치를 함께 바꿔야 한다. translation만 바꾸고 pointmap을 그대로 두면 서로 모순된 supervision을 준다.

## 6. 구현 과제 C: 여러 head와 loss

모델은 직접 pointmap을 내는 head와 depth·camera head를 함께 학습한다. 이 두 경로의 점이 항상 동일한 것은 아니다.

- `output['points']`: pointmap head의 직접 출력.
- `output['points_from_depth']`: 예측 depth를 예측 K로 역투영하고 예측 camera transform으로 옮긴 결과.

confidence를 오류에 곱하기만 하면 모델은 confidence를 0으로 내려 오차를 숨길 수 있다. 이 예제에서는 `confidence × error - alpha × log(confidence)`를 사용하고 confidence 범위를 제한한다. 손실이 음수가 되는 경우도 있으므로 “0 이하이면 오류”라고 판단하지 않는다. 목적함수의 정의에 따라 해석한다.

**NaN 마스크 순서도 중요하다.** `abs(pred - target) * valid`는 `NaN × 0`을 없애지 못한다. `where(valid, target, 0)`로 무효 정답을 먼저 제거한 후 오차를 만든다. `confidence_regression`은 무효 confidence도 활성화 이전에 제거한다.

원소 수가 아닌 유효 픽셀 수로 나눈다. 단, 기본 epoch 표시 값은 scene 수로 가중한 batch 평균이므로 view/픽셀 수가 다른 데이터에서 전체 유효 픽셀의 미시적 평균과는 다를 수 있다. 학습 목표 자체의 batch reduction 규약은 일관된다.

## 7. 추적 문제가 작게 나온다면

`match_query_points`는 다음 부품을 완성한다.

1. query `(u,v)`를 `2*(uv+0.5)/[W,H]-1`로 바꾼다.
2. `grid_sample(..., align_corners=False)`로 reference 특징을 읽는다.
3. target의 모든 특징과 정규화 내적을 계산한다.
4. 무효 target 위치를 막고 softmax한다.
5. 좌표의 가중 평균인 soft-argmax를 반환한다.

입력 좌표는 **특징 맵 격자의 픽셀 단위**다. 원 영상의 픽셀을 곧바로 넣지 말고 resize/stride의 중심 정렬 규약을 먼저 적용해야 한다. 가림 처리·다중 단계 refinement·motion model을 가진 완전한 추적기는 아니므로 원 VGGT의 tracking head라고 부르지 않는다.

## 8. 실제 파일을 붙이는 방법

```text
DATA/train/scene_001.npz
DATA/train/scene_002.npz
DATA/val/scene_101.npz
```

NPZ 키: `images[V,3,H,W]`, `depth[V,H,W]`, `K[V,3,3]`, `c2w[V,4,4]`, 선택적 `valid[V,H,W]`. RGB는 float [0,1], depth와 translation은 동일 단위여야 한다. c2w는 각 카메라에서 공통 world로 가는 변환이다.

```bash
python -m src.vggt_toy --data-root DATA --epochs 20
```

`GeometryNPZDataset`가 첫 카메라 좌표 변환과 scale 정규화를 수행한다. 파일마다 V는 달라도 되지만 하나의 배치에서 H/W는 같아야 한다. 다른 해상도는 Dataset에서 먼저 통일하고 K와 depth의 처리 방식을 함께 지정한다.

## 9. 오류 수정 체크표

| 증상 | 흔한 원인 | 수정 기준 |
|---|---|---|
| view를 바꾸면 다른 scene 결과도 바뀜 | global sequence에 B까지 합침 | `[B,V*T,D]` 유지 |
| 점맵이 좌우/상하 뒤바뀜 | u/v와 row/col 혼동 | x=u=열, y=v=행 |
| pose는 맞아 보이는데 투영이 반대 | c2w/w2c 혼동 | 좌표계 이름을 함수 인자에 명시하고 inverse 확인 |
| 이미지 크기를 바꾼 뒤 오차 급증 | K의 focal/principal point 미변환 | resize/crop과 K를 함께 수정 |
| depth만 정규화한 뒤 점맵 불일치 | translation과 XYZ scale 미동기화 | depth·XYZ·translation 동일 scale |
| loss가 NaN | 무효 GT를 오차 계산 뒤 곱셈으로 가림 | where로 빼기 이전에 정리 |
| confidence가 거의 0 | confidence×error만 사용 | 로그 penalty 또는 명시적 confidence supervision |
| padded view가 결과를 오염 | key mask만 틀렸거나 무효 RGB의 NaN 전파 | 입력 정리와 올바른 token mask 병행 |
| 첫 카메라 pose가 떠다님 | 기준 좌표계 고정 누락 | 첫 c2first=I, 모든 정답 같은 기준 |
| matching 좌표가 절반으로 나옴 | 영상 좌표와 특징 좌표 혼용 | 격자 크기·stride·중심 좌표 정의 |
| 회전행렬이 찌그러짐 | 임의 9개 숫자를 그대로 회전으로 사용 | 6D→직교화 또는 정규화 quaternion 등 명시 |
| 직접 점맵과 역투영 점맵이 다름 | 서로 다른 head 예측을 무조건 같다고 가정 | 각 supervision·정합성을 별도로 평가 |

## 10. 확인한 검증

`test_vggt.py`는 투영↔역투영, 기준 카메라·scale, 회전 직교성/det, frame 독립성/global 연결, 패딩 불변성, masked NaN, known descriptor 대응, NPZ 연결, 학습·저장·복원을 검사한다. 단위 테스트의 통과는 자연영상 정확도를 뜻하지 않는다.

CPU(PyTorch 2.5.1) 기본 8 epoch 실행에서 train loss는 **3.1922→0.1318**, validation loss는 **1.6666→0.1142**로 변했고 checkpoint 복원 후 depth가 일치했다. 서로 다른 seed로 만든 평면 데이터에서의 결과이며 실제 VGGT 벤치마크 수치가 아니다. 최종 **9개 테스트가 통과**했다.
