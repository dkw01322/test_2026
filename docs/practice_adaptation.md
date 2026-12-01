# 현장에서 조건이 바뀌었을 때

정답 코드를 통째로 암기하기보다 **어떤 값이 어디까지 전파되는지**를 찾는다. 아래 표의 변경이 생기면 오른쪽 항목을 함께 점검한다. 각 파일의 docstring에는 함수별 입력·출력과 생략 범위를 적었다.

## 1. 출력을 먼저 정한다

| 과제 | 모델 출력 | 정답 | 일반적 loss |
|---|---|---|---|
| 단일 클래스 분류 | float[N,C] logits | long[N] | CE |
| 다중 라벨 분류 | float[N,C] logits | float[N,C] 0/1 | BCEWithLogits |
| 이진 분할 | float[N,1,H,W] logits | float[N,1,H,W] 0/1 | BCEWithLogits + soft Dice |
| 다중 클래스 분할 | float[N,C,H,W] logits | long[N,H,W] | CE + 선택적 class Dice |
| YOLO v1 | float[N,S,S,5B+C] | 셀 box/object/class 구조 | v1 좌표/conf/class SSE |
| CLIP 학습 | float[N,N] 유사도 logits | long[N] 짝 인덱스 또는 양성 집합 | 양방향 contrastive CE |
| 점별 분할 | float[N,P,K] 또는 [N,K,P] | long[N,P], valid[N,P] | class 축에 맞춘 CE |
| 깊이 | float[N,1,H,W] | depth/disparity + valid | masked/relative depth loss |
| VLM 답변 | float[N,T,Vocab] logits | long[N,T], 무시 위치=-100 | 한 번 shift한 causal CE |
| VLA 연속 행동 | float[N,Horizon,A] | 같은 모양 + valid | 유효 원소 MSE/Huber |

이 표의 축 순서는 하나의 규약이다. 제공 코드가 다르게 정의하면 그 규약으로 통일한다. `CrossEntropyLoss`는 일반적으로 클래스 축을 두 번째로 받으므로 [N,P,K]를 그대로 넘기는 실수를 피한다.

## 2. 자주 바뀌는 조건과 수정 범위

| 변경 | 함께 수정할 부분 | 확인할 불변 조건 |
|---|---|---|
| 배치 크기 | reshape N, paired indexing, contrastive target | N=현재 batch의 실제 크기 |
| 입력 H/W | 전처리, patch 수, 위치 임베딩, 좌표 정규화, 출력 crop | 원 영상과 target의 공간 정합 |
| 클래스 수 C | 최종 head, 클래스 mapping, one-hot, loss, decoder | target ID가 [0,C) |
| 이미지 값 범위 | uint8→float, /255, mean/std, pretrained processor | 모델이 기대하는 분포 |
| 박스 표현 | xyxy↔cxcywh, pixel↔normalized, cell-relative | encode와 decode가 같은 규약 |
| 객체·점·토큰 수 | custom collate, padding, valid mask, reduction 분모 | padding이 예측/손실에 기여하지 않음 |
| 특징 차원 D | projector, heads, norm, residual, reshape | residual 양쪽 모양 동일 |
| backbone 교체 | 반환 객체, CLS 포함 여부, grid, dtype/device | 특징이 실제 의미하는 축 유지 |
| transformer heads | D/head divisibility, reshape/transpose | head별 채널이 의도대로 분리 |
| 카메라 수 | calibration batch, camera mask, 집계 축 | 카메라마다 같은 인덱스의 K/E |
| BEV 범위/간격 | grid 셀 중심, ego warp, target raster | 픽셀당 실제 거리 일치 |
| view 수 | view mask, frame/global reshape, 카메라/깊이 대응 | view를 batch와 섞지 않음 |
| 좌표계 | camera↔ego↔world, 기준 카메라, extrinsic 방향 | identity·known translation 테스트 |
| depth↔disparity | target 변환, loss/valid, 시각화 방향 | 가까움/멀어짐 정의 및 단위 |
| 압축률/타일 수 | 새 토큰 수·mask·placeholder 수·position | 삽입 위치 수=실제 시각 토큰 수 |
| 비디오 FPS | timestamp 기반 t position, frame mask | 같은 실제 시간은 같은 위치 기준 |
| LM 어휘 | tokenizer, embedding, lm head, special ID | 평가 중 어휘 크기를 바꾸지 않음 |
| 학습 범위 | requires_grad, eval 유지, optimizer, LoRA | loss→학습 모듈 경사 존재 |
| VLA A/horizon | head, target mask, 정규화/역변환, 좌표·단위 | 행동 표현이 학습/추론에서 동일 |

## 3. 오류를 잡는 순서

### A. 실행부터 막힐 때

1. 가장 먼저 발생한 오류 위치의 **입력과 출력 shape**를 적는다.
2. `numel`이 다른데 reshape로 해결하려 하지 않는다. slice/축/클래스 수부터 본다.
3. `permute`는 축 순서, `reshape`는 원소 묶음, `contiguous`는 메모리 배치다.
4. 이미지 float, class/token long, mask bool인지 확인한다.
5. CPU/GPU, float32/float16이 섞였는지 확인한다.

### B. 실행되지만 학습이 안 될 때

| 관찰 | 우선 검사 |
|---|---|
| loss에 requires_grad=False | `.item()`, `.detach()`, `no_grad`, 전체 동결 |
| loss는 미분되지만 새 head가 안 바뀜 | optimizer를 head 교체 전에 만들었는지 |
| CLIP 학습이 랜덤 수준 | 이미지·캡션 짝을 따로 섞었는지, softmax를 CE 전에 했는지 |
| VLM 연결부 grad=None | 동결 LM forward까지 no_grad로 감쌌는지 |
| 모든 픽셀이 배경 | 라벨 범위·resize, 클래스 불균형, loss mask가 전부 0인지 |
| NaN | 빈 mask 분모, sqrt/log의 입력, NaN×0, softmax의 전부 차단 행 |
| 분할 경계가 틀림 | 이미지와 mask에 다른 기하 변환, mask bilinear resize |
| BEV가 좌우/앞뒤로 뒤집힘 | x/y, row/col, extrinsic/ego warp 방향 |
| VGGT 좌표 오차가 큼 | 같은 원점·축·스케일에서 비교했는지 |
| train만 좋음 | split 누수·과적합, eval 모드, 검증을 증강했는지 |

유효하지 않은 NaN에 `* mask`만 해서는 안 된다. `NaN * 0`도 NaN이다. 연산 전에 `where` 등으로 제외하고 유효 원소 수로 나눈다. loss가 감소했다는 사실만으로 축 순서와 라벨의 의미가 맞다고 보장되지는 않는다.

## 4. 실제 코드에 점검 도구 붙이기

```python
from src.exam_debugger import TensorSpec, check_tensors, trace_shapes, inspect_one_step

check_tensors(
    {"images": images, "mask": mask},
    {"images": TensorSpec(("N",3,"H","W"),(torch.float32,),bounds=(0,1)),
     "mask": TensorSpec(("N",1,"H","W"),(torch.float32,),bounds=(0,1))}
)

with trace_shapes(model) as trace:
    output = model(images)
print(trace)  # 함수형 permute/view는 해당 줄에서 따로 확인한다.

model.train()
report = inspect_one_step(model, lambda: criterion(model(images), target), optimizer)
print(report["gradient"])
print(report["updated_parameters"])
```

`inspect_one_step`에 optimizer를 주면 실제 한 번 갱신한다. optimizer를 생략하면 가중치는 바꾸지 않고 gradient만 검사한다. VLM 등에서 model.train()이 동결 백본의 eval을 유지하도록 구현했는지도 확인한다.

## 5. 마지막 10분의 완료 조건

- 반환 함수 이름/인자/자료형이 채점 규약과 같은가?
- 마지막 작은 배치와 최소 입력에서도 작동하는가?
- 모델이 eval 상태로 반환되는가? 추론에 정답 입력이 들어가지 않는가?
- checkpoint를 새 객체에 읽었을 때 같은 입력 결과가 일치하는가?
- 클래스 순서, tokenizer, 좌표계, 전처리 설정을 함께 복원할 수 있는가?
- 변경한 코드가 이전 예제의 고정 숫자를 아직 참조하지 않는가?

직접 점검할 기본 명령: `python -m src.exam_debugger`.
