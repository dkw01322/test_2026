# YOLO · CLIP · ViT · Swin: 구현과 오류 수정 실전편

2시간에 2문제라면 한 문제에서 대규모 논문 실험을 재현하기보다는 **주어진 계약을 지키는 작은 모델의 완성**이나 **여러 오류의 수정**을 연습하는 편이 맞다. 아래 시간과 유형은 준비용 제안이며 실제 출제를 확정하는 정보는 아니다.

실행 가능한 정답은 [core_drills.py](../practice/core_drills.py)의 `fix_*` 함수다. `bug_*` 함수는 일부러 틀렸으므로 제출 코드에 복사하지 않는다. 전체 학습 프로젝트는 기존 `src/`에 있고, 이 문서는 조건이 조금 달라졌을 때 수정할 지점을 연결한다.

## 1. 8개 오류를 직접 재현하고 고치기

저장소 루트에서 실행한다.

```bash
python -m practice.core_drills --list
# 오류의 원래 traceback 또는 값 불일치를 직접 확인한다. 종료 코드 1은 의도된 결과다.
python -m practice.core_drills --case yolo_axes --mode broken
# 정답으로 같은 계약을 확인한다.
python -m practice.core_drills --case yolo_axes --mode fixed
# 모든 오답이 검출되고 모든 정답이 통과하는지 확인한다. 정상 종료 코드 0.
python -m practice.core_drills --case all --mode all
```

| case | 겉으로 보이는 현상 | 실제 원인 | 정답 함수가 지키는 계약 |
|---|---|---|---|
| `yolo_axes` | `[64,4,4,2,5]` reshape 오류, 입력 13,312개 | NCHW의 마지막 W축을 박스 채널로 착각 | 채널을 마지막으로 옮긴 뒤 5B개만 분리 |
| `yolo_coordinates` | 학습은 되는데 박스가 한쪽에 몰림 | 셀 내부 xy를 이미지 전체 xy로 사용 | `(cell_x+col)/S`, `(cell_y+row)/S` |
| `clip_pairing` | 정답 데이터인데 loss가 높고 대응 관계를 못 배움 | 캡션만 shuffle, 여전히 diagonal target 사용 | 이미지·캡션에 같은 순열 적용 |
| `clip_last_batch` | 마지막 batch에서 CE의 batch mismatch | 설정 batch_size로 `arange` 생성 | 현재 logits의 N으로 정답 생성 |
| `vit_patch_order` | shape는 맞는데 패치 안에 다른 위치가 섞임 | 공간·채널 의미 없이 reshape | 패치 격자 축과 패치 내부 축을 먼저 분리 |
| `vit_position` | 입력 해상도 변경 시 position 길이 불일치 | CLS를 이미지 격자에 섞거나 grid를 정사각형으로 추측 | CLS 보존, patch position만 원 grid에서 2D 보간 |
| `swin_shift_mask` | 실행 오류는 없지만 반대쪽 경계 정보가 섞임 | roll의 cyclic wrap을 실제 인접성으로 허용 | wrap 차단 + 정상 창 간 연결 유지 |
| `swin_mask_resize` | 원래 없던 class ID가 생기거나 경계가 틀림 | 클래스 ID를 bilinear 보간 후 정수화 | 범주형 mask는 nearest 보간 |

숫자만 바꾸어 예외를 없애는 것으로 끝내지 않는다. `vit_patch_order`, `swin_shift_mask`처럼 **shape·dtype이 맞아도 의미가 틀린 오류**는 작은 입력에 대한 알려진 결과를 비교해야 한다. 검증기는 정답 코드를 그대로 호출해 비교하지 않고 `unfold`, 알려진 좌표, 경계 거리 같은 독립적인 기준을 사용한다.

### 실제 YOLO 오류의 조건부 재현

`[64,13,4,4]`에서 13이 채널이고 `B=2,C=3`이라고 가정하면, `[..., :10]`은 W=4를 잘라 아무것도 줄이지 않는다. 그래서 13,312개가 남는다. 이는 전달받은 오류를 정확히 재현하는 **가능한 조건**이며 실제 클래스 수·원인에 대한 확정은 아니다.

출력 계약은 `NCHW -> NHWC -> boxes/classes 분리`다. 이미 NHWC인 모델에 permute를 다시 적용하면 틀리므로 head 출력을 먼저 확인한다. `reshape`가 통과해도 픽셀 좌표와 정규화 좌표, `xyxy`와 `cxcywh`, 셀 내부와 전체 이미지 기준이 서로 다르면 손실은 잘못된다.

## 2. 조건이 달라져도 가져다 쓸 공통 함수

| 함수 | 입력 → 출력 | 변경 시 주의 |
|---|---|---|
| `pairwise_iou` | xyxy `[A,4]`, `[B,4]` → `[A,B]` | 연속 좌표, `+1` 없음; degenerate/빈 박스 처리 |
| `paired_horizontal_flip` | BCHW, 이미지별 normalized cxcywh 목록 → 함께 반전 | xyxy이면 공식을 바꿔야 함; labels 순서는 그대로 |
| `clip_retrieval` | `[N,D]`, `[M,D]` → cosine top-k 점수·후보 인덱스 | 학습 NxN과 검색 NxM을 구별 |
| `vit_pool_forward` | TinyViT, BCHW, `cls`/`mean` → `[N,K]` | mean에 CLS를 포함하지 않음; pooling 변경 뒤 재학습 고려 |
| `configure_vit_head_only` | TinyViT → 학습할 파라미터 목록 | frozen backbone은 eval, head만 train 유지 |
| `multiclass_segmentation_loss` | logits `[N,K,H,W]`, long target `[N,H,W]` → CE+Dice | ignore 위치를 양쪽 손실에서 제외; sigmoid/BCE와 혼용 금지 |

### 이진 Swin 분할이 3클래스로 바뀌었을 때

```bash
python -m practice.core_drills --demo multiclass --steps 30
```

이 명령은 **합성 데이터 생성 → 3채널 Swin-Unet → CE+Dice → 검증 → 최선 상태 저장 → 복원 → argmax 예측**까지 수행한다. 데이터·학습 코드는 `run_multiclass_demo`를 그대로 읽고 바꿀 수 있다. 배경·빨간 영역·파란 영역의 3클래스이며 자연영상 성능을 확인하는 실험은 아니다.

핵심 변경은 다음 다섯 곳을 함께 맞추는 것이다.

1. 모델 `out_channels=K`.
2. 정답은 one-hot float이 아닌 long `[N,H,W]` class ID.
3. 모델은 raw logits 반환. CE에 softmax한 확률을 다시 넣지 않음.
4. 다중 클래스 Dice는 softmax와 one-hot target으로 정의. `ignore_index`를 CE와 Dice 양쪽에서 제외.
5. 추론은 채널축 `argmax(1)`. 이진 sigmoid의 0.5 threshold를 그대로 사용하지 않음.

클래스별 Dice를 배치 전체에서 모을지, 이미지별로 계산 후 평균할지, 배경을 포함할지에 따라 수치가 달라진다. 이 구현은 배치·공간 전체에서 클래스별 Dice를 계산하고 배경을 포함한 K개를 평균한다. 요구사항이 다르면 reduction까지 바꾼다.

## 3. 50분 과제 A — YOLO v1 코드 8곳 수정

**상황:** RGB uint8 NHWC 이미지, 이미지별 객체 개수가 다른 normalized cxcywh·class ID, grid S=4, predictor B=2가 주어진다. 클래스 수는 설정값으로 받는다. 최종 모델은 `[N,S,S,5B+C]`를 출력한다.

**완료 조건:** 1 epoch가 돌고, 마지막 작은 batch·빈 객체 이미지에서도 유한한 loss가 나오며, 저장된 모델로 box/score/class를 얻는다.

점검할 오류 여덟 가지:

1. NHWC를 NCHW로 바꾸지 않고 Conv에 입력.
2. uint8을 float로 바꾸지 않거나 float [0,1]을 다시 /255.
3. head `5B+C`가 class 수 변경과 불일치.
4. NCHW head에서 마지막 축을 class/box 축으로 오해.
5. configured batch_size를 reshape에 고정.
6. 이미지와 라벨을 서로 다른 인덱스로 섞음.
7. 전체 이미지 xy와 셀 내부 xy를 같은 값으로 비교.
8. 물체 없는 셀에도 좌표·클래스 손실을 적용하거나 confidence 마스크를 반대로 설정.

**참고 정답:** [yolo_v1.py](../src/yolo_v1.py), [오류 설명](yolo_debug.md). 축·좌표 오류는 위 실습으로 따로 재현한다.

**채점 연습 기준:** 데이터 계약 20점, head/target 일치 25점, 책임 박스·손실 25점, 학습·저장 15점, decode/NMS·예외 사례 15점. 제안한 기준이며 실제 배점은 아니다.

## 4. 50분 과제 B — CLIP 색·형태 분류를 처음부터 완성

**상황:** 4색×4형태의 이미지와 문자열 캡션을 제공한다. `Tokenizer`, `ContrastiveModel`, `train_model`, `build_classifier` 네 인터페이스가 요구된다. 기본 문제는 같은 인덱스가 올바른 이미지·캡션 쌍이다.

**완료 조건:** 이미지·텍스트 임베딩의 차원이 같고, 두 방향의 대조손실로 학습한 eval 모델을 반환하며, 후보 문장으로 분류기를 만들어 분류한다.

| 요구가 달라진 경우 | 수정할 곳 |
|---|---|
| 색상만 분류 | categories와 정답 label mapping을 색상 기준으로 변경 |
| 형태만 분류 | 형태의 후보 설명과 학습에 등장한 어휘 확인 |
| 후보 K개, 입력 N개 | inference logits는 NxK; NxN loss를 강제로 적용하지 않음 |
| 같은 캡션이 반복 | `contrastive_loss(logits, group_ids)` 다중 양성 옵션 |
| 문장 길이가 달라짐 | PAD mask의 분자·분모, truncation 후 EOS 유지 |
| prompt ensemble | 템플릿별 정규화→클래스별 평균→다시 정규화 |
| “제로샷”이 미학습 조합을 의미 | 일부 색·형태 조합을 훈련에서 제외한 평가를 별도로 구성 |

**참고 정답:** [clip_scratch.py](../src/clip_scratch.py), [CLIP 가이드](clip_guide.md). 원형 CLIP의 텍스트 Transformer/EOT와 이 코드의 단어 평균 인코더는 다르다. 시험 요구가 순서를 포함하는 문장 이해라면 평균 인코더의 한계도 설명하고 Transformer/RNN 등으로 변경해야 한다.

**채점 연습 기준:** tokenizer·전처리 20점, 인코더 20점, 짝·양방향 loss 25점, 학습·eval 반환 20점, 후보 텍스트 분류 15점.

## 5. 50분 과제 C — ViT 분류와 해상도 변경

**상황:** 32×32로 학습하되 40×28도 추론해야 한다. patch size는 4로 고정하며, 분류 클래스 수는 인자로 받는다. 처음에는 CLS pooling, 추가 요구에서는 patch mean pooling 또는 head-only 미세조정을 수행한다.

**완료 조건:** 패치 순서가 일관되고, CLS를 별도로 둔 위치 보간이 되며, 모델이 `[N,K]` raw logits를 반환한다.

| 변경 요소 | 함께 확인할 부분 |
|---|---|
| H/W만 변경 | 새 grid, patch position 2D 보간, CLS 보존 |
| patch size 변경 | Conv kernel/stride, pretrained patch weight 호환성, base grid |
| embedding dim 변경 | attention head 수로 나누어지는지, QKV·MLP·norm·head 차원 |
| 클래스 수 변경 | 분류 head와 label mapping |
| CLS→mean | CLS 제외, pooling 정책, 저장 config, 필요 재학습 |
| 백본 동결 | requires_grad, optimizer 대상, frozen Dropout의 eval 유지 |

**참고 정답:** [vit.py](../src/vit.py), 이 파일의 `fix_vit_patch_order`, `fix_vit_position`, `vit_pool_forward`. Transformer 블록은 입력 residual을 보존하는지, attention의 `batch_first` 규약과 맞는지도 확인한다.

**채점 연습 기준:** 패치와 위치 30점, Transformer 25점, 분류·loss 15점, 해상도 변경 15점, 학습·복원 15점.

## 6. 50분 과제 D — Swin-Unet 분할 오류 수정 또는 다중 클래스 변경

**상황:** 원래 이진 분할 코드에 shifted window가 추가되고 입력이 홀수 크기일 수 있다. 또는 목표가 K개 클래스이며 ignore=255인 픽셀이 존재한다.

**완료 조건:** 원본 H/W로 출력하고, cyclic wrap·padding을 올바르게 차단하며, 정답 라벨과 loss·추론 규약을 일치시킨다.

순서: window partition/reverse → shift mask → merging/expanding의 공간·채널 변화 → skip 정렬 → 출력 crop → loss.

단순히 모든 attention을 허용하면 원래 반대편 경계가 섞인다. 반대로 모든 창 간 연결을 차단하면 shifted window의 목적을 잃는다. `swin_shift_mask`의 검증은 두 가지를 모두 확인한다. padding mask와 cyclic shift 경계 마스크도 서로 다른 목적이다.

**참고 정답:** [swin_unet.py](../src/swin_unet.py), `multiclass_segmentation_loss`, `run_multiclass_demo`. 기존 `swin_unet.fit`은 이진 loss를 호출하므로 `out_channels`만 K로 바꾸면 안 된다. 다중 클래스 예제의 학습 루프처럼 loss·target까지 함께 바꾼다.

**채점 연습 기준:** 창·shift·padding 30점, 계층화·복원 25점, paired 전처리 15점, loss·추론 20점, 저장·재실행 10점.

## 7. 공통 제출 전 점검

- 한 샘플→한 배치→forward→loss→backward를 먼저 연결한다.
- 클래스 수, grid, patch size, feature dim을 한 설정에서 관리한다.
- 마지막 작은 batch를 버리는 임시 수정은 문제 요구를 확인한 뒤 선택한다. 데이터 손실을 숨기지 않는다.
- 타깃을 그림이나 작은 숫자 예제로 직접 확인한다. 손실 감소만으로 의미가 맞다고 판단하지 않는다.
- 평가용 `eval()`과 자동미분을 끄는 `no_grad()`를 구별한다.
- checkpoint에 모델 구조, class 순서, tokenizer, 전처리 규약을 함께 보존한다.

## 근거와 범위

논문 핵심은 [YOLO v1](https://arxiv.org/abs/1506.02640), [CLIP](https://arxiv.org/abs/2103.00020), [ViT](https://arxiv.org/abs/2010.11929), [Swin-Unet](https://arxiv.org/abs/2105.05537)을 기준으로 한다. 오류 사례·토이 데이터·50분 과제·배점은 학습을 위해 새로 만든 것이다. 출처별 원본 구조와 여기의 축소 모델 차이는 각 모델 문서에 명시했다.
