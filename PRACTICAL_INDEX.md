# 3교시 구현 범위 지도 — 논문 10편, 실습 요소 50개

**전제: 120분에 2문제.** 사용자가 실제로 본 형식은 YOLO 코드의 여러 오류 수정과 작은 CLIP을 처음부터 학습까지 구현하는 것이었다. 아래 항목은 이 형식에 맞춰 논문을 작은 구현 단위로 나눈 준비 범위다. 다음 시험의 출제 확률이나 공식 출제 목록은 아니다.

모르는 미래 문제를 문자 그대로 모두 나열할 수는 없다. 이 자료는 제시된 **10편 전부**에 대해 데이터 처리·핵심 연산·작은 모델·손실·학습/추론·오류 수정을 폭넓게 다룬다. 아래 50개는 각각 독립된 대형 프로젝트가 아니라, 한 문제에 2~5개씩 묶일 수 있는 실습 요소다.

## 코드의 세 가지 수준

- **완성 토이**: 데이터 생성/로딩 → 모델 → 손실 → 학습/검증 → 저장/복원 → 추론까지 실행된다.
- **연산 부품**: 원 논문 전체 대신 특정 연산과 테스트를 제공한다. 다른 코드의 빈칸에 넣는 연습에 적합하다.
- **오류 수정**: 틀린 코드와 수정 코드, 오류를 드러내는 검사 조건을 함께 제공한다.

기본 가중치·데이터 다운로드는 없다. CPU에서 실행할 수 있는 크기로 줄였다. 실제 논문의 성능이나 대규모 학습 레시피를 재현한다는 뜻은 아니다.

## 1. YOLO v1 — [코드](src/yolo_v1.py) · [해설](docs/yolo_debug.md)

| ID | 구현할 수 있는 요소 | 수정·채점에서 중요한 계약 | 제공 수준 |
|---|---|---|---|
| Y1 | RGB 입력, 가변 객체 수 collate | NHWC/NCHW, uint8/float, 이미지와 라벨 동시 인덱싱 | 완성 토이 |
| Y2 | normalized cxcywh → 셀 타깃 | x=열/y=행, 셀 내부 xy와 전체 이미지 wh 구별, 셀 충돌 정책 | 완성 토이 |
| Y3 | tiny CNN와 `S×S×(5B+C)` head | N/S/B/C를 한 곳에서 설정, 채널 순서와 slicing 일치 | 완성 토이+오류 수정 |
| Y4 | IoU 책임 박스·좌표/confidence/class 손실 | 빈 셀 마스크, IoU target detach, sqrt 폭/높이 | 완성 토이 |
| Y5 | box decode, score, 클래스별 NMS | 이미지 좌표 복원, confidence와 클래스 값의 결합 | 완성 토이+오류 수정 |

변형: 클래스 수 3→5, S=4→7, B=2→3, 마지막 배치 64→17, 이미지마다 객체 수 다름. **head·target·loss·decode를 함께 바꾼다.** 원형 v1과 최신 YOLO의 anchor/CIoU/BCE를 무심코 섞지 않는다.

## 2. CLIP — [코드](src/clip_scratch.py) · [해설](docs/clip_guide.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| C1 | 단어 tokenizer, PAD/UNK/BOS/EOS | long[N,L], 어휘 고정, EOS를 남기는 truncation | 완성 토이 |
| C2 | 이미지·텍스트 encoder와 공통 projection | 둘 다 [N,d], PAD를 pooling에서 제외 | 완성 토이 |
| C3 | 정규화 NxN 유사도와 양방향 CE | 정답은 클래스 ID가 아닌 짝의 배치 인덱스 | 완성 토이+오류 수정 |
| C4 | 반복 캡션을 고려한 multi-positive | 같은 의미/같은 토큰열을 어떻게 정의하는지 명시 | 완성 토이 |
| C5 | 텍스트 분류기·prompt ensemble·검색 top-k | classifier[d,K], 후보 순서, normalize 축, 평가 split | 완성 토이+연산 부품 |

변형: 색만 4종, 형태만 4종, 조합 16종, 새 후보 텍스트, 같은 캡션 반복, 미학습 조합. 검색 함수는 [core_drills.py](practice/core_drills.py)의 `clip_retrieval`을 참고한다.

## 3. ViT — [코드](src/vit.py) · [해설](docs/vit_swin.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| V1 | patchify/Conv patch embedding | 패치 내부 값 순서와 공간 순서, P의 배수 조건 | 완성 토이+오류 수정 |
| V2 | CLS·위치 임베딩·해상도 보간 | CLS 위치는 별도 유지, 공간 위치만 2D 보간 | 완성 토이+오류 수정 |
| V3 | Pre-LN attention·MLP·residual | dim/heads, attention 축, residual 크기 | 완성 토이 |
| V4 | CLS 또는 patch mean 분류 | CLS를 평균에 섞을지 명시, classifier 출력 C | 완성 토이+변형 함수 |
| V5 | head-only 학습과 전체 학습 | 동결 범위, train/eval, optimizer에 새 head 포함 | 완성 토이+변형 함수 |

변형: 입력 32→48, patch 4→8, 클래스 수 변경, CLS 대신 평균, backbone 제공. `practice/core_drills.py`에 pooling/동결 변경 예제가 있다.

## 4. Swin-Unet — [코드](src/swin_unet.py) · [해설](docs/vit_swin.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| S1 | window partition/reverse | BHWC, 윈도우 순서와 역변환 | 완성 토이 |
| S2 | shifted window·상대 위치 bias·mask | roll로 붙은 반대편 차단, padding key/query 처리 | 완성 토이+오류 수정 |
| S3 | patch merging/expanding | 4개 이웃 결합 순서, 채널→공간 재배치 | 완성 토이 |
| S4 | skip decoder와 원본 크기 복원 | concat 채널 수, 입력 padding과 최종 crop | 완성 토이 |
| S5 | 이진/다중 클래스 분할 손실·라벨 변환 | logits/target shape, nearest 라벨 resize, ignore_index | 두 경우 모두 완성 토이 |

변형: 홀수 해상도, window 크기 변경, 이진→3클래스, 특정 라벨 무시. 이진 학습 CLI와 `practice.core_drills --demo multiclass`를 비교하면 head·Dataset·loss·metric을 함께 변경하는 위치가 보인다.

## 5. PointNet — [코드](src/pointnet.py) · [해설](docs/practice_pointnet.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| P1 | 점군 정규화·가변 점 수 collate | 유효 점만 중심/스케일 계산, padding mask | 완성 토이 |
| P2 | 공유 MLP와 masked max | 점 축에 대한 집계, 점 순열 불변성 | 완성 토이 |
| P3 | 입력/특징 T-Net과 직교 벌점 | transform 방향, identity 초기화, 정규화 항 | 완성 토이 |
| P4 | 전역 분류와 점별 분할 | 전역 특징 broadcast와 local 특징 결합 | 완성 토이 |
| P5 | 점/라벨 동시 증강·순열·mIoU | 점 순서 변경 시 라벨도 변경, 무효 점 제외 | 완성 토이 |

변형: N=128→512, 이미지 대신 `.npy/.npz` 점군, 분류만/분할만, 입력 RGB·법선 추가. 입력 채널을 늘리면 좌표 정규화 대상 xyz와 부가 피처를 구별한다. 순열 불변성은 회전 불변성과 다르다.

## 6. BEVFormer — [코드](src/bevformer_toy.py) · [해설](docs/practice_bevformer.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| B1 | BEV grid·높이 reference points | x/y 축, 실제 길이 단위, 셀 중심 좌표 | 완성 토이 |
| B2 | 다중 카메라 투영·유효성 | extrinsic 방향, z>0, 이미지 경계 | 완성 토이 |
| B3 | grid_sample·지역 offset attention·집계 | pixel center, align_corners=False, 모든 카메라 무효인 셀 | 완성 토이 |
| B4 | 이전 BEV의 ego-motion warp·융합 | 현재 출력 셀→이전 입력 좌표의 역방향 샘플링 | 완성 토이 |
| B5 | BEV occupancy 학습·stream state | 첫 프레임, detach, 샘플별 이전 상태를 섞지 않기 | 완성 토이 |

변형: 카메라 3→8, BEV 해상도/범위 변경, camera_valid로 카메라 누락, 첫 프레임, ego pose 변경. 시간 융합은 gate 또는 같은 셀의 두 시간 후보 attention이며 원 temporal attention 전체가 아니다. occupancy head는 3D box 검출 head와 다르다.

## 7. Depth Anything V1 — [코드](src/depth_anything_toy.py) · [해설](docs/practice_depth.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| D1 | 다중 해상도 특징·깊이 decoder | 이미지/깊이 크기, positive 출력, 단위 | 완성 토이 |
| D2 | 유효 깊이 masked L1·gradient loss | NaN/0/invalid 제거, 유효 이웃만 차분 | 완성 토이 |
| D3 | 원문식 median 정규화와 일반 LS scale/shift | 서로 다른 두 방법을 구별, 퇴화·빈 mask 처리 | 연산 부품+학습 |
| D4 | teacher pseudo label·strong augmentation·CutMix | teacher 동결, 기하 변환 정합, 혼합 영역별 상대 정규화 | 완성 토이 |
| D5 | semantic feature consistency | frozen teacher, 특징 크기/정규화, cosine loss | 완성 토이의 선택 항 |

변형: metric depth↔relative disparity, 최대거리 제한, 무효 픽셀, teacher 제공, supervised→pseudo-label. **깊이와 역깊이는 크기 순서와 척도가 다르다.** 원 논문의 affine-invariant 방식과 LS 정렬을 같은 것으로 쓰지 않는다.

## 8. VGGT — [코드](src/vggt_toy.py) · [해설](docs/practice_vggt.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| G1 | view별 patch와 alternating attention | view 내부 vs view 사이 attention의 reshape/마스크 | 완성 토이 |
| G2 | camera/depth/pointmap 다중 head | 출력마다 좌표계·단위·양수 제약 명시 | 완성 토이 |
| G3 | backproject·좌표 변환·기준 카메라 | K 역행렬, camera-to-world 방향, 첫 카메라 기준 | 완성 토이+연산 부품 |
| G4 | confidence·기하 정규화·재투영 손실 | confidence를 0으로 보내는 해 방지, 유효 픽셀, scale gauge | 완성 토이+연산 부품 |
| G5 | query point 특징 샘플·대응점 matching | 픽셀과 특징 grid의 좌표, view별 후보 | 연산 부품 |

변형: 영상 수 2→4, 일부 view padding, 기준 카메라 변경, 알려진 K 제공, pointmap 대신 depth head. 원 VGGT의 tracking head 전체는 아니며 G5는 대응점 연산을 연습하기 위한 축소 부품이다.

## 9. Qwen2.5-VL 관련 VLM — [기본](src/vlm_bridge.py) · [확장](src/vlm_exam_ops.py) · [해설](docs/practice_vlm_variants.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| Q1 | 2×2 공간 병합·가변 이미지/video grid | 토큰 순서·그룹별 mask, 홀수 grid 정책 | 완성 토이+연산 부품 |
| Q2 | visual projector·learned-query resampler | Dv→Dlm, 압축 뒤 새 valid mask | 완성 토이 |
| Q3 | image placeholder 삽입·answer-only labels | placeholder 개수와 이미지 토큰 수, -100 위치 | 연산 부품+완성 VLM |
| Q4 | 시간/높이/너비 RoPE·영상 시간 위치 | 축별 회전 차원, FPS보다 실제 timestamp, 위치 단위 | 연산 부품 |
| Q5 | frozen-backbone bridge·LoRA·답변 생성 | LM을 통한 경사 유지, causal shift 한 번, EOS | 완성 토이 |

Q4는 다축 회전 원리를 명시적으로 구현한 교육용 레이아웃이며 원 Qwen의 가중치·MRoPE 채널 배열과 호환된다고 가정하지 않는다. 실제 완성 VLM을 제공받으면 기존 processor와 image token 경로를 먼저 확인한다.

## 10. InternVL3.5 관련 VLM — [기본](src/internvl_connector.py) · [확장](src/vlm_exam_ops.py) · [해설](docs/practice_vlm_variants.md)

| ID | 구현 요소 | 계약 | 제공 수준 |
|---|---|---|---|
| I1 | aspect-aware tiling·thumbnail·순서 | 이미지마다 타일 수, 행/열 순서, 샘플 소속 | 완성 토이 |
| I2 | 공간→채널 압축·MLP·LM 연결 | 압축률과 토큰 수, 가변 길이 packing | 완성 토이 |
| I3 | ViCO형 teacher/student 응답 KL | teacher detach, valid answer 토큰, temperature 방향 | 부품+축소 학습 |
| I4 | 압축 라우터 target·router-only 학습 | 높은/낮은 압축의 손실 비교, 0 분모, 고정 본체 | 부품+축소 학습 |
| I5 | offline pairwise DPO / GSPO형 sequence loss | chosen/rejected, reference/old policy 동결, sequence ratio·advantage | 연산 부품 |

I3/I4는 압축 일관성·라우터의 학습 흐름을 작은 예제로 구현한다. 원 데이터·전체 레시피 재현은 아니다. **DPO는 원 Cascade RL의 MPO 전체가 아니며**, sequence loss만으로 rollout·보상·온라인 정책 갱신까지 구현한 것도 아니다. DvD는 배포 전략으로 한 시간짜리 텐서 학습 구현 범위와 분리해 설명한다.

## 공통 도구와 추가 범위

- [exam_debugger.py](src/exam_debugger.py): symbolic shape 계약, forward hook, loss/gradient/optimizer 누락 검사.
- [image_geometry.py](src/image_geometry.py): resize/letterbox/crop, 박스 역변환, K의 픽셀 중심 변환.
- [core_drills.py](practice/core_drills.py): 8개 실제 실패 연습, paired flip, IoU, 검색, pooling, 다중 클래스 손실.
- [provided_backbones.py](src/provided_backbones.py): 주어진 비전·언어 백본을 연결하는 HF 스타일 규약.
- [vla_head.py](src/vla_head.py): 앞선 요청을 유지한 추가 자료. 행동 회귀/이산화/horizon/마스크/훈련 정규화. 10편 원 논문 목록의 독립 항목으로 세지는 않았다.

## 먼저 연습할 순서

1. 실제 출제됐던 **Y1~Y5, C1~C5**의 전체 경로와 오류 연습.
2. **V1~V5, S1~S5, P1~P5, D1~D3**의 기본 모델·손실.
3. 주어진 backbone을 연결하는 **Q2/Q3/Q5, I1/I2**.
4. 좌표계·마스크를 집중적으로 다루는 **B1~B5, G1~G4**.
5. paper-specific 부품인 **D4/D5, Q4, I3~I5**.

이 순서는 공부 비용과 실제 경험을 반영한 권장 순서다. 출제 확률을 수치화한 예측은 아니다. 연습 문제 조합은 [120분 실전 연습](docs/practice_120min.md), 수정 지점은 [변경 대응표](docs/practice_adaptation.md)를 참고한다.
