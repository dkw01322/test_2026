# 120분 · 2문제 실전 연습

아래는 **자체 제작 연습 세트**다. 실제 기출 복원이나 출제 예측이 아니다. 한 문제당 50분, 전체 확인 20분을 기본으로 잡는다. 데이터 생성 코드는 제공받았다고 가정하며, 큰 사전학습 모델을 새로 학습하는 시간을 포함하지 않는다.

## 공통 완료 기준

문제마다 다음을 확인한다: 데이터 한 배치 → forward → 유한한 loss → backward → 짧은 학습 → eval 추론 → 저장/복원. 시간 안에 높은 정확도를 얻는 것과 코드 규약을 완성하는 것은 다른 평가 항목이다. 합성 검증 성능은 디버깅 보조 지표로만 쓴다.

자체 배점 예시: 입력·정답 규약 20, 핵심 연산 30, 손실 20, 학습·추론 완결성 20, 예외·설명 10. 실제 업체 채점표가 아니다.

## 세트 1 — 실제 경험과 가장 가까운 연습

**문제 A: YOLO v1 오류 수정.** 입력 RGB 배열은 NHWC uint8, 라벨은 이미지마다 길이가 다른 `[M,5] class,cx,cy,w,h`다. grid=4, predictors=2, classes=3으로 tiny detector를 학습한다. 출력 축, 라벨 indexing, 마지막 batch, 좌표 decode, object mask, confidence target, 모델 평가 상태, 저장 대상에 잘못이 있다고 가정한다. 단순 숫자 변경으로 통과시키지 말고 각 경계의 의미를 적으며 수정한다.

**문제 B: 작은 CLIP 작성.** 색 4개×모양 4개의 이미지와 캡션에서 tokenizer, 두 encoder, forward NxN logits, 대조손실, eval 모델을 반환하는 train_model, 텍스트 classifier를 작성한다. 같은 캡션이 여러 번 있을 때 손실 정책을 설명한다.

<details><summary>참고 코드와 확인점</summary>

[YOLO](../src/yolo_v1.py), [CLIP](../src/clip_scratch.py), [오류 연습](../practice/core_drills.py). 먼저 `yolo_axes`, `yolo_coordinates`, `clip_pairing`, `clip_last_batch`를 풀어 본다. C를 5로 바꿔도 head/target/loss/decode가 같은 설정을 사용하는지 확인한다.

</details>

## 세트 2 — 분류와 분할의 출력 차이

**문제 A: ViT 분류.** 32×32 이미지용 모델을 만들고, 추론에서는 48×48 입력을 허용한다. patch embedding, CLS, 위치 보간, Transformer, 분류 head를 구현한다. patch mean pooling으로 바꾸는 요구에 대응한다.

**문제 B: Swin 분할.** 세 클래스 mask를 예측한다. 이진 분할용 제공 코드를 수정하여 output C=3, long mask, CE·Dice, ignore_index=255를 처리한다. 홀수 입력 크기와 mask resize도 점검한다.

<details><summary>참고 코드와 확인점</summary>

[ViT](../src/vit.py), [Swin-Unet](../src/swin_unet.py), [변형 함수·3클래스 전체 demo](../practice/core_drills.py). `python -m practice.core_drills --demo multiclass --steps 30`. 클래스 수만 바꾸고 BCE/float target을 남겨 두면 안 된다. 위치 보간에서 CLS를 공간 격자에 섞지 않는다.

</details>

## 세트 3 — 가변 길이와 무효 값

**문제 A: PointNet.** 점 수가 서로 다른 점군으로 분류·점별 분할을 학습한다. 패딩 위치의 좌표에는 NaN을 넣어도 유효 점 결과가 바뀌지 않아야 한다. 유효 점 정규화, 공유 MLP, masked max, global/local 결합을 작성한다.

**문제 B: 깊이 예측.** RGB와 깊이 NPY를 받아 작은 decoder를 학습한다. 무효 깊이, 상수 깊이 영상, 유효 픽셀이 하나도 없는 영상을 처리한다. metric L1과 relative depth loss의 차이를 설명한다.

<details><summary>참고 코드와 확인점</summary>

[PointNet](../src/pointnet.py), [Depth](../src/depth_anything_toy.py). padding을 곱하기만 해서 NaN을 제거할 수는 없다. max pooling 이전에 무효 값을 제거하고, 손실은 유효 항목 수로 나눈다. PointNet 분할은 순열 불변이 아니라 점별 출력도 함께 바뀌는 순열 등변이다.

</details>

## 세트 4 — 카메라 기하와 attention 축

**문제 A: 작은 BEV.** 세 카메라의 특징, intrinsics, ego-to-camera가 주어진다. BEV reference points를 투영하고, bilinear sampling과 유효 집계 후 점유 mask를 예측한다. 뒤쪽 점과 화면 밖 점은 제외한다. 여유가 있으면 이전 BEV를 현재 좌표로 정렬한다.

**문제 B: VGGT 방식 교대 attention.** `[N,V,T,D]` 토큰에 view 내부와 view 사이 attention을 교대로 적용한다. 깊이·카메라·점맵 head를 붙이고 같은 좌표계에서 손실을 계산한다. 한 view가 padding인 경우를 처리한다.

<details><summary>참고 코드와 확인점</summary>

[BEV](../src/bevformer_toy.py), [VGGT](../src/vggt_toy.py). BEV는 ego→camera, 시간 warp는 current→previous의 샘플링 방향을 사용한다. VGGT의 global attention은 scene 안의 V×T를 합치며 N을 토큰에 섞지 않는다. 깊이 역투영은 camera Z와 광선 거리의 차이를 확인한다.

</details>

## 세트 5 — 제공된 백본 사이 연결부

**문제 A: visual token 처리.** 제공 vision backbone이 가변 H×W 토큰을 낸다. 인접 2×2를 병합해 LLM 차원으로 투영하고 text의 image placeholder 위치에 삽입한다. placeholder 개수가 다르면 명확한 오류를 낸다.

**문제 B: 답변 학습.** vision/LM은 동결하고 연결부만 학습한다. 이미지·질문·padding을 손실에서 제외하고, 답변/EOS만 학습한다. 생성은 질문만 입력받아 EOS에서 멈춰야 한다.

<details><summary>참고 코드와 확인점</summary>

[VLM 기본](../src/vlm_bridge.py), [추가 연산](../src/vlm_exam_ops.py), [제공 백본 어댑터](../src/provided_backbones.py). frozen LM forward를 no_grad로 감싸지 않는다. LM이 labels를 받아 내부 shift를 하는 경로와 logits만 받아 바깥에서 shift하는 경로를 섞지 않는다.

</details>

## 세트 6 — 시각 토큰 압축과 후보 검색

**문제 A: InternVL 방식 압축 학습.** 고해상도/압축 경로의 teacher/student logits가 주어진다. 답변 토큰 KL을 계산하고 두 압축률의 손실로 router label을 만든다. 본체는 고정한 채 router만 학습하는 단계를 분리한다.

**문제 B: CLIP 검색.** 기존 encoder로 이미지당 후보 문장 top-3를 반환한다. 같은 의미의 후보 여러 개와 prompt ensemble을 처리한다. NxN 학습 배치와 NxK 검색 후보를 구별한다.

<details><summary>참고 코드와 확인점</summary>

[압축 손실·router](../src/vlm_exam_ops.py), [실행 예제](../examples/vlm_variants.py), [검색 함수](../practice/core_drills.py). teacher||student KL의 방향, temperature, 유효 토큰 분모를 점검한다. router target은 본체와 같이 역전파하는 값이 아니다.

</details>

## 세트 7 — 같은 모델, 다른 라벨 규약

**문제 A: YOLO 라벨 어댑터.** 기존 normalized cxcywh 대신 원본 픽셀 xyxy가 제공된다. resize/flip 후 일관된 타깃을 만들고 decode를 원본 좌표로 복원한다. 단순 stretch resize와 letterbox의 좌표식 차이를 적는다.

**문제 B: PointNet part segmentation.** 분류 코드만 제공된다. 점별 특징에 전역 특징을 broadcast해 결합하고 클래스 head 대신 점별 head를 작성한다. 점 순서 변경 시 정답도 함께 바뀌어야 한다.

<details><summary>참고 코드와 확인점</summary>

[YOLO 인코딩/디코딩](../src/yolo_v1.py), [resize·letterbox·crop·박스 역변환](../src/image_geometry.py), [paired flip](../practice/core_drills.py), [PointNet](../src/pointnet.py). stretch에서 정규화 좌표 유지와 letterbox의 padding/scale 역변환은 다른 절차다. 기본 YOLO Dataset은 stretch resize를 사용하고, letterbox 부품은 image_geometry.py에 제공한다. 모델 입력/출력 경계에 올바르게 연결하는 것이 이 문제의 변형 과제다.

</details>

## 세트 8 — 교사·학생과 기하 손실

**문제 A: Depth pseudo label.** teacher는 깨끗한 영상을 보고, student는 강한 색상 증강 또는 CutMix 영상을 본다. pseudo target을 올바르게 만들고 teacher의 경사가 생기지 않게 한다. 상대 깊이의 정규화를 서로 다른 CutMix 영역에 무심코 같이 적용하지 않는다.

**문제 B: 기하·confidence 손실.** depth와 K로 점을 복원하고 기준 카메라 좌표로 바꾼다. confidence가 작은 값으로 도망가 손실을 회피하지 않도록 벌점을 넣는다. 재투영 loss만으로 모든 예측이 유효하게 학습된다고 가정하지 않는다.

<details><summary>참고 코드와 확인점</summary>

[Depth](../src/depth_anything_toy.py), [VGGT](../src/vggt_toy.py). 원 V1 median 정규화와 일반적인 LS 정렬은 별도 함수다. point/depth/translation은 같은 scene scale을 사용하며 K와 회전은 그 scale로 나누지 않는다.

</details>

## 연습 방법

첫 회에는 정답 구현과 주석을 보며 동작을 확인한다. 두 번째에는 함수명·입출력 표만 보고 다시 작성한다. 세 번째에는 C, H/W, batch, token 수, mask 조건 중 두 가지를 바꿔 테스트한다. 마지막에는 `--mode broken`의 traceback에서 처음 틀어진 경계를 찾는다.

실전에서 문제 조건이 예제와 다르면 예제를 억지로 맞추지 않는다. 제공된 API·반환값·전처리·라벨 정의를 먼저 적고 [변경 대응표](practice_adaptation.md)를 따라 필요한 경계를 수정한다.
