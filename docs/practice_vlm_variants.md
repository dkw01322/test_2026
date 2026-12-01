# Qwen2.5-VL·InternVL3.5: 연결부 주변에서 바뀔 수 있는 실습 요소

이 문서는 기존 [VLM 연결부](vlm_bridge.md)와 [InternVL·VLA](internvl_vla.md)를 확장한다. 두 시간에 두 문제라는 조건에서는 **제공된 백본에 이미지 토큰을 연결하고 정답 손실을 계산하는 작업**을 먼저 연습한다. 다축 위치 인코딩·압축 라우터·선호 손실은 수식이나 모델 일부가 제공된 경우의 추가 대응 범위다. 실제 출제 확률을 확인한 목록은 아니다.

## 1. 파일과 실행 경로

| 파일 | 역할 |
|---|---|
| [vlm_exam_ops.py](../src/vlm_exam_ops.py) | 독립적으로 가져다 쓸 텐서 연산·손실·두 단계 압축 학습 |
| [vlm_variants.py](../examples/vlm_variants.py) | 전처리부터 학습·저장·답변 생성까지 실행하는 예제 |
| [test_vlm_exam_ops.py](../tests/test_vlm_exam_ops.py) | 축 순서, 마스크, 경사 방향, 복원 테스트 |
| [vlm_bridge.py](../src/vlm_bridge.py) | 작은 언어모델, 연결부, causal packing, 답변 생성 |

```bash
python -m examples.vlm_variants --mode layout
python -m examples.vlm_variants --mode compression --steps 150 --router-steps 200
python -m examples.vlm_variants --mode policy
python -m examples.vlm_variants --mode generate --steps 150
python -m examples.vlm_variants --mode all
python -m unittest tests.test_vlm_exam_ops -v
```

외부 모델·데이터 다운로드가 없다. 모델 이름의 원본 성능을 재현하는 실험이 아니라 입력·축·손실·학습 경로를 확인하는 작은 실험이다.

## 2. 원 논문과 예제의 대응

Qwen2.5-VL은 공간·시간 위치를 나누고 비디오 시간 위치를 실제 시각에 연결한다. 여기서는 이를 직접 다룰 수 있게 인접 채널 쌍을 회전하는 작은 다축 RoPE를 구현했다. **원본 checkpoint와 동일한 채널 배치가 아니므로 그대로 가중치를 이식하지 않는다.** [원문](https://arxiv.org/abs/2502.13923)

InternVL3.5-Flash의 ViCO는 고정 참조 모델과 서로 다른 압축률의 응답 분포를 맞추고, 이후 본체를 고정해 라우터를 학습한다. 예제는 이 두 단계의 손실·동결 흐름을 작은 특징 분포 모델로 실행한다. 원 논문의 전체 데이터·sliding-window 통계·실제 시각 토큰 구조를 재현한 것은 아니다. Cascade RL의 offline MPO는 DPO·BCO·LM 손실을 섞고 online 단계는 GSPO를 사용한다. 이 파일은 **DPO와 GSPO형 목적함수의 부품**을 제공하며, MPO·Cascade RL 전체라고 부르지 않는다. [원문](https://arxiv.org/abs/2508.18265)

| 요소 | 구현 상태 | 원본과 다른 점 |
|---|---|---|
| 절대 시각 기반 video 위치 | 실행 코드·테스트 | float 시간 좌표, temporal patch stride 없음 |
| 시간/높이/너비 RoPE | 실행 코드·테스트 | 인접 채널 쌍, 축별 독립 주파수; 원본 MRoPE weight layout 아님 |
| 가변 영상 2×2 병합 | 실행 코드·테스트 | 프레임 축 유지, 홀수 크기 0 패딩 |
| image placeholder 삽입 | 실행 코드·테스트 | placeholder 1개=visual token 1개 계약 |
| 응답 분포 일관성 KL | 실행 코드·학습 | 작은 특징 분류기의 두 token 분포 |
| 압축 라우터 | 두 단계 학습·저장·복원 | 본체 대신 작은 선형 모델, threshold는 훈련 집합 quantile |
| DPO | 손실·optimizer 실행 | 실제 자연어 선호 데이터/BCO/rollout 미포함 |
| GSPO 형태 surrogate | 손실·gradient 실행 | reward→advantage→ratio/clipping 부품; sampling 엔진 미포함 |
| 실제 답변 생성 | 작은 LM 학습·생성·EOS·복원 | 단순 색상 문답, 원 Qwen/InternVL 모델 아님 |

## 3. 실습 A: 비디오/이미지 토큰을 LM 입력에 넣기

**가능한 문제:** 이미지별 해상도와 프레임 수가 다르다. 2×2 패치 병합을 수행하고, 텍스트의 image placeholder에 특징을 넣어 학습 입력과 label을 완성하라.

### 데이터가 이동하는 순서

1. 이미지 한 장은 `[1,H,W,Dv]`, 영상은 `[T,H,W,Dv]`로 통일한다. 여기서 H/W는 픽셀이 아니라 **패치 격자 크기**다.
2. `merge_video_grids`는 프레임마다 2×2 토큰을 연결한다. `D → 4D`, `H·W → ceil(H/2)·ceil(W/2)`이며 T는 그대로다.
3. 샘플마다 결과 길이가 다르므로 가장 긴 길이에 맞춰 패딩하고 bool valid mask를 만든다.
4. `Linear(4Dv,Dlm)`으로 언어모델 차원에 맞춘다.
5. 각 샘플의 유효 시각 토큰만 placeholder에 넣는다. 토큰 수가 다르면 오류를 내어 바로 찾는다.
6. visual/prompt/padding은 label `-100`, answer와 EOS는 실제 token ID로 설정한다.

```python
from src.vlm_exam_ops import merge_video_grids, insert_visual_placeholders

tokens, visual_valid = merge_video_grids(grids, masks)
visual = projector(tokens)                       # [B,Vmax,Dlm]
features = [visual[i,visual_valid[i]] for i in range(len(visual))]
embeddings = language_model.get_input_embeddings()(input_ids)
packed, labels = insert_visual_placeholders(
    input_ids, embeddings, features, image_token_id,
    text_valid, labels=answer_only_labels,
)
# 언어모델이 내부에서 shift한다면 labels를 그대로 전달한다.
# logits만 받아 수동 CE를 계산한다면 causal_answer_loss에서 한 번만 shift한다.
```

`insert_visual_placeholders`는 **길이를 늘리는 함수가 아니다.** 시각 토큰이 16개라면 placeholder도 16개 있어야 한다. 하나의 `<image>`를 16개 토큰으로 확장하라는 문제에서는 기존 `VLMBridge.pack`처럼 샘플별 시퀀스를 새로 조립한다. 두 계약을 섞으면 길이와 label이 어긋난다.

### 조건 변경 시 같이 고칠 부분

| 조건 변경 | 수정할 위치 |
|---|---|
| 패치 크기 변경 | H/W 계산, positional grid, 병합 후 토큰 수, placeholder 수 |
| 한 샘플에 이미지 2개 | 두 이미지의 토큰을 텍스트 등장 순서로 배치; 이미지별 경계를 별도 기록 |
| 홀수 격자 | 오른쪽/아래 패딩과 병합 mask; 마지막 그룹을 무조건 버리지 않음 |
| PAD ID가 0이 아님 | tokenizer와 text_valid 생성. 이 함수는 전달받은 mask를 사용 |
| query resampler로 교체 | 출력 query 수에 맞춰 placeholder 수와 valid mask를 다시 정의 |
| 모든 패치가 가려진 이미지 | 논리적 의미 결정: 입력 거부/빈 이미지 표현/유효 특수 토큰 중 하나를 명시 |

## 4. 실습 B: 프레임 번호가 아니라 실제 시각을 쓰기

`video_position_ids([0,.5,1.0],H,W)`는 각 프레임에 실제 초 값을 반영한다. FPS가 2에서 4로 늘어나도 1초 위치의 시간 좌표는 같다. 단순 `arange(T)`를 사용하면 같은 1초가 서로 다른 위치 ID가 된다.

`multi_axis_rope(q,k,positions,(4,4,4))`의 입력은 `q/k=[B,heads,L,12]`, 위치는 `[B,L,3]`이다. 앞 4채널은 time, 다음 4는 height, 마지막 4는 width에 배정한다. 각 축의 채널 수는 짝수여야 한다. 회전은 벡터 길이를 보존하며, 모든 위치에 같은 오프셋을 더해도 query-key 내적의 상대 위치 관계는 유지된다.

텍스트에는 세 축의 위치를 동일하게 주는 방식을 쓸 수 있다. 다만 이 구현은 축마다 주파수 범위를 다시 시작하므로 원 Qwen MRoPE의 정확한 1D RoPE 등가 배치까지 재현한 것은 아니다. 문제가 공식 구현의 `mrope_section`·`rotate_half`를 제공하면 그 채널 배치를 유지해야 한다.

시험에서 다축 RoPE 수식 자체를 새로 추론하기보다는 **제공된 수식의 축 배분·broadcast·영상 시각 인덱싱**을 구현하는 연습으로 사용한다.

## 5. 실습 C: 압축해도 답변 분포가 유지되도록 학습하기

### 첫 단계: student만 업데이트

```python
with torch.no_grad():
    teacher_logits = teacher(full_information)
student_logits = student(compressed_information)
loss = masked_token_kl(student_logits, teacher_logits, answer_mask)
loss.backward()
optimizer.step()
```

`masked_token_kl`의 방향은 `KL(teacher || student)`다. teacher가 주는 분포를 student가 따라가도록 한다. softmax를 한 번 더 씌우는 대신 logits에서 `log_softmax`로 시작한다. teacher는 detach되며, student에는 경사가 흐른다.

주의할 점은 **교사와 학생의 visual token 수가 달라도 비교할 답변 위치는 같아야 한다**는 것이다. 원래 입력 시퀀스 전체를 길이만 맞춰 비교하면 질문·시각 토큰까지 엉뚱하게 대응된다. 답변 부분의 logits를 먼저 정렬한 뒤 `[B,Lanswer,Vocab]`와 answer mask를 전달한다.

### 두 번째 단계: 본체 고정, router만 업데이트

고해상도·저해상도 각각에 대해 동일한 reference 분포와의 KL을 계산한다. 저해상도의 상대적인 정보 손실이 크면 high token 경로를 선택하게 한다.

```python
high_kl = masked_token_kl(high_logits, teacher_logits, mask, reduction="none")
low_kl = masked_token_kl(low_logits, teacher_logits, mask, reduction="none")
route_labels, threshold, ratio = compression_router_targets(high_kl, low_kl)
router_loss = cross_entropy(router(visual_features), route_labels)
```

예제에서 0은 low token, 1은 high token이다. `low/high`에서 분모가 0에 가까운 경우를 보호하며, 둘 다 거의 0이면 비율 1로 둔다. threshold는 **훈련 데이터에서만** 선택하고 검증/운영에 고정한다. 매번 검증 데이터의 중앙값으로 다시 나누면 다른 분류 문제를 평가하게 된다.

`compression_demo`는 두 단계를 실제로 수행하고 validation loss가 가장 낮은 가중치를 복원한다. 체크포인트에는 student, router, teacher 가중치, 차원, threshold가 들어간다. `load_compression_checkpoint`로 student/router/config를 복원한다. 학습 재개용 optimizer 상태까지 저장하는 함수는 아니다.

## 6. 실습 D: 제공된 응답 logprob로 선호 손실 계산

이 부분은 RL 전 과정을 한 시간에 작성한다는 가정이 아니다. 질문·응답·logprob·보상 등이 제공되고 **손실 계산 또는 오류 수정**을 요구하는 경우를 대비한 부품이다.

### 먼저 answer token logprob를 얻는다

`response_logprobs(logits,labels)`는 t 위치의 출력으로 t+1 정답을 평가한다. 질문·image·padding 위치의 labels는 `-100`이다. 반환값은 token logprob와 유효 mask다.

| 목적 | 응답 길이 처리 |
|---|---|
| DPO의 응답 확률 | 유효 token logprob의 **합** |
| GSPO ratio | new−old token logprob의 **평균**에 exp |
| 단순 supervised CE | 문제에서 지정한 token/sample 평균 |

둘을 혼동해 DPO에 평균을 넣으면 다른 길이 정규화 목적함수가 된다. GSPO에 합만 넣으면 긴 응답의 비율이 지나치게 커질 수 있다.

### DPO의 업데이트 방향

chosen은 동일 질문의 선호 답변, rejected는 비선호 답변이다. 현재 policy의 chosen−rejected 차이가 고정 reference보다 커지도록 학습한다. `-logsigmoid(beta*margin)`을 사용해 수치적으로 안정하게 계산한다. `reference`에는 역전파하지 않는다.

### GSPO 형태의 sequence clipping

`group_advantages`는 **같은 질문**에 대해 샘플링한 여러 응답의 보상을 그룹 안에서 정규화한다. 서로 다른 질문의 보상을 섞지 않는다. 같은 보상만 있으면 advantage가 모두 0이며 NaN이 나오지 않도록 처리한다.

`sequence_clipped_policy_loss`는 old policy에서 실제 샘플링된 동일 응답의 old/new logprob를 받는다. ratio를 응답별 하나로 만든 뒤 clipping한다. advantage가 음수일 때는 clipping 방향을 직관으로 뒤집지 말고 `min(ratio*A, clipped_ratio*A)`를 그대로 구현한다. 최소화할 loss에는 음수를 붙인다. old logprob와 advantage는 detach한다.

참고: [DPO](https://arxiv.org/abs/2305.18290), [GSPO](https://arxiv.org/abs/2507.18071). 이 문서의 `epsilon=.2`는 손실 동작 설명을 위한 값이며 논문의 대규모 학습 권장값이라는 뜻이 아니다.

## 7. 자주 생기는 오류와 확인 위치

| 증상 | 가능한 원인 | 코드에서 확인할 것 |
|---|---|---|
| 입력 길이·label 길이가 다름 | 한 placeholder를 여러 토큰으로 바꾸며 label을 그대로 사용 | 삽입 방식인지 확장 방식인지 구분 |
| image feature gradient가 None | 삽입 전 detach, frozen LM 전체 no_grad | CopySlices 경로, LM forward의 autograd |
| 답변 첫 토큰을 학습하지 못함 | label을 미리 이동하고 loss에서도 다시 shift | `response_logprobs` 또는 LM 내부 shift 한 번 |
| FPS가 바뀌면 같은 사건의 위치가 달라짐 | 실제 시각 대신 frame index 사용 | `video_position_ids`의 timestamps 단위 |
| RoPE 차원 오류 | head_dim과 축 배분 합 불일치, 홀수 채널 | `axis_dims` 합/짝수 검사 |
| 영상 프레임이 공간 패치와 섞임 | reshape 전에 T/H/W 순서 미확인 | frame→row→col 계약 |
| KL이 NaN | invalid logits의 NaN에 나중에 mask를 곱함 | `where`로 먼저 제거, 유효 토큰 수로 나눔 |
| teacher가 함께 바뀜 | 같은 optimizer에 교사 파라미터 포함 | `detach/no_grad`, optimizer 목록 |
| router가 전부 high만 선택 | high KL이 거의 0, 비율/threshold 정책 미정 | 분모 eps와 train 분포, 클래스 비율 |
| 검증마다 router 기준이 바뀜 | validation에서 quantile 재추정 | 저장된 훈련 threshold 사용 |
| DPO 선호 답변 확률이 낮아짐 | chosen/rejected 반대, loss 부호 반대 | margin 및 `-logsigmoid` |
| GSPO에서 나쁜 응답이 강화됨 | advantage 부호·min/max 오류 | 음의 advantage 단위 테스트 |
| 패딩 길이에 따라 policy loss 변화 | 패딩 logprob를 합계/분모에 포함 | 유효 token mask와 count |

## 8. 손으로 바꿔 볼 변형

1. `layout_demo`의 두 입력을 영상 3개로 바꾸고 T/H/W를 서로 다르게 만든다. placeholder 개수를 자동으로 맞추고, image token 위치의 labels가 전부 -100인지 확인한다.
2. time scale을 바꾸고 FPS만 다른 영상의 같은 시각 위치가 계속 같은지 검사한다. RoPE 회전 후 q 벡터 norm이 유지되는지 확인한다.
3. KD temperature를 1→2로 바꾼다. teacher와 student의 temperature 적용 및 T² 보정이 함께 바뀌는지 본다.
4. router threshold를 중앙값 대신 상위 25% 경계로 바꾼다. high token 선택 빈도와 분포 오차의 변화를 함께 비교한다.
5. 모든 응답 보상을 같게 만들어 GSPO gradient가 0인지 확인한다. 이어서 일부 응답만 높은 보상을 주고 업데이트 방향을 확인한다.

앞의 실습들은 한 번에 모두 작성하는 문제가 아니라 **한두 요소를 고르거나 기존 코드 일부를 교체하는 변형 연습**이다. 코드에 나온 이름보다 문제에서 지정한 함수 시그니처·mask 의미·반환 형식을 우선한다.
