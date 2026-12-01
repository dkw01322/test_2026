# 3교시: 모델 이름보다 먼저 확인할 계약

이번 복기에서 확인된 것은 YOLO 오류 수정과 CLIP 처음부터 구현이다. 다른 논문의 출제 여부는 아직 모른다. 아래는 사용자가 설명한 출제 방식에 맞춘 준비 틀이며 다음 시험의 출제 확률을 뜻하지 않는다.

## 문제를 받으면 먼저 적을 6줄

| 항목 | 확인 질문 | 예시 |
|---|---|---|
| 입력 | 배열인가 Tensor인가, 값 범위/축은? | uint8 NHWC → float32 NCHW |
| 정답 | 클래스·좌표·문장·마스크 중 무엇인가? | box=normalized cxcywh, class=long |
| 출력 | 다음 함수가 어떤 축과 값을 기대하는가? | YOLO `[N,S,S,5B+C]` |
| 손실 | logits인가 확률인가, 무시할 위치는? | CLIP raw logits→CE; VLM prompt=-100 |
| 학습 | 어떤 파라미터가 바뀌어야 하는가? | projector만 학습, LM은 동결 |
| 추론 | 채점 함수가 요구하는 반환은? | eval model / classifier / labels |

**`reshape`는 데이터의 의미를 알아서 고치지 않는다.** 축 순서는 `permute`, 원소 묶음은 `reshape`, 채널 선택은 slicing으로 각각 해결한다. `contiguous()`만 넣어도 잘못된 축은 그대로다.

## 실제 YOLO 오류를 읽는 방법

원문 오류의 기대 모양은 `[64,4,4,2,5]`이므로 필요한 원소는 10,240개다. 실제 13,312개는 다르다. 여기까지는 확정된다.

**가능한 재현 조건**: `B=2,C=3`이고 Conv head가 `[64,13,4,4]`를 반환했다면, `pred[..., :B*5]`는 13채널이 아니라 마지막 너비 4를 자른다. 그래서 원소 13,312개가 그대로 남는다.

```python
# Conv2d head의 출력이 NCHW라는 사실을 먼저 확인한 경우에만 적용.
pred = pred.permute(0, 2, 3, 1).contiguous()  # NCHW -> NHWC
n = pred.shape[0]                          # 마지막 미니배치는 64보다 작을 수 있음
assert pred.shape[1:] == (S, S, B * 5 + C)
boxes = pred[..., :B * 5].reshape(n, S, S, B, 5)
class_scores = pred[..., B * 5:]
```

원래 코드 전체가 없으므로 C=3 또는 NCHW가 실제 원인이었다고 확정할 수 없다. 이미 NHWC인 출력에 다시 permute하면 오히려 틀린다. `images.shape`, `model(images).shape`, 슬라이스 전후 shape, target shape를 나란히 출력해 판단한다.

## 끝까지 작동시키는 검증 순서

1. Dataset에서 **샘플 하나**를 읽고 이미지·라벨의 dtype/shape/range 확인.
2. DataLoader에서 **배치 하나**를 받아 이미지와 라벨의 대응 확인.
3. forward 결과를 loss의 입력 규약과 비교.
4. 유한한 loss와 `backward()` 확인. 학습 대상의 grad가 0/None인지 검사.
5. 작은 데이터에 몇 번 학습시켜 loss 변화 확인. 감소만으로 정답 구현을 단정하지 않음.
6. `eval()`/`no_grad()` 추론, 체크포인트 저장·재로딩, 같은 입력의 결과 비교.
7. 마지막 작은 배치, 빈 객체 이미지, 패딩 문장처럼 오류가 잘 나는 경우 확인.

## 변경 요구를 받았을 때 수정할 곳

| 변경 | 반드시 함께 바꿀 것 |
|---|---|
| YOLO 클래스 C 변경 | head `5B+C`, class target, loss slicing, decoder, class mapping |
| YOLO grid S 변경 | 출력 spatial size, center→cell encoding, 좌표 decode |
| 이미지 크기 변경 | resize·좌표 변환, ViT 위치 임베딩, patch/window 패딩 |
| 배치 크기 변경 | reshape의 N, CLIP `arange(N)`, 마지막 배치, batch label indexing |
| CLIP 색만/모양만/조합 분류 | 학습 캡션, categories 순서, 테스트 label mapping |
| 중복 CLIP 캡션 | 동일 의미의 pair를 음성으로 처리할지 확인; multi-positive 옵션 |
| ViT 분류→분할 | CLS/global head만 바꾸는 것으로 부족. patch grid 복원·decoder 필요 |
| 이진→다중 클래스 분할 | output C, target long `[N,H,W]`, CE/다중 class Dice, argmax |
| VLM 연결부만 학습 | 백본 requires_grad False, optimizer 필터, frozen LM 경사 통과 |
| LM 교체 | embedding 차원, tokenizer/special ID, 위치·mask·loss shift 규약 |
| 가변 이미지/타일 수 | visual token mask, 샘플별 길이, text와 합친 후 위치 ID |
| VLA action 차원/단위 | head 출력, horizon, 정규화 통계, 좌표계, 역변환 |

## 시험용 구현 범위의 선택

| 주어진 문제 | 준비 코드에서 가져올 단위 |
|---|---|
| “다섯 군데 고치시오” | 새로운 모델로 교체하기보다 기존 함수 사이의 계약 수정 |
| “모델 전체를 작성하시오” | 데이터→모델→loss→train→infer가 연결된 각 독립 모듈 |
| “이미지·언어 백본은 제공” | 제공 백본 어댑터 + projector + loss mask + 학습 함수 |
| “패치 수를 줄이시오” | spatial merger 또는 query resampler, 출력 길이 mask |
| “행동을 예측하시오” | VLA head + 명시된 행동 표현에 맞는 loss·역정규화 |

시간 배분 예시: 요구사항·데이터 15분, 최소 실행 25분, 학습/오류 수정 50분, 추론·저장·마지막 배치 점검 20분, 여유 10분. 이는 2시간 시험에 대한 연습 제안이며 실제 문제 배점에 따라 조정한다.
