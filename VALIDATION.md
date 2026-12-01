# 실행 확인 기록 — 3교시 확장판

확인일: 2026-11-26. Python 3.12.14, PyTorch 2.5.1+cpu, NumPy 2.3.5, Pillow 13.0.0. 외부 가중치·데이터 다운로드 없이 CPU에서 실행했다.

## 최종 통합 검증

`python -m unittest discover -s tests -v` — **132개 테스트 통과**, 3.015초. 이 시간은 작은 단위·통합 테스트의 실행 시간이며 아래 전체 학습 실험을 모두 합친 시간이 아니다. 로그는 [unit_tests.txt](validation/unit_tests.txt)에 있다.

| 영역 | 테스트 수 | 핵심 확인 |
|---|---:|---|
| 기존 YOLO·CLIP·ViT/Swin·VLM·Intern/VLA·외부 백본 어댑터 | 57 | 기존 전체 경로 회귀 검증 |
| PointNet | 11 | 순열·가변 점/NaN·T-Net·직교 항·학습·태스크별 지표·복원 |
| BEVFormer 방식 | 13 | 투영·sampling·all-invalid·ego warp·시간 집계·카메라 누락·복원 |
| Depth Anything 방식 | 12 | median/LS·퇴화/빈 mask·CutMix·teacher 동결·RGB-only 로더·복원 |
| VGGT 방식 | 9 | frame/global 축·기하 변환·scale·SO(3)·confidence·가변 view·복원 |
| VLM 추가 부품 | 11 | RoPE·timestamps·placeholder·KL·router·DPO·GSPO·패딩 |
| 오류 수정 및 핵심 변형 | 9 | 오류 8개 검출/수정, paired flip·IoU·검색·pooling·다중 클래스 학습 |
| 공통 디버거 | 5 | symbolic shape·hook 제거·gradient·optimizer 누락 |
| 이미지 기하 변환 | 5 | letterbox 왕복·stretch·crop 라벨·K pixel center·빈 box |

## 새로 추가한 전체 학습 실행

| 경로 | 설정 | 관찰 결과 |
|---|---|---|
| PointNet 분류+점별 분할 | CPU 20 epoch | train loss 1.9737→.0158, best val .0211, toy class acc 1.0 / point acc .9966, 재로딩 일치 |
| BEV 점유 분할 | CPU 8 epoch, gate | val loss 1.0409→.1349, Dice .735→.946, 재로딩 logits 일치 |
| BEV 시간 attention | 축소 두 후보 attention 경로 | 관련 forward/gradient 및 CLI 학습 확인 |
| Depth teacher→student | 8+8 epoch, CutMix·feature 항 | teacher best val .1280; student val .9750→.1185, 재로딩 일치 |
| Depth 상대 disparity | 3+3 epoch, median 정규화 | student val .3909→.2378, 재로딩 일치 |
| Depth RGB-only | 실제 임시 PNG 폴더 | student 경사·가중치 변경, teacher 전체 상태 불변 |
| VGGT 다중 head | 8 epoch | train 3.1922→.1318, val 1.6666→.1142, 재로딩 depth 일치 |
| Swin 3클래스 | 30 step | train 2.1033→.5227, best val .4587, toy pixel acc .925 |
| 압축 student·router | 2단계 축소 학습 | KD .9441→.2377, 별도 seed router val .8333, 복원 일치 |
| DPO·GSPO 부품 | 작은 선택지/응답 logprob | DPO .6931→.0305, GSPO 부호·길이·패딩·경사 확인 |
| VLM 답변 생성 | 공간 병합 연결부 | 합성 색상 답변 100%, 모든 응답 EOS 종료 |

수치는 서로 다른 작은 과제에서 얻었으므로 모델 성능 비교표가 아니다. 본래 논문의 자연영상·3D·언어·로봇 벤치마크를 재현하지 않았다. GPU/CUDA, 실제 대형 HF 체크포인트, 원격 GitHub Actions, 원본 MRoPE checkpoint 호환은 검증하지 않았다.

## 오류 수정 연습의 검증

`python -m practice.core_drills --case all --mode all`에서 의도된 오류 8개가 모두 잡히고 수정본이 통과했다. `--mode broken`의 비정상 종료는 의도된 학습 동작이다. 올바른 모델 코드와 구분하여 `practice/`에 두었다.

교차 검토에서 발견한 PointNet 분류 전용 경로의 불필요한 분할 지표 계산을 수정하고 회귀 테스트를 추가했다. Depth는 실제 비라벨 폴더가 dummy depth를 요구하지 않도록 RGB-only 경로를 추가했다. BEV는 누락 카메라의 NaN을 CNN 전에 제거하고 attention에서도 배제한다.

## 문서와 코드의 범위

10편을 모두 다루지만 미래의 모든 출제 변형을 보장할 수는 없다. 완성 토이와 연산 부품을 [범위 지도](PRACTICAL_INDEX.md)에 구분했다. loss 감소, shape 일치, toy 정확도는 서로 다른 확인 사항이다. 알려진 제한을 각 모듈 문서에서 확인한다.

---

## 이전 완성본의 별도 실험 기록

아래는 이번 132개 테스트에 포함되는 기존 코드의 전체 학습 결과다. 당시 57개 검증 결과를 이력으로 보존한다.

### 이전 실행 확인 기록

확인일: 2026-11-26. 아래는 이 묶음에 포함한 코드를 실제 실행한 결과다. 원 논문의 벤치마크 성능이나 실제 시험 채점 통과 결과가 아니다.

## 환경

- Python 3.12.14, PyTorch 2.5.1+cpu, NumPy 2.3.5, Pillow 13.0.0.
- CPU, 기본 데모는 thread 1. 외부 가중치나 학습 데이터 다운로드 없음.
- CUDA, 실제 거대 HF 체크포인트, 원격 GitHub Actions는 실행하지 않음.

## 통합 테스트

```bash
python -m unittest discover -s tests -v
```

**57개 통과**. 마지막 통합 실행 1.637초(모델 학습 데모 전체 시간과는 다름).

| 파일 | 수 | 확인한 핵심 |
|---|---:|---|
| test_yolo.py | 9 | 보고된 원소 수 오류 재현, 출력 축, GT 인코딩·빈 이미지·충돌, 책임 박스, loss/경사, NMS, 실제 파일 Dataset, 저장/복원 |
| test_clip.py | 7 | tokenizer·PAD, dtype/입력 변환, encoder/logits, 중복 양성, 텍스트 분류기, 학습·최선 복원 |
| test_vit_swin.py | 9 | 패치/위치 보간, window 순서, shift 경계 차단, padding mask, merging/expanding, 홀수 해상도, 역전파·저장 |
| test_vlm_bridge.py | 11 | 인과 마스크, 답만 손실, shift, 가변 토큰, 연결부 gradient, LoRA, 공간 병합, 외부 호출 계약, metadata 복원 |
| test_intern_vla.py | 15 | 타일 순서, 공간-채널 압축, 가변 mask, LM 연결, 행동 정규화·유효 항목 손실·양자화·복원 |
| test_provided_backbones.py | 6 | HF 스타일 어댑터의 동결 경사, prefix/padding, 내부 shift, EOS 종료, 전체 미세조정 경사 |

독립 검토에서도 CLIP·제공 백본 어댑터·InternVL·VLA·VLM에서 수정이 필요한 중대한 문제는 발견되지 않았다. 테스트가 모든 입력 조합과 모든 수치 오차를 보장하는 것은 아니다.

## 별도 전체 학습 실행

| 경로 | 실행 설정 | 관찰 결과 |
|---|---|---|
| YOLO tiny | 8 epoch | train loss 4.1360→1.5502, best val loss 1.5656. score .02에서 TP=0 |
| YOLO 추가 실행 | 최대 40 epoch, early stop으로 27에서 종료 | best val loss 1.2639. TP18/FP304/FN11, precision .056 / recall .621 |
| CLIP | 30 epoch, 관찰된 16개 조합의 다른 seed 시험 | val loss 3.8181→1.3919, 정확도 100%, 재로딩 일치 |
| CLIP 미관찰 조합 | 4개 조합을 학습에서 제외, 30 epoch | 제외한 4개 조합 정확도 84.38%, 재로딩 일치 |
| ViT | 6 epoch | val loss .1390→.0110, 4색 분류 정확도 100% |
| Swin-Unet | 6 epoch | val loss .6804→.0420, 이진 사각형 분할 Dice .853→.994 |
| VLM MLP | tiny LM 준비 후 연결부 학습 | train loss 1.4689→.0020, 색상 답변 exact match 100% |
| VLM Linear | 동일 과제 | 1.8698→.0082, exact match 100% |
| VLM 공간 병합 | 동일 과제 | 1.9473→.0018, exact match 100% |
| VLM query | 동일 과제 | 1.1224→.0026, exact match 100% |
| VLM LoRA | 연결부+작은 LM의 LoRA | 1.4689→.0001, exact match 100% |
| VLM 전체 학습 | 두 백본·연결부 | 1.4689→.0005, exact match 100% |
| Intern 특징 정렬 | 12 epoch | loss 2.9587→.0110, 합성 시험 색 분류 100% |
| Intern 연결부+LM | 100 step, 이미지별 타일 수 변화 | loss 1.4685→.0040, 답변 100%, 재로딩 logits 일치 |
| VLA 연속 | 20 epoch | 합성 시험 행동 RMSE .0273 |
| VLA 이산 | 25 epoch, 8 bins | 합성 시험 행동 RMSE .0498 |

모든 VLM 경로에서 checkpoint 재로딩 logits 일치를 확인했다. ViT 실제 PNG 파일 입력과 Swin 29×35 원본 크기 mask PNG 저장도 확인했다. 이 파일 입력 역시 합성 그림이며 자연영상 성능 평가가 아니다.

**YOLO의 낮은 검출 성능은 숨기지 않는다.** 코드는 손실과 추론까지 연결되지만 작은 CNN·적은 데이터·짧은 학습만으로 16개 조합 검출이 충분해지지는 않는다. 코드가 실행된다는 주장과 좋은 검출기가 됐다는 주장은 다르다. 실제 데이터에서는 데이터/클래스 정의, 모델 용량, 학습 길이, 검증 임계값 등을 별도로 조정한다.

색상·도형·단순 행동 데이터는 정답 생성 과정을 알고 만든 작은 문제다. 모든 100% 수치는 이러한 제한된 과제의 연결 확인이며, 자연영상 CLIP 제로샷·VLM 문답·실제 로봇 제어 성능으로 일반화할 수 없다.

## 배포 묶음

가중치 파일과 중간 캐시는 포함하지 않았다. 기본 CLI로 다시 학습하여 생성할 수 있다. 모델 구조·전처리·tokenizer·클래스 순서 등 복원에 필요한 규약은 해당 코드와 설명에 기록했다. 일반 외부 백본의 checkpoint는 그 백본을 동일하게 준비해야 한다. 학습 재개까지 지원하는 범위는 각 함수 설명을 따르며 저장된 optimizer가 있다고 모든 CLI에 resume 옵션이 있는 것은 아니다.
