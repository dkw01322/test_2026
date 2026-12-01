# AI 3교시 실전 구현 노트 — 120분에 2문제

제시된 **논문 10편 전체**를 토이프로젝트 구현·오류 수정 관점으로 정리했다. 실제 경험인 YOLO v1 디버깅과 CLIP 처음부터 구현을 출발점으로, 50개 실습 요소·완성 코드·변경 대응 설명을 제공한다. 자체 제작 자료이며 공식 기출이나 다음 시험 출제 예측은 아니다.

## 가장 먼저 열 파일

| 원하는 작업 | 문서 |
|---|---|
| 어떤 부분이 구현 문제로 바뀔 수 있는지 전체 보기 | [PRACTICAL_INDEX.md](PRACTICAL_INDEX.md) — 10편, 50개 요소 |
| 바뀐 조건에 맞춰 수정할 곳 찾기 | [변경 대응표](docs/practice_adaptation.md) |
| 시간 제한을 두고 두 문제씩 풀기 | [120분 실전 연습 8세트](docs/practice_120min.md) |
| 실제 오류 코드와 수정본 비교 | [핵심 오류 연습](docs/practice_core_variants.md) |
| 한 화면에서 문서·전체 코드를 펼쳐 읽기 | [STUDY_GUIDE.html](STUDY_GUIDE.html) |
| 실제 실행 결과와 한계 | [VALIDATION.md](VALIDATION.md) |

**GitHub에서는 README와 `.md` 설명이 바로 렌더링된다.** `.py` 파일 안에도 상세한 한글 docstring·주석이 있다. HTML은 일반 파일 화면에서 소스로 보일 수 있으므로 다운로드하여 브라우저에서 열거나 GitHub Pages로 제공한다. HTML이 없어도 필요한 설명은 모두 Markdown에서 읽을 수 있다.

## 설치·기본 확인

압축을 푼 `ai_exam_practical` 폴더에서 실행한다. GitHub에는 이 폴더 **안의 내용**을 저장소 루트에 올리면 된다. 기본 데모는 외부 데이터·가중치를 다운로드하지 않으며 torch, numpy, Pillow를 사용한다.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

검증 환경은 Python 3.12 / PyTorch 2.5.1 CPU다. GPU 사용자는 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에 따라 기존 환경에 맞는 버전을 사용한다. 이 자료가 모든 CUDA·dtype·라이브러리 조합을 검증한 것은 아니다.

## 전체 실행 명령

| 주제 | 명령 | 설명 |
|---|---|---|
| YOLO v1 | `python -m src.yolo_v1 --epochs 8` | 데이터·target·loss·decode·NMS |
| CLIP | `python -m src.clip_scratch --epochs 30` | 두 encoder·tokenizer·대조학습·분류기 |
| ViT | `python -m src.vit --epochs 6` | 패치·CLS·위치·분류 |
| Swin-Unet 이진 | `python -m src.swin_unet --epochs 6` | W/SW attention·decoder·분할 |
| Swin 다중 클래스 | `python -m practice.core_drills --demo multiclass --steps 30` | CE·Dice·3클래스·저장/복원 |
| PointNet | `python -m src.pointnet --task both --epochs 20` | T-Net·분류·점별 분할 |
| BEVFormer 방식 | `python -m src.bevformer_toy --epochs 8` | 투영·공간 집계·시간 warp·점유 분할 |
| BEV 시간 attention | `python -m src.bevformer_toy --temporal-fusion attention --epochs 6` | 두 시간 후보를 읽는 축소 attention |
| Depth Anything 방식 | `python -m src.depth_anything_toy --mode both --epochs 8` | teacher→student·깊이 decoder |
| Depth 상대 손실 | `python -m src.depth_anything_toy --representation disparity --loss median --cutmix` | V1 방식 정규화·CutMix |
| VGGT 방식 | `python -m src.vggt_toy --epochs 8` | 교대 attention·기하 head·좌표계 |
| VLM 연결부 | `python -m src.vlm_bridge --steps 160` | 고정 LM을 통한 연결부 학습·답변 생성 |
| Qwen 공간 병합 | `python -m src.vlm_bridge --connector merge --steps 100` | 2×2 병합→LM 연결 |
| InternVL 연결부 | `python -m src.internvl_connector --epochs 20` | dynamic tiles·압축·MLP |
| InternVL+LM | `python -m examples.internvl_language --steps 120` | 가변 타일·정답 생성 |
| VLM 확장 부품 | `python -m examples.vlm_variants --mode all` | RoPE·placeholder·KL/router·정책 손실 |
| VLA 추가 자료 | `python -m src.vla_head --mode both --epochs 25` | 연속/이산 행동 head·정규화 |
| 한 배치 진단 | `python -m src.exam_debugger` | shape·loss·gradient·optimizer 검사 |
| 이미지 기하 변환 | `python -m src.image_geometry` | letterbox·박스 역변환·K 변환 |

실데이터 디렉터리·NPY/NPZ/JSON 규약은 각 문서와 `--help`에 있다. 새 문제의 함수명·반환 형식이 다르면 그 규약이 우선이다. 기본 실행의 작은 합성 데이터 점수를 원 논문이나 자연영상 성능으로 해석하지 않는다.

## 디버깅 연습

```bash
python -m practice.core_drills --list
python -m practice.core_drills --case all --mode all
python -m practice.core_drills --case yolo_axes --mode broken
python -m practice.core_drills --case yolo_axes --mode fixed
```

`broken`은 의도적으로 실패하는 traceback 분석용이다. `all`은 오류가 실제로 검출되고 수정본이 통과하는지 확인한다. 이름이 `bug_*`인 함수는 학습용 반례이며 실제 학습 코드에 사용하지 않는다.

| 오류 | 확인할 핵심 |
|---|---|
| YOLO 축 | NCHW head를 NHWC로 바꾸기 전에 마지막 축 slice |
| YOLO 좌표 | cell-relative xy와 전체 이미지 좌표를 혼동 |
| CLIP 짝 | 이미지와 캡션을 서로 다른 순서로 섞음 |
| CLIP 마지막 배치 | 설정 batch size로 arange를 고정 |
| ViT 패치 | reshape만으로 패치 내부/공간 순서를 잘못 묶음 |
| ViT 위치 | CLS까지 공간 보간에 포함 |
| Swin shift | roll로 붙은 양 끝을 mask하지 않음 |
| Swin 라벨 | class mask를 bilinear로 보간 |

## 상세 설명 찾기

| 대상 | 설명 | 소스 |
|---|---|---|
| YOLO | [오류·라벨·head](docs/yolo_debug.md) | [yolo_v1.py](src/yolo_v1.py) |
| CLIP | [API·중복 캡션·분류](docs/clip_guide.md) | [clip_scratch.py](src/clip_scratch.py) |
| ViT/Swin | [구조·변형](docs/vit_swin.md), [오류/다중 클래스](docs/practice_core_variants.md) | [vit.py](src/vit.py), [swin_unet.py](src/swin_unet.py) |
| PointNet | [점군·T-Net·분할](docs/practice_pointnet.md) | [pointnet.py](src/pointnet.py) |
| BEVFormer | [기하·마스크·시간](docs/practice_bevformer.md) | [bevformer_toy.py](src/bevformer_toy.py) |
| Depth Anything V1 | [깊이·상대 손실·teacher](docs/practice_depth.md) | [depth_anything_toy.py](src/depth_anything_toy.py) |
| VGGT | [view attention·기하 head](docs/practice_vggt.md) | [vggt_toy.py](src/vggt_toy.py) |
| Qwen/VLM | [기본 연결부](docs/vlm_bridge.md), [확장 연산](docs/practice_vlm_variants.md) | [vlm_bridge.py](src/vlm_bridge.py), [vlm_exam_ops.py](src/vlm_exam_ops.py) |
| InternVL | [타일·연결부](docs/internvl_vla.md), [압축·RL 부품](docs/practice_vlm_variants.md) | [internvl_connector.py](src/internvl_connector.py) |
| 제공 백본 | [호출 규약](docs/provided_backbones.md) | [provided_backbones.py](src/provided_backbones.py) |
| 공통 진단/변환 | [변경 대응표](docs/practice_adaptation.md) | [exam_debugger.py](src/exam_debugger.py), [image_geometry.py](src/image_geometry.py) |

각 설명은 **과제 후보 → 입출력 계약 → 핵심 코드/이유 → 변경할 곳 → 증상별 오류 → 원본과 차이 → 실행 검증** 순서로 읽을 수 있게 구성했다. 필요한 파일은 모듈별로 찾고 함수명을 검색한다. 여러 모듈을 잇는 예제를 쓸 때는 해당 import 파일도 같이 가져간다.

## 원 논문과의 관계

작은 전체 프로젝트를 실행할 수 있게 구현했지만 거대 원본 모델을 그대로 복제한 것은 아니다. YOLO/CNN 규모, CLIP tokenizer·encoder, Swin 단계 수, PointNet 정규화 층 등이 줄어들었다. BEV는 occupancy와 축소 공간/시간 집계, Depth는 작은 CNN fusion decoder, VGGT는 작은 dense/camera heads다.

Qwen의 다축 RoPE는 원리를 명시적으로 보인 부품이며 원 체크포인트의 채널 순서와 호환되지 않는다. Intern의 응답 일관성·router도 작은 예제다. **DPO는 MPO 전체가 아니고, GSPO형 loss만으로 Cascade RL의 rollout·reward·온라인 학습 전체를 구현한 것은 아니다.** 구현된 범위와 제외 범위를 각 문서에 적었다.

## 기존 1·2교시 자료

[개념 요약](docs/01_concepts.md), [1교시 20문제](docs/02_period1_questions.md), [2교시 8문제](docs/03_period2_questions.md), [YOLO·CLIP 의사코드](docs/04_pseudocode.md)도 보존했다. 이번 확장은 3교시에 초점을 맞췄다.

## GitHub 운영

`src/`, `tests/`, `practice/`, `examples/`, `docs/`, README, PRACTICAL_INDEX, requirements, HTML을 함께 올린다. 가중치·데이터·캐시는 포함하지 않았다. `.github/workflows/tests.yml`은 CPU 테스트 실행용이며 원격 실행 자체는 별도다. 코드나 문서를 외부 저장소에 직접 게시한 상태는 아니다.

HTML을 다시 만들려면 선택 의존성 `Markdown`을 설치한 뒤 `python -m examples.build_study_html`을 실행한다. 일반 학습과 테스트에는 Markdown이 필요하지 않다.
