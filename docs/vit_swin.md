# ViT와 Swin-Unet: 학습부터 저장·추론까지

이 문서는 `src/vit.py`, `src/swin_unet.py`의 동작을 설명합니다. 두 코드는 빈칸 구현/오류 수정 연습에 사용할 수 있도록 핵심 연산을 직접 구성했습니다. **사전학습 가중치 없이 CPU에서 실행되는 소형 모델**이며 원 논문의 규모·데이터·학습 성능을 재현했다는 뜻은 아닙니다.

## 1. 실행 순서

저장소 최상위 폴더에서 실행합니다.

```bash
python -m src.vit --epochs 6
python -m src.swin_unet --epochs 6
python -m unittest discover -s tests -p test_vit_swin.py -v
```

기본 실행은 서로 다른 seed로 생성한 훈련/검증 이미지를 사용합니다. 각 epoch마다 검증 손실을 계산하고, 가장 좋았던 checkpoint를 저장한 뒤 마지막에 다시 읽어 `eval()` 상태로 복원합니다. 생성 데이터는 파이프라인 확인용으로 의도적으로 간단합니다. 좋은 수치가 나와도 실제 영상에 대한 일반화 성능을 의미하지 않습니다.

공통 주의점:

- 입력 이미지는 RGB, `float32`, `[B,3,H,W]`, 값 범위 `[0,1]`입니다.
- 채널 순서 변경은 `permute`이며, `reshape`로 HWC를 CHW로 바꾸면 픽셀/채널이 섞입니다.
- 훈련과 검증은 분리합니다. 같은 원본 영상의 인접 프레임은 그룹 단위로 나누는 편이 적절합니다.
- 검증은 `eval()` 및 gradient 비활성화 상태에서 수행합니다.
- `fit`는 optimizer 상태도 저장하지만 자동 resume 옵션은 제공하지 않습니다. 이어서 학습하려면 모델과 optimizer 상태, 시작 epoch를 함께 복원해야 합니다.

## 2. ViT가 하는 일

전체 이미지를 작은 패치로 나누고, 각 패치를 하나의 토큰으로 취급합니다. 패치 토큰이 self-attention을 통해 서로 정보를 교환한 뒤 CLS 토큰으로 분류합니다. **패치를 만드는 것**, **각 토큰에 위치 정보를 주는 것**, **어떤 축에 attention을 적용하는지**가 구현의 중심입니다.

| 단계 | 이 코드의 기본 형태 | 의미 |
|---|---|---|
| 이미지 | `[B,3,32,32]` | RGB 배치 |
| Patch embedding | `[B,48,8,8]` | 4×4 패치별 선형 투영 |
| flatten/transpose | `[B,64,48]` | 패치 64개, 각 48차원 |
| CLS 추가 | `[B,65,48]` | 전체 이미지 요약용 학습 토큰 |
| 위치 임베딩 추가 | `[B,65,48]` | 토큰의 위치 구별 |
| Transformer block | `[B,65,48]` | 패치 간 정보 교환 |
| CLS 추출 | `[B,48]` | 이미지 대표 특징 |
| 분류 head | `[B,K]` | 클래스별 logits |

### Conv2d를 쓰는 이유

`Conv2d(3,D,kernel_size=P,stride=P)`는 겹치지 않는 패치를 공통 선형층으로 투영합니다. 이는 패치를 벡터화한 뒤 `Linear(3*P*P,D)`를 적용하는 것과 같습니다. 여기서 Conv2d 사용은 CNN 백본을 쓴다는 뜻이 아닙니다. 테스트에서 `unfold + Linear`와의 수치 일치도 검증합니다.

### 잔차 연결과 LayerNorm

```python
z = norm1(x)
x = x + attention(z, z, z)
x = x + mlp(norm2(x))
```

LayerNorm은 각 토큰의 특징 축을 정규화합니다. 잔차 연결은 기존 표현을 유지하며 보정값을 더합니다. 분류 손실은 `cross_entropy(logits, labels)`로 계산합니다. labels는 **long `[B]` 클래스 인덱스**, logits는 softmax 이전 값입니다.

### 입력 해상도가 바뀌면

패치 크기가 같아도 이미지가 커지면 패치 수가 늘어납니다. 따라서 기존 위치 임베딩을 그대로 더할 수 없습니다. 이 코드는 패치 위치 임베딩을 2차원 격자로 복원한 뒤 bicubic 보간하고, CLS 위치는 그대로 둡니다. 예를 들어 40×28 이미지이면 패치 격자는 10×7이 됩니다.

H/W가 패치 크기로 나누어떨어지지 않으면 명시적으로 오류를 냅니다. 분류 전처리에서 resize 또는 padding 정책을 정하세요. 위치 보간은 입력 개수를 맞추는 방법이며, 새로운 해상도에서 성능이 자동 보장되는 것은 아닙니다.

### 실제 데이터로 학습·추론

```text
DATA/
  train/
    normal/one.png
    defect/two.png
  val/
    normal/three.png
    defect/four.png
```

```bash
python -m src.vit --data-root DATA --epochs 20 --checkpoint runs/vit_real.pt
python -m src.vit --image sample.png --checkpoint runs/vit_real.pt
```

클래스 번호는 훈련 폴더 이름의 정렬 순서입니다. 검증셋과 checkpoint 추론에서도 같은 목록을 재사용합니다. 실제 이미지 크기/정규화/클래스 수를 바꿀 때는 `ImageFolderDataset`, `TinyViT.config`, 저장된 `class_names`를 함께 확인하세요.

## 3. Swin-Unet이 하는 일

Swin-Unet은 공간 격자를 유지하면서 국소 윈도우 attention으로 특징을 추출하고, 해상도를 낮췄다가 다시 복원해 픽셀별 예측을 만듭니다. **일반 attention block + 이름만 Swin인 모델이 되지 않도록**, 이 코드는 아래 연산을 포함합니다.

1. W-MSA와 SW-MSA의 교대.
2. 상대 위치 bias.
3. cyclic shift로 반대편 경계가 잘못 이어지는 것을 막는 attention mask.
4. 윈도우 연산을 위한 추가 padding 토큰을 제외하는 mask.
5. 이웃 2×2 토큰 연결 후 `LayerNorm → Linear`로 축소하는 Patch Merging.
6. 선형 투영 후 채널을 공간 축으로 재배치하는 학습 가능한 Patch Expanding.
7. 인코더 특징과 디코더 특징을 연결하는 skip connection.

### 실제 축 흐름

기본 `P=4`, `C=24`, 입력 32×32의 경우입니다. attention 블록 내부는 **BHWC**를 사용합니다.

| 단계 | 형태 | 주의할 점 |
|---|---|---|
| RGB 입력 | `[B,3,32,32]` | Conv2d는 BCHW |
| patch embedding | `[B,8,8,24]` | 이후 BHWC로 변경 |
| encoder stage | `[B,8,8,24]` | W-MSA → SW-MSA |
| Patch Merging | `[B,4,4,48]` | 토큰 수 1/4, 채널 수 2배 |
| bottleneck | `[B,4,4,48]` | 작은 해상도에서 문맥 처리 |
| Patch Expanding ×2 | `[B,8,8,24]` | 학습 가능한 업샘플링 |
| skip 연결 | `[B,8,8,48]` | encoder와 채널 방향 concat |
| Linear + decoder | `[B,8,8,24]` | 채널 축소와 특징 결합 |
| 최종 expanding ×4 | `[B,32,32,24]` | 원래 해상도 복원 |
| pixel head | `[B,1,32,32]` | 픽셀별 이진 logits |

### shifted window에 mask가 필요한 이유

`torch.roll`은 한쪽 끝의 값을 반대쪽 끝에 이어 붙입니다. 마스크가 없다면 영상 맨 왼쪽과 맨 오른쪽처럼 원래 이웃이 아닌 토큰끼리 attention을 수행할 수 있습니다. 이 코드의 mask는 그 연결을 막으면서 **인접한 원래 윈도우 사이의 정보 교환은 허용**합니다.

테스트에서는 실제 원본 좌표를 추적해 먼 반대편 토큰의 연결이 차단되는지, 동시에 기존 윈도우 경계를 넘는 이웃 토큰의 연결은 허용되는지 확인합니다. 단순히 출력 shape만 확인하는 테스트보다 중요한 부분입니다.

`WindowAttention`의 `allowed`는 **True가 허용**입니다. PyTorch의 일부 `key_padding_mask` API는 True가 제외라는 뜻이므로, 다른 API로 옮길 때 의미를 그대로 복사하면 안 됩니다.

### padding과 임의 크기 입력

29×35처럼 8로 나누어떨어지지 않는 입력도 처리합니다. 모델 입구에서 오른쪽/아래를 `patch_size*2`의 배수로 zero padding하고, 최종 logits를 원래 크기로 잘라냅니다. 윈도우를 만드는 과정에서 추가되는 토큰에는 별도의 attention mask가 적용됩니다.

이 두 종류의 padding은 구별해야 합니다. **모델 입구에서 이미지를 확장하는 padding은 경계값 정책**으로 취급하며, 그 영역을 포함한 패치는 모델에 입력됩니다. **윈도우 정렬용 추가 padding은 attention에서 배제**합니다. 원본 크기가 다른 이미지를 한 배치에 넣으려면 같은 크기로 resize하거나, 별도의 collate/pixel-valid-mask 설계가 필요합니다. 이 예제는 배치 내 크기가 같다는 계약을 사용합니다.

### loss와 mask 전처리

이 구현의 기본 과제는 이진 분할입니다.

```python
loss = binary_cross_entropy_with_logits(logits, target) + soft_dice_loss
```

- logits: float `[B,1,H,W]`, sigmoid 이전 값.
- target: float `[B,1,H,W]`, 0 또는 1.
- 이미지 resize는 bilinear, 이진 mask resize는 nearest.
- 이미지와 mask의 flip/회전/crop은 같은 파라미터로 수행해야 합니다.
- soft Dice는 **각 샘플별로 계산한 뒤 평균**합니다. 배치 전체를 합쳐 계산하는 Dice와 정의가 다릅니다.
- 다중 클래스 분할로 바꾸려면 출력 K채널, target long `[B,H,W]`, cross-entropy와 클래스별 Dice로 함께 변경해야 합니다. head 채널만 바꾸면 완성되지 않습니다.

### 실제 데이터로 학습·추론

```text
DATA/
  train/images/a.png
  train/masks/a.png
  val/images/b.png
  val/masks/b.png
```

```bash
python -m src.swin_unet --data-root DATA --epochs 20 --checkpoint runs/swin_real.pt
python -m src.swin_unet --image sample.png --checkpoint runs/swin_real.pt --output runs/sample_mask.png
```

mask는 단일채널 PNG이며 값은 0/1 또는 0/255를 허용합니다. 학습 CLI는 32×32로 resize합니다. 실제 시험에서 지정한 크기에 맞추려면 `BinaryMaskDataset(size=(H,W))`를 바꾸세요. 단일 이미지 추론 CLI는 원본 크기로 처리하므로, 학습 크기와 크게 달라지면 성능을 별도로 확인해야 합니다.

## 4. 이미지로 제시된 코드를 고칠 때의 확인 순서

| 확인할 것 | ViT | Swin-Unet |
|---|---|---|
| 원본 배치 | BCHW/float, 라벨 long `[B]` | BCHW/float, mask `[B,1,H,W]` |
| flatten 위치 | 패치 격자를 토큰으로 변경 | 공간 H/W를 유지하고 윈도우 단위로만 분할 |
| normalization 축 | token의 D축 | BHWC의 C축 |
| attention 단위 | 전체 패치/CLS | M×M 윈도우 |
| 위치 정보 | absolute embedding, 필요시 보간 | relative bias, shift mask |
| 다운샘플 뒤 채널 | 보통 일정한 D 유지 | 4C 연결 뒤 2C 투영 |
| 업샘플 뒤 skip | 기본 분류에는 없음 | H/W 일치 확인 후 채널 concat |
| loss 입력 | `[B,K]` logits, `[B]` class | `[B,1,H,W]` logits와 같은 크기 mask |
| 마지막 배치 | 실제 `images.shape[0]` 사용 | 실제 batch를 window reverse에 전달 |

## 5. 논문과 이 구현의 경계

| 모델 | 포함 | 축소·생략 |
|---|---|---|
| ViT | 패치 투영, CLS, 학습 위치 임베딩, 2D 보간, Pre-LN MSA/MLP, 분류 학습 | 대규모 사전학습, 원 논문의 폭/깊이, 세부 fine-tuning 레시피 |
| Swin-Unet | W/SW-MSA, relative bias, shift/pad mask, merging, expanding, skip, 이진 분할 학습 | 원 논문 4단계 대신 2단계, 사전학습, stochastic depth, 의료 영상 실험·다중 장기 loss |

관련 원문/공식 구현:

- [ViT 논문, Method 및 Higher Resolution](https://arxiv.org/html/2010.11929v2)
- [Swin-Unet 논문, Architecture/Encoder/Decoder](https://arxiv.org/html/2105.05537v1)
- [Microsoft 공식 Swin Transformer 구현](https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py)

코드는 학습 목적에 맞게 새로 작성했습니다. 공식 구현의 특정 checkpoint와 state_dict가 호환된다고 가정하지 마세요.
