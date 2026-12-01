# 2교시 의사코드 작성 가이드 — YOLO v1 · CLIP

의사코드는 실제로 실행되는 완전한 Python과 다르다. 핵심은 **입력 규약, 처리 순서, 차원 변화, 학습 대상, 반환값**을 모호하지 않게 적는 것이다. 아래는 풀이 예시이며 새 문제를 내는 부분이 아니다. 실행 가능한 코드는 `src/`의 구현을 참고한다.

## 1. 답안을 쓰기 전 다섯 줄

1. **입력**: 자료형, 각 축의 의미, 값의 범위, 라벨 형식을 적는다.
2. **배치**: 한 샘플과 한 배치를 구분하고 마지막 작은 배치도 처리한다고 적는다.
3. **모델 출력**: 원시 값인지 확률인지, 어떤 축이 클래스·토큰·박스인지 정의한다.
4. **손실**: 예측과 정답의 대응 관계, 무시할 위치, reduction을 적는다.
5. **학습·반환**: zero_grad → forward → loss → backward → step, 검증·최적 모델 복원, 반환 형식을 적는다.

함수 이름을 정확히 기억하지 못하면 `이미지 특징을 추출한다` 같은 문장만 쓰기보다 `features = CNN(images)  # [N,Cf,Hf,Wf]`처럼 연산의 목적과 결과를 함께 표시한다. `reshape`만 반복해서 모양을 맞추면 값의 의미가 틀릴 수 있으므로 축 순서도 쓴다.

## 2. YOLO v1: 데이터부터 손실까지

### 먼저 선언할 규약

| 기호·변수 | 규약 |
|---|---|
| `N` | 현재 배치 샘플 수. 설정된 최대 batch size와 다를 수 있음 |
| `S` | 격자의 한 변 크기 |
| `K` | 셀당 박스 예측기 수. 배치 크기와 혼동을 피하려고 B 대신 K 사용 |
| `C` | 클래스 수 |
| `images` | float32 `[N,3,H,W]`, RGB, 예시에서는 0~1 |
| 한 이미지의 labels | `[M,5]`: `class_id, cx, cy, w, h`; 좌표는 전체 이미지 기준 0~1 |
| `pred` | `[N,S,S,K*5+C]`; 앞은 K개 `(x,y,w,h,confidence)`, 뒤는 셀별 클래스 값 |

마지막 축의 물리적 순서는 구현에서 정한 규약이다. 클래스가 앞에 있는 구현도 가능하므로 **head·손실·decode를 같은 순서로 맞추는 것**이 중요하다. YOLO v1의 클래스 표현은 셀별이며 여기서는 박스마다 클래스 벡터를 복제해 출력하지 않는다.

### 예시 A: 입력과 타깃 인코딩

```python
# 의사코드: 모든 단계에서 값의 의미를 보존한다.
image = read_rgb(path)                       # uint8 [H0,W0,3]
labels = read_labels(label_path)             # [M,5], class/cx/cy/w/h
image, labels = paired_geometric_transform(image, labels)
# resize/crop/flip을 했다면 박스도 같은 기하 변환을 적용한다.
image = to_float_chw(image) / 255.0           # float32 [3,H,W]

# 각 이미지의 물체 수가 다르므로 라벨은 리스트로 보관한다.
images, labels_list = collate(batch)          # [N,3,H,W], 길이 N의 list
N = images.shape[0]

target_box = zeros(N, S, S, 4)                # 셀 안 x,y와 전체 이미지 w,h
target_cls = zeros(N, S, S, C)                # one-hot
object_mask = zeros_bool(N, S, S)

for n, labels in enumerate(labels_list):
    for class_id, cx, cy, w, h in labels:
        check_class_and_valid_box(class_id, cx, cy, w, h)
        col = min(floor(cx * S), S - 1)
        row = min(floor(cy * S), S - 1)
        # 이 의사코드는 같은 셀에 여러 GT가 있으면 오류를 보고하는 정책이다.
        # 다른 정책을 사용한다면 기존 정답을 덮어쓰는 조건까지 명시해야 한다.
        assert not object_mask[n,row,col], "한 셀에 여러 GT: 충돌 정책 필요"
        target_box[n,row,col] = [cx*S-col, cy*S-row, w, h]
        target_cls[n,row,col,class_id] = 1
        object_mask[n,row,col] = True
```

전체 이미지 기준 `cx, cy`를 그대로 셀 내부 좌표와 비교하면 손실의 의미가 달라진다. x는 열, y는 행이다. 객체가 없는 이미지도 유효한 입력이며, 좌표·클래스 손실 대신 배경 confidence 학습에 참여할 수 있다.

### 예시 B: head와 학습 손실

```python
features = backbone(images)                 # [N,F,Hf,Wf]
features = adaptive_pool(features, (S,S))    # [N,F,S,S], 축소 모델의 선택
raw = head_1x1(features)                     # [N,K*5+C,S,S]
pred = permute(raw, (0,2,3,1))               # [N,S,S,K*5+C]
assert pred.shape == (N,S,S,K*5+C)

box_raw = pred[..., :K*5].reshape(N,S,S,K,5)
cls_raw = pred[..., K*5:]                    # [N,S,S,C]
box_xywh, confidence, class_values = apply_defined_activations(box_raw, cls_raw)
# 활성화는 구현 규약에 따른다. 원 논문의 출력 설계와 시험용 변형을 구별한다.

pred_xyxy = decode_to_image_xyxy(box_xywh)   # [N,S,S,K,4]
gt_xyxy = decode_to_image_xyxy(target_box)   # [N,S,S,4]
iou = IoU(pred_xyxy, gt_xyxy[...,None,:])    # [N,S,S,K]
responsible = one_hot(argmax(iou, axis=-1), K) & object_mask[...,None]

coord = sum_only_responsible(
    squared_error(pred_xy, gt_xy)
    + squared_error(sqrt(clamp_min(pred_wh, eps)), sqrt(gt_wh))
)
obj = sum_only_responsible(squared_error(confidence, stop_gradient(iou)))
noobj = sum_only_nonresponsible(squared_error(confidence, 0))
cls = sum_only_object_cells(squared_error(class_values, target_cls))
loss = (lambda_coord*coord + obj + lambda_noobj*noobj + cls) / N

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

원 논문 v1은 여러 항을 가진 제곱오차 목적을 사용한다. 임의로 모든 항을 CE로 바꾸어 놓고 “원 논문 그대로”라고 설명하지 않는다. 여기서 `nonresponsible`은 예제에서 정의한 배경 confidence 적용 정책이며, 출제 코드의 마스크 정의를 우선 확인한다. 최종 검출은 박스를 이미지 좌표로 복원하고 confidence와 클래스 값을 결합한 뒤 임계값·NMS를 적용한다.

### 주어진 오류 메시지를 읽는 순서

```text
view target: [64,4,4,2,5]  → 필요한 원소 수 10,240
actual input size: 13,312 → 64×4×4×13과 일치
```

이 값은 해당 텐서가 셀마다 13개 원소를 가진 상황과 양립한다. 예를 들어 `K=2,C=3`이면 전체 출력 길이가 13이다. **그러나 오류 한 줄만으로 클래스 수나 원인을 확정할 수는 없다.** 실제 `pred.shape`, 잘라낸 텐서의 `shape`, 런타임 `S/K/C`, head 출력 순서를 확인해야 한다. 이미 `[N,S,S,13]`인 텐서에서 정확히 마지막 축의 앞 10개를 잘랐다면 그 slice는 셀당 10개여야 하므로, slicing 시점의 layout이나 변수 값이 설명과 다른지도 확인한다.

```python
print(images.shape, pred.shape, S, K, C)
box_part = pred[..., :K*5]
print(box_part.shape, box_part.numel())
assert pred.ndim == 4
assert pred.shape[-1] == K*5 + C
assert box_part.numel() == N*S*S*K*5
```

단순히 `view`의 숫자를 13에 맞추면 박스의 의미가 깨질 수 있다. head와 target의 계약을 먼저 복원한다.

## 3. CLIP: 짝을 학습하고 텍스트로 분류 기준 만들기

### 먼저 선언할 규약

| 변수·함수 | 입력 → 출력 |
|---|---|
| `tokenizer(captions)` | `list[str]` → long `[N,L]` |
| `encode_image(images)` | float `[N,3,H,W]` → float `[N,d]` |
| `encode_text(ids)` | long `[N,L]` → float `[N,d]` |
| `forward(images, ids)` | 이미지·텍스트 쌍 → float `[N,N]` 유사도 logits |
| `build_classifier` | 후보 문장 K개 → 정규화된 텍스트 벡터를 열로 배치한 `[d,K]` |
| 분류 결과 | `[N,d] @ [d,K]` → `[N,K]`, 각 행의 최대값 인덱스 |

여기서 batch의 N과 후보 클래스 K는 다른 수다. 학습 손실의 정답 `arange(N)`은 **배치에서 짝의 위치**이지 색상·형태 클래스 ID가 아니다.

### 예시 A: 토크나이저와 인코더

```python
def tokenizer(captions):
    result = full((len(captions), max_length), PAD_ID, dtype=long)
    for i, sentence in enumerate(captions):
        words = split_and_normalize(sentence)
        ids = [BOS_ID] + [vocab.get(w, UNK_ID) for w in words]
        ids = ids[:max_length-1] + [EOS_ID]   # 잘라도 EOS는 남긴다.
        result[i, :len(ids)] = ids
    return result

def encode_image(images):
    features = small_cnn(images)             # [N,F,Hf,Wf]
    pooled = mean(features, axes=(-2,-1))      # [N,F]
    return image_projection(pooled)          # [N,d]

def encode_text(ids):
    valid = ids != PAD_ID                    # [N,L]
    embeddings = token_embedding(ids)        # [N,L,e]
    features = text_encoder(embeddings, padding_mask=~valid)
    pooled = masked_mean(features, valid)     # [N,e], padding을 평균에 넣지 않는다.
    return text_projection(pooled)           # [N,d]
```

위 텍스트 pooling은 시험용 축소 모델의 예다. 원 CLIP의 텍스트 Transformer는 EOT 위치 표현을 사용하는 등 세부 설계가 다르다. 주어진 문제에서 EOS/EOT pooling을 요구하면 그 규약을 따른다. 토크나이저는 훈련에서 구축·고정하고, 평가 때 새 단어가 나와도 모델 임베딩 크기를 임의로 바꾸지 않는다.

### 예시 B: contrastive forward와 학습

```python
def forward(images, ids):
    image_z = l2_normalize(encode_image(images), axis=-1)  # [N,d]
    text_z = l2_normalize(encode_text(ids), axis=-1)       # [N,d]
    scale = exp(logit_scale)                 # 양수인 학습 가능한 배율
    return scale * (image_z @ transpose(text_z))          # [N,N]

def train_model(train_x, train_captions, tokenizer):
    model = ContrastiveModel(...).to(device)
    optimizer = Adam(model.parameters(), lr=...)
    for epoch in range(epochs):
        model.train()
        for images, captions in paired_batches(train_x, train_captions):
            ids = tokenizer(captions).to(device)
            logits = model(images.to(device), ids)
            target = arange(len(images), device=device)  # 마지막 작은 배치도 처리
            loss = (cross_entropy(logits, target)
                    + cross_entropy(transpose(logits), target)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        validate_and_save_best_checkpoint(model)
    restore_best_checkpoint(model)
    model.eval()
    return model
```

CE에는 softmax 이전 logits를 전달한다. 이미지와 캡션은 같은 인덱스로 함께 섞는다. 같은 “red circle” 캡션이 여러 번 나오는 작은 데이터에서는 서로 다른 정답 이미지·문장 조합을 음성으로 몰아내는 문제가 생길 수 있다. 출제 조건이 허용하면 같은 의미의 쌍을 양성 집합으로 처리하는 손실을 사용하고, 어떤 기준으로 동일 의미를 정의했는지 적는다.

### 예시 C: 후보 텍스트 분류기

```python
def build_classifier(model, tokenizer, categories):
    # categories의 순서가 최종 클래스 인덱스의 순서다.
    model.eval()
    with no_grad():
        prompts = [f"a {name}" for name in categories]
        ids = tokenizer(prompts).to(device)
        text_z = l2_normalize(model.encode_text(ids), axis=-1)  # [K,d]
        classifier = transpose(text_z)       # [d,K], 클래스마다 한 열
    return classifier                       # 실제 구현과 같은 반환 규약

def classify(model, images, classifier):
    model.eval()
    with no_grad():
        image_z = l2_normalize(model.encode_image(images), axis=-1)
        scores = image_z @ classifier        # [N,d] @ [d,K] → [N,K]
        predicted = argmax(scores, axis=-1)       # [N]
    return predicted, scores
```

클래스별 여러 prompt를 쓸 때는 각 텍스트 임베딩을 정규화하고 클래스별 평균을 낸 뒤 다시 정규화하는 방식을 명시할 수 있다. 같은 16개 색·형태 조합으로 학습하고 같은 16개를 평가했다면 “텍스트 기반 분류 방식의 구현”은 확인했지만 **보지 못한 조합에 대한 일반화까지 검증한 것은 아니다**. 조합 일반화를 보려면 일부 조합을 훈련에서 제외한 별도 평가가 필요하다.

## 4. 연결부 문제가 나오면 추가로 적을 내용

```python
vision_tokens = image_backbone(images)       # [N,P,Dv]
visual_prefix = connector(vision_tokens)     # [N,Q,Dl]
text_embeddings = language_embedding(text_ids)
inputs = concat(visual_prefix, text_embeddings, axis=1)
labels = concat(ignore_labels_for_visual_and_prompt, answer_labels)
logits = frozen_language_model(inputs, causal_mask, padding_mask)
loss = shifted_next_token_cross_entropy(logits, labels, ignore_index=-100)
loss.backward()                             # connector까지 기울기가 도달해야 한다.
```

언어 모델의 파라미터를 동결하는 것과 forward 전체에 `no_grad()`를 쓰는 것은 다르다. 연결부를 학습할 때는 동결된 언어 모델을 통해 입력 방향으로 미분해야 한다. 이미지·prompt·padding은 정답 예측 손실에서 제외하고, 다음 토큰 예측의 한 칸 이동을 빠뜨리지 않는다. Qwen·InternVL 전체를 구현하라는 것인지, 제공된 모델의 연결부만 작성하라는 것인지는 출제 규약으로 구분한다.

## 근거 자료

- [YOLO v1 원 논문: Unified Detection / Training](https://arxiv.org/abs/1506.02640)
- [CLIP 원 논문](https://arxiv.org/abs/2103.00020)
- [CLIP 공식 모델 구현](https://github.com/openai/CLIP/blob/main/clip/model.py)
- [PyTorch CrossEntropyLoss: raw logits와 클래스 인덱스 규약](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

의사코드의 자료형·인터페이스는 이 학습 자료에서 정한 예시다. 원 논문의 알고리즘 개념과 예시 구현의 편의상 선택을 구별하여 읽는다.
