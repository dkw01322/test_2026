"""4색 × 4형태로 끝까지 실행하는 시험용 CLIP 축소 구현.
실행: python -m src.clip_scratch --epochs 30
외부 다운로드 없음. 원 CLIP의 백본/BPE는 재현하지 않는다. docs/clip_guide.md 참조.
"""
from __future__ import annotations
import argparse
import math
import random
import re
from pathlib import Path
from typing import Sequence
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class Tokenizer:
    """학습 캡션으로 어휘 구성, list[str] → LongTensor[N,L]. 원 CLIP BPE가 아니다.
    PAD=0/UNK=1/BOS=2/EOS=3. 길이를 잘라도 마지막 EOS는 보존한다.
    """
    PAD, UNK, BOS, EOS = 0, 1, 2, 3
    def __init__(self, captions: Sequence[str], max_length: int = 8):
        if max_length < 2:
            raise ValueError("max_length는 BOS/EOS를 포함하여 2 이상이어야 합니다.")
        self.max_length = max_length
        words = sorted({w for c in captions for w in self.words(c)})
        self.vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
        self.vocab.update({w: i + 4 for i, w in enumerate(words)})
    @staticmethod
    def words(text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("캡션은 문자열이어야 합니다.")
        return re.findall(r"\w+", text.lower())
    def __len__(self) -> int:
        return len(self.vocab)
    def __call__(self, captions: Sequence[str]) -> Tensor:
        if isinstance(captions, str):
            raise TypeError("문자열 하나가 아니라 list[str]를 전달하세요.")
        ids = torch.full((len(captions), self.max_length), self.PAD, dtype=torch.long)
        for i, caption in enumerate(captions):
            body = [self.vocab.get(w, self.UNK) for w in self.words(caption)]
            seq = [self.BOS] + body[:self.max_length - 2] + [self.EOS]
            ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return ids
    def state_dict(self) -> dict:
        return {"max_length": self.max_length, "vocab": dict(self.vocab)}
    @classmethod
    def from_state_dict(cls, state: dict) -> "Tokenizer":
        tok = cls([], max_length=int(state["max_length"]))
        tok.vocab = dict(state["vocab"])
        return tok


def prepare_images(images: Tensor | np.ndarray, layout: str | None = None) -> Tensor:
    """uint8 NHWC[0,255] 또는 float NCHW[0,1] → float32 NCHW.
    자동 모드는 위 계약만 허용. uint8 NCHW/float NHWC는 layout을 명시한다.
    크기가 제각각이면 먼저 resize한다. 값 범위로 /255 여부를 조용히 추측하지 않는다.
    """
    x = torch.as_tensor(images)
    if x.ndim != 4 or len(x) == 0:
        raise ValueError("비어 있지 않은 4차원 이미지 배치가 필요합니다.")
    if layout is None:
        layout = "NHWC" if x.dtype == torch.uint8 else "NCHW"
    if layout not in {"NCHW", "NHWC"}:
        raise ValueError("layout은 NCHW 또는 NHWC입니다.")
    if layout == "NHWC":
        if x.shape[-1] != 3:
            raise ValueError("NHWC 입력의 마지막 차원은 RGB=3이어야 합니다.")
        x = x.permute(0, 3, 1, 2)
    if x.shape[1] != 3 or min(x.shape[-2:]) < 8:
        raise ValueError("NCHW RGB 이미지이며 H,W는 8 이상이어야 합니다.")
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    elif x.is_floating_point():
        x = x.float()
    else:
        raise TypeError("입력 dtype은 uint8 또는 부동소수점이어야 합니다.")
    if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("정규화 후 픽셀은 유한한 [0,1] 값이어야 합니다.")
    return x.contiguous()


class ContrastiveModel(nn.Module):
    """CNN 이미지 인코더와 마스크 평균 텍스트 인코더를 같은 d차원으로 투영.
    텍스트 평균 풀링은 단어 순서를 구별하지 않는다. 원 CLIP Transformer/EOT와 다르다.
    """
    def __init__(self, vocab_size: int, embed_dim: int = 64, text_width: int = 48):
        super().__init__()
        if vocab_size < 4 or embed_dim < 1:
            raise ValueError("어휘/임베딩 차원을 확인하세요.")
        self.config = dict(vocab_size=vocab_size, embed_dim=embed_dim, text_width=text_width)
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Linear(128, embed_dim))
        self.token_embedding = nn.Embedding(vocab_size, text_width, padding_idx=Tokenizer.PAD)
        self.text_projection = nn.Sequential(nn.Linear(text_width, 96), nn.GELU(), nn.Linear(96, embed_dim))
        # exp(logit_scale)=1/temperature. 로그 파라미터를 학습하여 양수를 유지한다.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.history: list[dict] = []
    def encode_image(self, images: Tensor) -> Tensor:
        """정규화된 float NCHW → L2 정규화된 [N,d]."""
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError("encode_image에는 float NCHW RGB를 넣으세요.")
        return F.normalize(self.image_encoder(images), dim=-1)
    def encode_text(self, idx: Tensor) -> Tensor:
        """LongTensor[N,L] → [N,d]. PAD는 평균의 분자와 분모 모두에서 제외한다."""
        if idx.ndim != 2 or idx.dtype != torch.long:
            raise ValueError("encode_text에는 LongTensor[N,L]을 넣으세요.")
        valid = idx.ne(Tokenizer.PAD)
        if not valid.any(dim=1).all():
            raise ValueError("텍스트마다 최소 하나의 유효 토큰이 필요합니다.")
        embedded = self.token_embedding(idx)  # [N,L,text_width]
        pooled = (embedded * valid.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / valid.sum(dim=1, keepdim=True).clamp_min(1)
        return F.normalize(self.text_projection(pooled), dim=-1)
    def forward(self, images: Tensor, ids: Tensor) -> Tensor:
        """[N,3,H,W], [M,L] → 이미지 행 × 텍스트 열 logits[N,M]."""
        image_features = self.encode_image(images)
        text_features = self.encode_text(ids)
        return self.logit_scale.exp().clamp(max=100.0) * image_features @ text_features.T


def contrastive_loss(logits: Tensor, group_ids: Tensor | None = None) -> Tensor:
    """대칭 CE. group_ids=None은 대각선 정답. 있으면 같은 그룹을 모두 양성으로 처리.
    multi-positive는 각 행의 양성에 균등 target 확률을 주는 합성 데이터용 확장이다.
    반복 캡션에서 대각선만 정답이면 같은 설명의 다른 이미지/문장이 거짓 음성이 된다.
    """
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1] or len(logits) < 2:
        raise ValueError("학습 logits는 N>=2인 정방행렬이어야 합니다.")
    if group_ids is None:
        labels = torch.arange(len(logits), device=logits.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    if group_ids.shape != (len(logits),):
        raise ValueError("group_ids는 배치 길이 N의 1차원 텐서입니다.")
    group_ids = group_ids.to(logits.device)
    positives = group_ids[:, None].eq(group_ids[None, :]).to(logits.dtype)
    target_i = positives / positives.sum(dim=1, keepdim=True)
    target_t = positives.T / positives.T.sum(dim=1, keepdim=True)
    loss_i = -(target_i * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    loss_t = -(target_t * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
    return (loss_i + loss_t) / 2


def caption_group_ids(captions: Sequence[str]) -> Tensor:
    """같은 단어열의 캡션에 같은 번호. 동의어를 자동 인식하는 기능은 없다."""
    groups: dict[str, int] = {}
    result = []
    for c in captions:
        key = " ".join(Tokenizer.words(c))
        if key not in groups:
            groups[key] = len(groups)
        result.append(groups[key])
    return torch.tensor(result, dtype=torch.long)


@torch.no_grad()
def build_classifier(model: ContrastiveModel, tokenizer: Tokenizer,
                     categories: Sequence[str], templates: Sequence[str] = ("a {}",)) -> Tensor:
    """클래스별 텍스트 벡터를 열로 쌓은 [d,K] 반환. 예: ['red circle','blue square'].
    템플릿별 정규화 → 평균 → 재정규화. 템플릿 단어가 어휘에 있는지 확인할 것.
    """
    if not categories or not templates:
        raise ValueError("클래스와 템플릿은 비어 있으면 안 됩니다.")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    try:
        per_class = []
        for category in categories:
            prompts = [template.format(category) for template in templates]
            features = model.encode_text(tokenizer(prompts).to(device))
            per_class.append(F.normalize(features.mean(dim=0), dim=0))
        return torch.stack(per_class, dim=1)
    finally:
        model.train(was_training)


@torch.no_grad()
def predict(model: ContrastiveModel, images: Tensor | np.ndarray, classifier: Tensor,
            layout: str | None = None) -> tuple[Tensor, Tensor]:
    """(예측 인덱스[N], 클래스 logits[N,K])를 CPU 텐서로 반환."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    try:
        x = prepare_images(images, layout=layout).to(device)
        logits = model.logit_scale.exp().clamp(max=100) * model.encode_image(x) @ classifier.to(device)
        return logits.argmax(dim=1).cpu(), logits.cpu()
    finally:
        model.train(was_training)


def _split_train_validation(x: Tensor, captions: Sequence[str], seed: int):
    """각 캡션의 20%를 검증으로 분리. 한 개뿐인 캡션은 학습에 남긴다."""
    rng = random.Random(seed)
    grouped: dict[str, list[int]] = {}
    for i, c in enumerate(captions):
        grouped.setdefault(c, []).append(i)
    train, val = [], []
    for indices in grouped.values():
        rng.shuffle(indices)
        n_val = max(1, round(0.2 * len(indices))) if len(indices) > 1 else 0
        val += indices[:n_val]
        train += indices[n_val:]
    if len(train) < 2 or len(val) < 2:
        raise ValueError("자동 분할 표본이 부족합니다. validation_data를 명시하세요.")
    return x[train], [captions[i] for i in train], x[val], [captions[i] for i in val]


def train_model(train_x: Tensor | np.ndarray, train_captions: Sequence[str], tokenizer: Tokenizer,
                *, validation_data: tuple[Tensor | np.ndarray, Sequence[str]] | None = None,
                epochs: int = 30, batch_size: int = 64, lr: float = 2e-3,
                embed_dim: int = 64, loss_mode: str = "multi_positive", device: str = "cpu",
                checkpoint: str | Path | None = "outputs/clip_best.pt", patience: int = 12,
                seed: int = 7, verbose: bool = True) -> ContrastiveModel:
    """학습/검증/best 복구 후 eval 모델 반환. 필수 인자는 요청한 세 개이다.
    uint8 NHWC 또는 float NCHW, 이미지와 캡션 순서 일치 필수.
    validation_data 미지정 시 캡션별 20% 분리. 실제 연속 프레임은 세션 단위 외부분할 권장.
    """
    if len(train_x) != len(train_captions):
        raise ValueError("이미지와 캡션 개수가 다릅니다.")
    if epochs < 1 or batch_size < 2 or patience < 1 or lr <= 0:
        raise ValueError("epochs/patience>=1, batch_size>=2, lr>0 이어야 합니다.")
    if loss_mode not in {"diagonal", "multi_positive"}:
        raise ValueError("loss_mode는 diagonal 또는 multi_positive입니다.")
    torch.manual_seed(seed)
    x = prepare_images(train_x).cpu()
    captions = list(train_captions)
    if validation_data is None:
        x, captions, val_x, val_caps = _split_train_validation(x, captions, seed)
    else:
        val_x = prepare_images(validation_data[0]).cpu()
        val_caps = list(validation_data[1])
    if len(x) < 2 or len(val_x) < 2 or len(val_x) != len(val_caps):
        raise ValueError("학습/검증은 각각 두 쌍 이상이어야 합니다.")
    ids, val_ids = tokenizer(captions), tokenizer(val_caps)
    # 실제 토큰열이 같으면 같은 양성. UNK/길이 제한으로 다른 의미가 합쳐지면 어휘/길이부터 수정.
    groups = torch.unique(ids, dim=0, return_inverse=True)[1]
    val_groups = torch.unique(val_ids, dim=0, return_inverse=True)[1]
    dataset = TensorDataset(x, ids, groups)
    generator = torch.Generator().manual_seed(seed)
    # N=1 배치는 대조 신호가 없다. 마지막 하나만 생길 때 drop_last한다.
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator,
                        drop_last=len(dataset) % batch_size == 1)
    model = ContrastiveModel(len(tokenizer), embed_dim=embed_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_loss, stale, best_state = math.inf, 0, None
    val_x, val_ids, val_groups = val_x.to(device), val_ids.to(device), val_groups.to(device)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for images, token_ids, group in loader:
            images, token_ids, group = images.to(device), token_ids.to(device), group.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = contrastive_loss(model(images, token_ids), group if loss_mode == "multi_positive" else None)
            if not torch.isfinite(loss):
                raise FloatingPointError("loss가 NaN/Inf입니다. 입력과 logit_scale을 확인하세요.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            # 파라미터 자체 제한: clamp 밖에서 gradient가 끊긴 채 고정되는 것을 방지.
            with torch.no_grad():
                model.logit_scale.clamp_(max=math.log(100.0))
            loss_sum += loss.item() * len(images)
            count += len(images)
        model.eval()
        with torch.no_grad():
            val_loss = contrastive_loss(model(val_x, val_ids),
                                       val_groups if loss_mode == "multi_positive" else None).item()
        item = {"epoch": epoch, "train_loss": loss_sum / count, "val_loss": val_loss}
        history.append(item)
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(f"epoch={epoch:02d} train_loss={item['train_loss']:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_loss - 1e-5:
            best_loss, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint is not None:
                path = Path(checkpoint)
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": best_state, "config": model.config, "tokenizer": tokenizer.state_dict(),
                            "epoch": epoch, "val_loss": val_loss, "optimizer": optimizer.state_dict(),
                            "loss_mode": loss_mode}, path)
        else:
            stale += 1
            if stale >= patience:
                if verbose:
                    print(f"early stopping: epoch={epoch}, patience={patience}")
                break
    if best_state is None:
        raise RuntimeError("유효한 best 가중치가 없습니다.")
    model.load_state_dict(best_state)
    model.history = history
    model.eval()
    return model


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[ContrastiveModel, Tokenizer]:
    """구조/어휘/가중치를 함께 복원. 학습 재개 함수는 아니다."""
    payload = torch.load(path, map_location=device, weights_only=True)
    tokenizer = Tokenizer.from_state_dict(payload["tokenizer"])
    model = ContrastiveModel(**payload["config"]).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, tokenizer


COLORS = {"red": (225, 45, 45), "green": (45, 205, 70),
          "blue": (50, 95, 225), "yellow": (235, 205, 40)}
SHAPES = ("circle", "square", "triangle", "diamond")
CATEGORIES = [f"{color} {shape}" for color in COLORS for shape in SHAPES]


def make_shape_data(samples_per_class: int = 16, *, seed: int = 0, size: int = 32,
                    categories: Sequence[str] | None = None) -> tuple[np.ndarray, list[str], Tensor]:
    """seed별 위치/크기/배경이 다른 합성 데이터. 실데이터 성능 벤치마크는 아니다.
    반환: uint8[N,H,W,3], captions[N], 전체 CATEGORIES 기준 label[N].
    """
    if samples_per_class < 1 or size < 16:
        raise ValueError("samples_per_class>=1, size>=16이어야 합니다.")
    categories = list(categories) if categories is not None else CATEGORIES
    if not categories or any(c not in CATEGORIES for c in categories):
        raise ValueError("알려진 색-형태 조합을 하나 이상 선택하세요.")
    rng = np.random.default_rng(seed)
    images, captions, labels = [], [], []
    for category in categories:
        color, shape = category.split()
        for _ in range(samples_per_class):
            bg = int(rng.integers(5, 20))
            img = Image.new("RGB", (size, size), (bg, bg, bg))
            draw = ImageDraw.Draw(img)
            radius = int(rng.integers(max(3, size // 4), max(4, size // 3) + 1))
            cx, cy = map(int, size // 2 + rng.integers(-2, 3, size=2))
            box = [cx-radius, cy-radius, cx+radius, cy+radius]
            fill = tuple(int(np.clip(v + rng.integers(-10, 11), 0, 255)) for v in COLORS[color])
            if shape == "circle":
                draw.ellipse(box, fill=fill)
            elif shape == "square":
                draw.rectangle(box, fill=fill)
            elif shape == "triangle":
                draw.polygon([(cx, cy-radius), (cx-radius, cy+radius), (cx+radius, cy+radius)], fill=fill)
            else:
                draw.polygon([(cx, cy-radius), (cx-radius, cy), (cx, cy+radius), (cx+radius, cy)], fill=fill)
            noise = rng.integers(-3, 4, (size, size, 3))
            images.append(np.clip(np.asarray(img).astype(np.int16) + noise, 0, 255).astype(np.uint8))
            captions.append("a " + category)
            labels.append(CATEGORIES.index(category))
    return np.stack(images), captions, torch.tensor(labels, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples-per-class", type=int, default=16)
    parser.add_argument("--checkpoint", default="outputs/clip_best.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--loss-mode", choices=["diagonal", "multi_positive"], default="multi_positive")
    parser.add_argument("--holdout-compositions", action="store_true", help="4개 조합을 학습에서 제외하여 조합 일반화 평가")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    held_out = {"red circle", "green square", "blue triangle", "yellow diamond"} if args.holdout_compositions else set()
    train_categories = [c for c in CATEGORIES if c not in held_out]
    train_x, train_caps, _ = make_shape_data(args.samples_per_class, seed=100, categories=train_categories)
    val_x, val_caps, _ = make_shape_data(4, seed=200, categories=train_categories)
    test_x, _, test_y = make_shape_data(8, seed=300)
    tokenizer = Tokenizer(train_caps)
    model = train_model(train_x, train_caps, tokenizer, validation_data=(val_x, val_caps),
                        epochs=args.epochs, batch_size=args.batch_size, device=args.device,
                        checkpoint=args.checkpoint, loss_mode=args.loss_mode)
    predicted, _ = predict(model, test_x, build_classifier(model, tokenizer, CATEGORIES))
    print(f"all_16_categories_test_accuracy={predicted.eq(test_y).float().mean().item():.4f}")
    if held_out:
        mask = torch.tensor([CATEGORIES[int(y)] in held_out for y in test_y])
        print(f"heldout_composition_accuracy={predicted[mask].eq(test_y[mask]).float().mean().item():.4f}")
        print("미학습 조합 평가입니다. 새 개념/현실 이미지 일반화는 보장하지 않습니다.")
    else:
        print("관찰한 16개 조합의 새 이미지 평가이며, 새 클래스 zero-shot 성능은 아닙니다.")
    restored, restored_tok = load_checkpoint(args.checkpoint, args.device)
    restored_pred, restored_logits = predict(restored, test_x, build_classifier(restored, restored_tok, CATEGORIES))
    if not torch.equal(restored_pred, predicted) or not torch.isfinite(restored_logits).all():
        raise AssertionError("체크포인트 복원 후 결과를 확인하세요.")
    print(f"checkpoint_reload_ok=True model_training={model.training}")


if __name__ == "__main__":
    main()
