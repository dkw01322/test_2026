"""InternVL 계열의 타일 전처리/공간 압축/연결부 학습을 위한 독립 실행 예제.

실행: python -m src.internvl_connector --epochs 20
실제 InternVL3.5의 가중치, LLM, Cascade RL, ViCO를 재현하는 파일은 아니다.
제공된 비전 백본과 텍스트 표현 사이의 연결부를 학습하는 시험 상황을 다룬다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def choose_tile_grid(width: int, height: int, tile_size: int = 32,
                     max_tiles: int = 6) -> tuple[int, int]:
    """가로/세로 비율이 가까운 (열, 행) 선택. 동률이면 원본 해상도를 고려한다.

    썸네일은 max_tiles에 포함되지 않는다. 예: 2×1 타일 + 썸네일 = 3개.
    공식 전처리의 비율 우선 방식을 참고한 작은 구현이며 타이브레이크를 명시했다.
    """
    if min(width, height, tile_size, max_tiles) <= 0:
        raise ValueError("크기와 max_tiles는 양수여야 합니다.")
    grids = sorted(((cols, rows) for cols in range(1, max_tiles + 1)
                    for rows in range(1, max_tiles + 1) if cols * rows <= max_tiles),
                   key=lambda item: (item[0] * item[1], item[0], item[1]))
    best, best_error = (1, 1), float("inf")
    for cols, rows in grids:
        error = abs(width / height - cols / rows)
        if error < best_error - 1e-12:
            best, best_error = (cols, rows), error
        elif abs(error - best_error) <= 1e-12:
            if width * height > 0.5 * tile_size * tile_size * cols * rows:
                best = (cols, rows)
    return best


def dynamic_tiles(image: Image.Image, tile_size: int = 32, max_tiles: int = 6,
                  thumbnail: bool = True) -> tuple[Tensor, tuple[int, int]]:
    """PIL 이미지 → (T,3,H,W) float32 [0,1], (열,행).

    순서는 행 우선: 좌상단 → 우상단 → 다음 행. 마지막에 전체 썸네일을 추가한다.
    외부 백본 사용 시 그 백본의 mean/std 정규화는 이 함수 다음에 적용한다.
    """
    image = image.convert("RGB")
    cols, rows = choose_tile_grid(*image.size, tile_size, max_tiles)
    resized = image.resize((cols * tile_size, rows * tile_size), Image.Resampling.BICUBIC)
    pieces = [resized.crop((x * tile_size, y * tile_size,
                           (x + 1) * tile_size, (y + 1) * tile_size))
              for y in range(rows) for x in range(cols)]
    if thumbnail and len(pieces) > 1:
        pieces.append(image.resize((tile_size, tile_size), Image.Resampling.BICUBIC))
    tensors = [torch.from_numpy(np.array(piece, dtype=np.uint8).copy())
               .permute(2, 0, 1).float().div(255) for piece in pieces]
    return torch.stack(tensors), (cols, rows)


def spatial_to_channels(x: Tensor, factor: int = 2) -> Tensor:
    """(T,H,W,C) → (T,H/r,W/r,C*r*r); 위치를 버리지 않고 채널에 모은다.

    채널 순서: (블록 내부 행, 블록 내부 열, 기존 채널).
    r=2이면 TL, TR, BL, BR. InternVL ps_version='v2'의 공간 순서에 대응한다.
    F.pixel_shuffle은 반대 방향 연산이므로 그대로 대체하면 안 된다.
    """
    if x.ndim != 4 or factor < 1:
        raise ValueError("x는 THWC, factor는 양수여야 합니다.")
    t, h, w, c = x.shape
    if h % factor or w % factor:
        raise ValueError("토큰 격자의 H/W는 압축 배수로 나누어져야 합니다.")
    return (x.reshape(t, h // factor, factor, w // factor, factor, c)
            .permute(0, 1, 3, 2, 4, 5).reshape(t, h // factor, w // factor, c * factor**2))


def pad_token_sequences(sequences: list[Tensor]) -> tuple[Tensor, Tensor]:
    """서로 다른 (L_i,D) → (B,L_max,D), valid(B,L_max). True=유효 토큰."""
    if not sequences or any(x.ndim != 2 or x.shape[0] == 0 for x in sequences):
        raise ValueError("비어 있지 않은 2차원 토큰 시퀀스가 필요합니다.")
    if len({x.shape[1] for x in sequences}) != 1:
        raise ValueError("모든 시퀀스의 D가 같아야 합니다.")
    padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor([len(x) for x in sequences], device=padded.device)
    mask = torch.arange(padded.shape[1], device=padded.device)[None] < lengths[:, None]
    return padded, mask


def masked_mean(tokens: Tensor, valid: Tensor) -> Tensor:
    """패딩을 제외한 평균. 유효 토큰 없는 표본은 오류로 처리한다."""
    if tokens.ndim != 3 or valid.shape != tokens.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("tokens=(B,L,D), valid=(B,L) bool이어야 합니다.")
    if (~valid.any(dim=1)).any():
        raise ValueError("각 표본에는 적어도 한 개의 유효 토큰이 필요합니다.")
    safe = torch.where(valid[..., None], tokens, torch.zeros_like(tokens))
    return safe.sum(1) / valid.sum(1, keepdim=True)


class ToyFrozenVision(nn.Module):
    """다운로드 없이 사용할 제공 백본 대역. 학습된 InternViT가 아니다.

    (T,3,H,W) → (T,H/4,W/4,8). 평균 RGB/제곱/평균밝기/상수 특징을 반환한다.
    교체 백본도 THWC를 반환하게 어댑터를 작성하고 CLS 토큰은 먼저 제거한다.
    """
    out_channels = 8

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError("images는 float TCHW RGB여야 합니다.")
        rgb = F.avg_pool2d(images, 4, 4).permute(0, 2, 3, 1)
        return torch.cat((rgb, rgb.square(), rgb.mean(-1, keepdim=True),
                          torch.ones_like(rgb[..., :1])), dim=-1)


class InternVLConnector(nn.Module):
    """공간 압축 + LN + 2층 MLP. 별도 r=2/r=4 분기가 있으므로 각각 학습해야 한다."""
    def __init__(self, vision_dim: int = 8, language_dim: int = 16):
        super().__init__()
        self.vision_dim, self.language_dim = vision_dim, language_dim
        self.projectors = nn.ModuleDict({str(r): nn.Sequential(
            nn.LayerNorm(vision_dim * r * r),
            nn.Linear(vision_dim * r * r, language_dim), nn.GELU(),
            nn.Linear(language_dim, language_dim)) for r in (2, 4)})

    def forward(self, features: Tensor, factor: int = 2) -> Tensor:
        if str(factor) not in self.projectors or features.shape[-1] != self.vision_dim:
            raise ValueError("factor는 2/4이며 마지막 차원은 vision_dim이어야 합니다.")
        compressed = spatial_to_channels(features, factor)
        return self.projectors[str(factor)](compressed).flatten(1, 2)


class IllustrativeRouter(nn.Module):
    """학습 가능한 타일별 2분류기. 0→강한압축 r=4, 1→기본압축 r=2.

    forward는 logits만 반환한다. 교사 라벨을 주어 CE로 학습할 수 있다.
    원 논문의 ViCO 응답분포 KL과 동적 임계값으로 라벨을 만드는 과정은 미포함이다.
    """
    def __init__(self, vision_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(vision_dim), nn.Linear(vision_dim, 2))

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features.mean((1, 2)))


class TiledBridge(nn.Module):
    """가변 타일 수의 이미지 배치 → 패딩된 시각 토큰. 백본은 항상 고정/eval."""
    def __init__(self, backbone: nn.Module | None = None, vision_dim: int = 8,
                 language_dim: int = 16):
        super().__init__()
        self.backbone = backbone if backbone is not None else ToyFrozenVision()
        self.connector = InternVLConnector(vision_dim, language_dim)
        self.backbone.requires_grad_(False).eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # 동결했더라도 train() 호출 시 Dropout/BN 상태를 별도로 고정해야 한다.
        return self

    def forward(self, tiles_per_image: list[Tensor], factor: int = 2,
                route_labels: list[Tensor] | None = None) -> tuple[Tensor, Tensor]:
        sequences = []
        if route_labels is not None and len(route_labels) != len(tiles_per_image):
            raise ValueError("route_labels 표본 수가 이미지 수와 다릅니다.")
        for idx, tiles in enumerate(tiles_per_image):
            with torch.no_grad():  # 비전 백본만 고정: connector는 반드시 이 블록 바깥.
                features = self.backbone(tiles)
            if route_labels is None:
                tokens = self.connector(features, factor).flatten(0, 1)
            else:
                labels = route_labels[idx]
                if labels.shape != (len(tiles),) or not ((labels == 0) | (labels == 1)).all():
                    raise ValueError("타일마다 0 또는 1의 route label이 필요합니다.")
                # 분기 후에도 원래 타일 순서를 유지한다. 별도 그룹 정렬 후 그냥 붙이면 틀린다.
                tokens = torch.cat([self.connector(features[k:k + 1],
                                  2 if int(labels[k]) else 4)[0] for k in range(len(tiles))])
            sequences.append(tokens)
        return pad_token_sequences(sequences)


COLORS = torch.tensor([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1],
                       [0.1, 0.1, 0.9], [0.9, 0.9, 0.1]])
COLOR_NAMES = ["red", "green", "blue", "yellow"]


def make_alignment_data(count: int, seed: int) -> tuple[list[Tensor], Tensor]:
    """타일 수가 1~3개로 다른 색상 데이터. 텍스트 대역은 4개 색의 고정 one-hot."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.arange(count) % 4
    images = []
    for i, label in enumerate(labels):
        tiles = COLORS[label][None, :, None, None].expand(1 + i % 3, 3, 32, 32)
        noise = torch.randn(tiles.shape, generator=g) * 0.035
        images.append((tiles + noise).clamp(0, 1))
    return images, labels


def alignment_metrics(model: TiledBridge, samples: list[Tensor], labels: Tensor,
                      text_features: Tensor, factor: int = 2) -> tuple[Tensor, Tensor]:
    tokens, valid = model(samples, factor)
    image_features = F.normalize(masked_mean(tokens, valid), dim=-1)
    text_features = F.normalize(text_features, dim=-1)
    logits = image_features @ text_features.T * 10
    return F.cross_entropy(logits, labels), logits.argmax(-1).eq(labels).float().mean()


def train_demo(epochs: int = 20, checkpoint: str | Path = "artifacts/internvl_bridge.pt",
               seed: int = 17, verbose: bool = True) -> tuple[TiledBridge, list[dict]]:
    """두 압축 분기를 번갈아 학습, 두 분기 평균 검증 손실로 best 저장/복원."""
    if epochs < 1:
        raise ValueError("epochs는 1 이상이어야 합니다.")
    torch.manual_seed(seed)
    model = TiledBridge()
    # 제공된 텍스트 백본이 반환하는 특징의 대역. 학습 대상에 포함하지 않는다.
    text_features = F.pad(torch.eye(4), (0, 12))
    train_x, train_y = make_alignment_data(32, seed + 1)
    val_x, val_y = make_alignment_data(16, seed + 2)
    optimizer = torch.optim.Adam(model.connector.parameters(), lr=0.01)
    best, history = float("inf"), []
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = [alignment_metrics(model, train_x, train_y, text_features, r)[0] for r in (2, 4)]
        loss = sum(losses) / 2
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pairs = [alignment_metrics(model, val_x, val_y, text_features, r) for r in (2, 4)]
            val_loss = float(sum(p[0] for p in pairs) / 2)
            val_acc = float(sum(p[1] for p in pairs) / 2)
        row = {"epoch": epoch, "train_loss": float(loss.detach()),
               "val_loss": val_loss, "val_accuracy": val_acc}
        history.append(row)
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "text_features": text_features,
                        "vision_dim": 8, "language_dim": 16,
                        "epoch": epoch, "val_loss": best}, checkpoint)
        if verbose:
            print(f"epoch={epoch:02d} train={row['train_loss']:.4f} val={val_loss:.4f} acc={val_acc:.3f}")
    restored, _ = load_bridge(checkpoint)
    return restored, history


def load_bridge(checkpoint: str | Path) -> tuple[TiledBridge, Tensor]:
    """이 파일의 toy 백본용 복원. 외부 백본은 같은 구조를 먼저 생성해야 한다."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = TiledBridge(vision_dim=state["vision_dim"], language_dim=state["language_dim"])
    model.load_state_dict(state["model"])
    return model.eval(), state["text_features"]


@torch.no_grad()
def predict_color(model: TiledBridge, tiles_per_image: list[Tensor],
                  text_features: Tensor, factor: int = 2) -> Tensor:
    model.eval()
    tokens, valid = model(tiles_per_image, factor)
    return (F.normalize(masked_mean(tokens, valid), dim=-1)
            @ F.normalize(text_features, dim=-1).T).argmax(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--checkpoint", default="artifacts/internvl_bridge.pt")
    parser.add_argument("--image", help="학습 후 분류할 실제 이미지. 색상 toy 모델의 용도를 넘지 않습니다.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train_demo(args.epochs, args.checkpoint)
    model, text_features = load_bridge(args.checkpoint)
    test_x, test_y = make_alignment_data(20, 10000)
    prediction = predict_color(model, test_x, text_features)
    print(f"reload test_accuracy={prediction.eq(test_y).float().mean():.3f}")
    if args.image:
        with Image.open(args.image) as image:
            tiles, grid = dynamic_tiles(image)
        print("grid=", grid, "tile_count=", len(tiles),
              "color=", COLOR_NAMES[int(predict_color(model, [tiles], text_features)[0])])


if __name__ == "__main__":
    main()
