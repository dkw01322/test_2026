"""제공된 시각/언어 백본 위의 행동 헤드 학습: 연속 회귀와 이산 분류 두 경로.

실행: python -m src.vla_head --epochs 25 --mode both
실제 로봇 구동 코드는 없으며 합성 행동 라벨로 배선/손실/저장/복원을 검증한다.
OpenVLA 자체의 LLM/행동 토큰 vocabulary를 재현하는 모델은 아니다.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def expanded_valid(valid: Tensor, shape: torch.Size) -> Tensor:
    """(B,H) 또는 (B,H,A) 유효 마스크를 (B,H,A)로 정렬."""
    if valid.dtype != torch.bool:
        raise ValueError("valid는 bool이어야 합니다.")
    if valid.ndim == 2:
        valid = valid[..., None]
    try:
        return torch.broadcast_to(valid, shape)
    except RuntimeError as error:
        raise ValueError("valid는 행동 텐서와 broadcast 가능해야 합니다.") from error


class ActionNormalizer(nn.Module):
    """훈련 데이터의 차원별 최소/최대를 [-1,1]로 변환한다.

    fit은 훈련 데이터에만 한 번 호출한다. 검증/시험 시 저장된 통계를 재사용한다.
    상수 차원은 scale=1로 두고 역변환 시 원래 상수값으로 복원한다.
    연속 경로에서는 범위 밖 값도 허용한다. 이산화 경로만 [-1,1]로 clip한다.
    """
    def __init__(self, action_dim: int):
        super().__init__()
        self.register_buffer("center", torch.zeros(action_dim))
        self.register_buffer("scale", torch.ones(action_dim))
        self.register_buffer("constant", torch.zeros(action_dim, dtype=torch.bool))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, actions: Tensor, valid: Tensor) -> "ActionNormalizer":
        if actions.ndim != 3 or actions.shape[-1] != self.center.numel():
            raise ValueError("actions는 (B,H,A)여야 합니다.")
        mask = expanded_valid(valid, actions.shape)
        if not mask.any((0, 1)).all() or not torch.isfinite(actions[mask]).all():
            raise ValueError("모든 행동 차원에 유한한 훈련값이 하나 이상 있어야 합니다.")
        low = torch.where(mask, actions, torch.inf).amin((0, 1))
        high = torch.where(mask, actions, -torch.inf).amax((0, 1))
        span = (high - low) / 2
        self.center.copy_((high + low) / 2)
        self.constant.copy_(span < 1e-8)
        self.scale.copy_(torch.where(self.constant, torch.ones_like(span), span))
        self.fitted.fill_(True)
        return self

    def normalize(self, actions: Tensor) -> Tensor:
        if not bool(self.fitted):
            raise RuntimeError("훈련 데이터로 fit을 먼저 실행해야 합니다.")
        return (actions - self.center) / self.scale

    def denormalize(self, normalized: Tensor) -> Tensor:
        if not bool(self.fitted):
            raise RuntimeError("훈련 데이터로 fit을 먼저 실행해야 합니다.")
        value = normalized * self.scale + self.center
        return torch.where(self.constant, self.center, value)


def masked_action_mse(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """유효 행동 원소 수로 나눈 MSE. padding target=NaN도 손실에 전파되지 않는다."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("prediction/target은 같은 (B,H,A)여야 합니다.")
    mask = expanded_valid(valid, target.shape)
    if not torch.isfinite(target[mask]).all() or not torch.isfinite(prediction[mask]).all():
        raise ValueError("유효 위치의 prediction/target은 유한해야 합니다.")
    # NaN*0은 NaN이므로 곱셈 마스킹 전에 안전한 값으로 대체한다.
    error = torch.where(mask, prediction, 0) - torch.where(mask, target, 0)
    return error.square().sum() / mask.sum().clamp_min(1)


def quantize_actions(normalized: Tensor, bins: int = 32) -> Tensor:
    """[-1,1]을 균등한 bins개 구간으로 분류. +1은 마지막 bin에 포함."""
    if bins < 2 or not torch.isfinite(normalized).all():
        raise ValueError("bins>=2이며 입력은 유한해야 합니다. padding은 먼저 0으로 바꾸세요.")
    return (((normalized.clamp(-1, 1) + 1) / 2 * bins).floor().long()).clamp(0, bins - 1)


def dequantize_actions(indices: Tensor, bins: int = 32) -> Tensor:
    """구간 중앙값 복원. 따라서 양 끝 값도 양 끝 구간의 중앙으로 양자화된다."""
    if bins < 2 or ((indices < 0) | (indices >= bins)).any():
        raise ValueError("유효한 bin index가 필요합니다.")
    return (indices.float() + 0.5) / bins * 2 - 1


def masked_action_ce(logits: Tensor, target_bins: Tensor, valid: Tensor) -> Tensor:
    """logits=(B,H,A,K), target_bins=(B,H,A). 빈 마스크는 미분 가능한 0."""
    if logits.ndim != 4 or logits.shape[:-1] != target_bins.shape or target_bins.dtype != torch.long:
        raise ValueError("logits=(B,H,A,K), target_bins=(B,H,A) long이어야 합니다.")
    mask = expanded_valid(valid, target_bins.shape)
    if not mask.any():
        return logits.sum() * 0
    # 유효 위치만 선택하므로 padding의 -100 등은 CE에 들어가지 않는다.
    return F.cross_entropy(logits[mask], target_bins[mask])


class ToyVisionBackbone(nn.Module):
    """RGB 평균/표준편차 6차원 특징. 사전학습 백본을 대신하는 결정적 대역."""
    out_dim = 6

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images는 RGB (B,3,H,W)여야 합니다.")
        return torch.cat((images.mean((2, 3)), images.std((2, 3), unbiased=False)), dim=-1)


class ToyLanguageBackbone(nn.Module):
    """명령 0/1의 고정 임베딩. 실제 LLM으로 교체 시 masked pooling 특징을 반환한다."""
    out_dim = 2

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.eye(2), freeze=True)

    def forward(self, instruction_ids: Tensor) -> Tensor:
        return self.embedding(instruction_ids)


class ActionPolicy(nn.Module):
    """고정 백본 → 연결 MLP → 미래 H 스텝의 행동 A개.

    continuous 출력 (B,H,A), discrete 출력 (B,H,A,K).
    discrete는 각 행동 원소를 병렬 분류한다. LLM의 자기회귀 행동 토큰 생성은 아니다.
    외부 backbone: vision(images)->(B,Dv), language(ids)->(B,Dt) 규약을 맞춘다.
    """
    def __init__(self, horizon: int = 4, action_dim: int = 3, mode: str = "continuous",
                 bins: int = 32, vision: nn.Module | None = None,
                 language: nn.Module | None = None, vision_dim: int = 6, language_dim: int = 2):
        super().__init__()
        if mode not in ("continuous", "discrete") or min(horizon, action_dim) < 1:
            raise ValueError("유효한 mode/horizon/action_dim이 필요합니다.")
        self.horizon, self.action_dim, self.mode, self.bins = horizon, action_dim, mode, bins
        self.vision = vision if vision is not None else ToyVisionBackbone()
        self.language = language if language is not None else ToyLanguageBackbone()
        self.vision.requires_grad_(False).eval()
        self.language.requires_grad_(False).eval()
        output_dim = horizon * action_dim * (bins if mode == "discrete" else 1)
        self.head = nn.Sequential(nn.Linear(vision_dim + language_dim, 64), nn.ReLU(),
                                  nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, output_dim))

    def train(self, mode: bool = True):
        super().train(mode)
        self.vision.eval()
        self.language.eval()
        return self

    def forward(self, images: Tensor, instruction_ids: Tensor) -> Tensor:
        with torch.no_grad():
            features = torch.cat((self.vision(images), self.language(instruction_ids)), dim=-1)
        values = self.head(features)
        shape = (len(images), self.horizon, self.action_dim)
        return values.reshape(*shape, self.bins) if self.mode == "discrete" else values.reshape(shape)


def make_action_data(count: int = 128, seed: int = 31, horizon: int = 4) -> tuple[Tensor, ...]:
    """고정 RGB 목표와 명령 방향에 따른 합성 궤적. 마지막 일부 스텝은 padding.

    행동 단위는 이 예제에서 임의의 정규화 좌표다. 실제 미터/라디안으로 해석하면 안 된다.
    """
    g = torch.Generator().manual_seed(seed)
    rgb = torch.rand(count, 3, generator=g) * 0.8 + 0.1
    images = (rgb[:, :, None, None] + torch.randn(count, 3, 16, 16, generator=g) * 0.01).clamp(0, 1)
    commands = torch.randint(0, 2, (count,), generator=g)
    sign = (commands.float() * 2 - 1)[:, None, None]
    time = torch.arange(horizon).float()[None, :, None] / max(horizon - 1, 1)
    actions = (rgb[:, None] - 0.5) * sign + time * torch.tensor([0.1, 0.05, -0.05])
    lengths = torch.randint(1, horizon + 1, (count,), generator=g)
    valid = torch.arange(horizon)[None] < lengths[:, None]
    actions = torch.where(valid[..., None], actions, torch.nan)
    return images, commands, actions, valid


def policy_loss(model: ActionPolicy, normalizer: ActionNormalizer, batch: tuple[Tensor, ...]) -> Tensor:
    images, commands, targets, valid = batch
    output = model(images, commands)
    normalized = normalizer.normalize(targets)
    if model.mode == "continuous":
        return masked_action_mse(output, normalized, valid)
    safe = torch.where(expanded_valid(valid, targets.shape), normalized, 0)
    return masked_action_ce(output, quantize_actions(safe, model.bins), valid)


@torch.no_grad()
def predict_actions(model: ActionPolicy, normalizer: ActionNormalizer,
                    images: Tensor, instruction_ids: Tensor) -> Tensor:
    """모델 출력 → 물리/원래 라벨 단위. invalid horizon은 호출 측에서 별도 사용 제어."""
    model.eval()
    output = model(images, instruction_ids)
    if model.mode == "discrete":
        output = dequantize_actions(output.argmax(-1), model.bins)
    return normalizer.denormalize(output)


def train_policy(epochs: int = 25, mode: str = "continuous",
                 checkpoint: str | Path = "artifacts/vla_continuous.pt", verbose: bool = True,
                 seed: int = 29) -> tuple[ActionPolicy, ActionNormalizer, list[dict]]:
    """train으로만 통계를 fit하고 validation 최저 손실의 모델을 저장/복원."""
    if epochs < 1:
        raise ValueError("epochs는 1 이상이어야 합니다.")
    torch.manual_seed(seed)
    # 이산 모드는 각 bin의 관측 수가 필요하므로 작은 데모에서도 표본 수를 늘린다.
    train = make_action_data(512 if mode == "discrete" else 128, seed + 1)
    val = make_action_data(48, seed + 2)
    # 데모는 8 bins. 실제 과제에서는 정밀도/표본 수에 따라 bins를 정하고 저장한다.
    model = ActionPolicy(mode=mode, bins=8 if mode == "discrete" else 32)
    normalizer = ActionNormalizer(3).fit(train[2], train[3])
    optimizer = torch.optim.Adam(model.head.parameters(), lr=0.008)
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    best, history = float("inf"), []
    generator = torch.Generator().manual_seed(seed + 3)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train[0]), generator=generator)
        train_sum = 0.0
        for ids in order.split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = policy_loss(model, normalizer, tuple(x[ids] for x in train))
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach()) * len(ids)
        model.eval()
        with torch.no_grad():
            val_loss = float(policy_loss(model, normalizer, val))
        history.append({"epoch": epoch, "train_loss": train_sum / len(train[0]), "val_loss": val_loss})
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "normalizer": normalizer.state_dict(),
                        "mode": mode, "horizon": 4, "action_dim": 3, "bins": model.bins,
                        "epoch": epoch, "val_loss": best}, path)
        if verbose:
            print(f"{mode} epoch={epoch:02d} train={history[-1]['train_loss']:.4f} val={val_loss:.4f}")
    restored, restored_normalizer = load_policy(path)
    return restored, restored_normalizer, history


def load_policy(checkpoint: str | Path) -> tuple[ActionPolicy, ActionNormalizer]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ActionPolicy(horizon=state["horizon"], action_dim=state["action_dim"],
                         mode=state["mode"], bins=state["bins"])
    model.load_state_dict(state["model"])
    normalizer = ActionNormalizer(state["action_dim"])
    normalizer.load_state_dict(state["normalizer"])
    return model.eval(), normalizer.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--mode", choices=["continuous", "discrete", "both"], default="both")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for mode in ("continuous", "discrete") if args.mode == "both" else (args.mode,):
        path = Path(args.output_dir) / f"vla_{mode}.pt"
        model, normalizer, _ = train_policy(args.epochs, mode, path)
        test = make_action_data(48, 12345)
        prediction = predict_actions(model, normalizer, test[0], test[1])
        error = masked_action_mse(prediction, test[2], test[3]).sqrt()
        print(f"{mode} reload test_rmse_original_units={float(error):.4f}")


if __name__ == "__main__":
    main()
