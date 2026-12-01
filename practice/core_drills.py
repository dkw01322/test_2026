"""YOLO·CLIP·ViT·Swin의 실제 오류 8개와 수정 가능한 공통 연산.

실행:
    python -m practice.core_drills --list
    python -m practice.core_drills --case yolo_axes --mode broken
    python -m practice.core_drills --case yolo_axes --mode fixed
    python -m practice.core_drills --case all --mode all

bug_*는 의도적으로 틀린 코드다. 이름이 비슷하다고 실사용하지 않는다.
fix_*는 같은 계약을 지키는 정답이다. 올바른 shape이더라도 값의 의미가 틀릴 수
있으므로 run_case는 예외 발생뿐 아니라 알려진 정답과 값/순서를 비교한다.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Sequence
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from src import swin_unet


def bug_yolo_axes(raw: Tensor, grid: int, boxes: int) -> Tensor:
    """오류: Conv의 NCHW 출력을 NHWC로 간주. 마지막 축 W만 slice한다."""
    return raw[..., :boxes * 5].reshape(raw.shape[0], grid, grid, boxes, 5)


def fix_yolo_axes(raw: Tensor, grid: int, boxes: int, classes: int) -> Tensor:
    """[N,5B+C,S,S] -> [N,S,S,B,5]. B는 predictor 수, N은 현재 batch 수.

    마지막 미니배치가 설정 batch_size보다 작아도 raw.shape[0]으로 처리한다.
    contiguous는 축을 바꾸지 않으므로 먼저 permute해야 한다.
    """
    if raw.ndim != 4 or tuple(raw.shape[1:]) != (boxes * 5 + classes, grid, grid):
        raise ValueError("원시 head는 [N,5B+C,S,S]여야 합니다. 실제 head 규약부터 확인하세요.")
    pred = raw.permute(0, 2, 3, 1).contiguous()
    return pred[..., :boxes * 5].reshape(raw.shape[0], grid, grid, boxes, 5)


def bug_yolo_coordinates(cell_xywh: Tensor, row: int, col: int, grid: int) -> Tensor:
    """오류: 셀 내부 상대 xy를 이미지 전체의 정규화 xy로 그대로 사용한다."""
    return cell_xywh.clone()


def fix_yolo_coordinates(cell_xywh: Tensor, row: int, col: int, grid: int) -> Tensor:
    """cell_xywh [...,4] -> 이미지 전체 정규화 cxcywh [...,4].

    x는 열 col, y는 행 row. w/h는 애초에 전체 이미지 기준이므로 S로 나누지 않는다.
    gt encode를 역으로 되돌리는 연산이며 입력이 픽셀 xyxy일 때 쓰면 안 된다.
    """
    if grid < 1 or not (0 <= row < grid and 0 <= col < grid):
        raise ValueError("row/col은 [0,S) 범위여야 합니다.")
    if cell_xywh.shape[-1] != 4 or not cell_xywh.is_floating_point():
        raise ValueError("cell_xywh는 부동소수점 [...,4]여야 합니다.")
    xy = (cell_xywh[..., :2] + cell_xywh.new_tensor([col, row])) / grid
    return torch.cat([xy, cell_xywh[..., 2:]], -1)


def bug_clip_pairing(image_z: Tensor, text_z: Tensor, permutation: Tensor) -> Tensor:
    """오류: 캡션만 섞고 여전히 대각선이 정답이라고 가정한다."""
    return 20 * image_z @ text_z[permutation].T


def fix_clip_pairing(image_z: Tensor, text_z: Tensor, permutation: Tensor) -> Tensor:
    """같은 permutation을 양쪽에 적용하면 대각선의 짝 관계가 유지된다.

    실제 데이터셋에서는 이미지와 캡션을 같은 Dataset 항목으로 반환하고
    DataLoader shuffle에 맡기는 것이 더 단순하다. 여기서는 오류를 분리 재현한다.
    """
    return 20 * image_z[permutation] @ text_z[permutation].T


def bug_clip_last_batch(logits: Tensor, configured_batch_size: int) -> Tensor:
    """오류: 마지막 실제 N 대신 설정상의 batch_size로 정답을 만든다."""
    labels = torch.arange(configured_batch_size, device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def fix_clip_last_batch(logits: Tensor, configured_batch_size: int | None = None) -> Tensor:
    """현재 logits [N,N]에서 N을 가져온다. configured_batch_size는 사용하지 않는다.

    CE 행은 query, 열은 후보다. text→image 방향은 logits.T를 사용한다.
    N=1이면 contrastive negative가 없어 손실 0이므로 학습에서 건너뛰거나 합칠 것.
    """
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1] or len(logits) < 2:
        raise ValueError("contrastive batch는 N>=2인 정방 logits가 필요합니다.")
    labels = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def bug_vit_patch_order(images: Tensor, patch_size: int) -> Tensor:
    """오류: shape만 맞춘 reshape. 다른 행/채널/패치의 값이 섞여 버린다."""
    n, c, h, w = images.shape
    return images.reshape(n, (h // patch_size) * (w // patch_size), c * patch_size ** 2)


def fix_vit_patch_order(images: Tensor, patch_size: int) -> Tensor:
    """[N,C,H,W] -> [N,H/P*W/P,C*P*P], 패치 내부 순서 C→행→열.

    이 순서는 F.unfold/Conv2d weight.flatten(1)과 일치한다. 패치 내부를 H,W,C로
    정해도 가능하지만 그 경우 Linear weight의 배열 순서까지 함께 바꿔야 한다.
    """
    if images.ndim != 4 or patch_size < 1:
        raise ValueError("BCHW와 양수 patch_size가 필요합니다.")
    n, c, h, w = images.shape
    p = patch_size
    if h % p or w % p:
        raise ValueError("H/W를 P의 배수로 resize하거나 명시적으로 pad하세요.")
    return (images.reshape(n, c, h//p, p, w//p, p)
            .permute(0, 2, 4, 1, 3, 5).reshape(n, (h//p)*(w//p), c*p*p))


def bug_vit_position(pos: Tensor, old_grid: tuple[int, int], new_grid: tuple[int, int]) -> Tensor:
    """오류: CLS 위치까지 이미지 격자에 넣으려 하므로 원소 수부터 맞지 않는다."""
    grid = pos.transpose(1, 2).reshape(1, pos.shape[-1], *old_grid)
    return F.interpolate(grid, size=new_grid, mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)


def fix_vit_position(pos: Tensor, old_grid: tuple[int, int], new_grid: tuple[int, int]) -> Tensor:
    """[1,1+H0W0,D] -> [1,1+H1W1,D]. CLS 위치는 보간하지 않는다.

    sqrt(token 수)로 정사각형을 추측하지 않는다. 직사각형 입력도 있으므로 old_grid를
    저장해 두고 사용한다. patch_size 변경은 Conv weight까지 달라져 이것만으로 부족하다.
    """
    if pos.ndim != 3 or pos.shape[0] != 1 or pos.shape[1] != 1 + old_grid[0]*old_grid[1]:
        raise ValueError("position tensor와 old_grid 크기가 맞지 않습니다.")
    if min(*old_grid, *new_grid) < 1:
        raise ValueError("grid 크기는 양수여야 합니다.")
    cls, patches = pos[:, :1], pos[:, 1:]
    patches = patches.reshape(1, *old_grid, pos.shape[-1]).permute(0, 3, 1, 2)
    patches = F.interpolate(patches, size=new_grid, mode="bicubic", align_corners=False)
    return torch.cat([cls, patches.flatten(2).transpose(1, 2)], dim=1)


def bug_swin_shift_mask(height: int, width: int, window: int, shift: int) -> Tensor:
    """오류: roll로 붙은 이미지 양 끝을 실제 이웃으로 허용한다. 실행은 정상이다."""
    windows = ((height+window-1)//window) * ((width+window-1)//window)
    return torch.ones(windows, window*window, window*window, dtype=torch.bool)


def fix_swin_shift_mask(height: int, width: int, window: int, shift: int) -> Tensor:
    """올바른 구현을 재사용. True는 허용이며 MHA key_padding_mask와 의미가 다르다."""
    allowed, _, _ = swin_unet.build_attention_mask(height, width, window, shift)
    return allowed


def bug_swin_mask_resize(labels: Tensor, size: tuple[int, int]) -> Tensor:
    """오류: 클래스 ID를 bilinear 보간 후 long으로 잘라 경계의 클래스를 날조한다."""
    return F.interpolate(labels[:, None].float(), size=size, mode="bilinear", align_corners=False)[:, 0].long()


def fix_swin_mask_resize(labels: Tensor, size: tuple[int, int]) -> Tensor:
    """long [N,H,W]의 클래스 ID/ignore_index는 nearest로 보존한다.

    이것은 categorical mask용이다. 연속 깊이·확률 지도는 다른 보간 정책을 쓸 수 있다.
    이미지는 bilinear, 클래스 마스크는 nearest로 같은 출력 크기에 맞춘다.
    """
    if labels.ndim != 3 or labels.dtype != torch.long:
        raise ValueError("정답은 long [N,H,W]여야 합니다.")
    return F.interpolate(labels[:, None].float(), size=size, mode="nearest")[:, 0].long()


def pairwise_iou(boxes_a: Tensor, boxes_b: Tensor) -> Tensor:
    """연속 xyxy [A,4],[B,4] -> [A,B]. +1은 픽셀 정수 경계 관례에만 해당한다."""
    if boxes_a.ndim != 2 or boxes_b.ndim != 2 or boxes_a.shape[-1] != 4 or boxes_b.shape[-1] != 4:
        raise ValueError("boxes는 [M,4] xyxy여야 합니다.")
    top_left = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    inter = (bottom_right-top_left).clamp_min(0).prod(-1)
    area_a = (boxes_a[:, 2:]-boxes_a[:, :2]).clamp_min(0).prod(-1)
    area_b = (boxes_b[:, 2:]-boxes_b[:, :2]).clamp_min(0).prod(-1)
    union = area_a[:, None]+area_b[None, :]-inter
    return torch.where(union > 0, inter/union.clamp_min(1e-8), torch.zeros_like(union))


def paired_horizontal_flip(images: Tensor, boxes: Sequence[Tensor]) -> tuple[Tensor, list[Tensor]]:
    """BCHW 이미지와 각 이미지의 normalized cxcywh를 함께 좌우 반전.

    cx'=1-cx, cy/w/h는 유지. class label과 객체 순서는 바뀌지 않는다.
    xyxy라면 xmin'=1-xmax, xmax'=1-xmin이므로 이 함수를 그대로 쓸 수 없다.
    """
    if images.ndim != 4 or len(images) != len(boxes):
        raise ValueError("배치 이미지와 box 목록 길이가 맞아야 합니다.")
    flipped = []
    for values in boxes:
        if values.ndim != 2 or values.shape[-1] != 4 or not values.is_floating_point():
            raise ValueError("각 boxes는 floating [M,4] cxcywh여야 합니다.")
        new_values = values.clone()
        new_values[:, 0] = 1-new_values[:, 0]
        flipped.append(new_values)
    return images.flip(-1), flipped


def clip_retrieval(image_features: Tensor, text_features: Tensor, k: int = 1) -> tuple[Tensor, Tensor]:
    """[N,D]와 [M,D]에서 각 이미지의 상위 k 텍스트 후보를 반환. N==M 불필요.

    학습용 NxN 대조손실과 검색용 NxM 유사도는 구별한다. 여기서는 양의 logit scale을
    생략해도 순위가 같으므로 cosine 점수와 indices를 반환한다.
    """
    if image_features.ndim != 2 or text_features.ndim != 2 or image_features.shape[-1] != text_features.shape[-1]:
        raise ValueError("특징은 같은 D를 가진 [N,D], [M,D]여야 합니다.")
    if not 1 <= k <= len(text_features):
        raise ValueError("1 <= k <= 후보 텍스트 수가 필요합니다.")
    scores = F.normalize(image_features, dim=-1) @ F.normalize(text_features, dim=-1).T
    return scores.topk(k, dim=-1)  # values [N,k], indices [N,k]


def vit_pool_forward(model, images: Tensor, pooling: str = "cls") -> Tensor:
    """기존 TinyViT 구성으로 CLS 또는 patch-mean 분류. mean에는 CLS를 제외한다.

    pooling 변경은 같은 특징을 다르게 읽는 설계 변경이다. 사전학습 CLS head를 mean
    방식으로 바꾼 뒤 재학습 없이 동일한 성능이 나올 것으로 가정하지 않는다.
    """
    if pooling not in {"cls", "mean"}:
        raise ValueError("pooling은 cls 또는 mean입니다.")
    if images.shape[-2] % model.patch_size or images.shape[-1] % model.patch_size:
        raise ValueError("H/W는 patch_size의 배수여야 합니다.")
    feature = model.patch_embed(images)
    tokens = feature.flatten(2).transpose(1, 2)
    cls = model.cls_token.expand(len(images), -1, -1)
    tokens = torch.cat([cls, tokens], 1) + model.position_embedding(feature.shape[-2:])
    encoded = model.norm(model.blocks(tokens))
    pooled = encoded[:, 0] if pooling == "cls" else encoded[:, 1:].mean(1)
    return model.head(pooled)


def configure_vit_head_only(model):
    """분류 head만 학습하도록 설정. 학습 루프에서 model.train()으로 되돌리지 않는다.

    head에만 train을 적용하여 frozen backbone의 Dropout 등을 eval로 유지한다.
    현재 TinyViT head는 Linear지만 더 복잡한 head로 바뀌어도 같은 원칙을 따른다.
    """
    model.requires_grad_(False).eval()
    model.head.requires_grad_(True).train()
    return [p for p in model.parameters() if p.requires_grad]


def multiclass_segmentation_loss(logits: Tensor, labels: Tensor, ignore_index: int = 255,
                                dice_weight: float = 1.0) -> Tensor:
    """raw logits [N,K,H,W], long ID [N,H,W] -> CE + classwise soft Dice.

    배경도 포함한 모든 K 클래스를 평균한다. ignore 위치는 CE와 Dice 양쪽에서 제외.
    Dice는 배치/공간 전체에 대한 클래스별 집계이며 per-image Dice와 다른 정의다.
    이진 BCE 예제를 다중 클래스로 바꿀 때 sigmoid/float mask를 그대로 쓰지 않는다.
    """
    if logits.ndim != 4 or labels.dtype != torch.long or labels.shape != logits.shape[:1]+logits.shape[2:]:
        raise ValueError("logits[N,K,H,W]와 long labels[N,H,W]가 필요합니다.")
    valid = labels != ignore_index
    if not valid.any():
        return logits.sum()*0  # 전부 ignore여도 NaN 없이 gradient 연결된 0
    if ((labels[valid] < 0) | (labels[valid] >= logits.shape[1])).any():
        raise ValueError("유효 class ID가 [0,K) 범위를 벗어났습니다.")
    ce = F.cross_entropy(logits, labels, ignore_index=ignore_index)
    safe = labels.masked_fill(~valid, 0)
    one_hot = F.one_hot(safe, logits.shape[1]).permute(0, 3, 1, 2).to(logits.dtype)
    weight = valid[:, None].to(logits.dtype)
    probs = logits.softmax(1) * weight
    one_hot = one_hot * weight
    numerator = 2*(probs*one_hot).sum((0, 2, 3))
    denominator = (probs+one_hot).sum((0, 2, 3))
    dice_loss = 1-((numerator+1e-6)/(denominator+1e-6)).mean()
    return ce+dice_weight*dice_loss


def run_multiclass_demo(steps: int = 30, checkpoint="outputs/swin_multiclass.pt"):
    """이진 Swin 예제를 3클래스 분할로 바꾸는 완결된 작은 학습·복원 예제.

    입력 RGB의 색으로 영역을 구분하는 toy이며 의료/산업 성능을 검증하지 않는다.
    각 샘플의 위치가 바뀌고 train/validation seed가 다르다. 정답은 long [N,H,W].
    """
    if steps < 1:
        raise ValueError("steps는 양수여야 합니다.")
    torch.manual_seed(31)
    def make_data(count, seed):
        g = torch.Generator().manual_seed(seed)
        labels = torch.zeros(count, 24, 24, dtype=torch.long)
        colors = torch.tensor([[.05, .05, .05], [.9, .1, .1], [.1, .1, .9]])
        for i in range(count):
            for cls in (1, 2):
                top, left = torch.randint(1, 15, (2,), generator=g).tolist()
                labels[i, top:top+8, left:left+8] = cls
        images = colors[labels].permute(0, 3, 1, 2)
        images = (images+.02*torch.rand(images.shape, generator=g)).clamp(0, 1)
        return images, labels
    train_x, train_y = make_data(16, 301)
    val_x, val_y = make_data(8, 902)
    model = swin_unet.TinySwinUNet(out_channels=3, dim=12, heads=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
    best, history = float("inf"), []
    destination = Path(checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for step in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = multiclass_segmentation_loss(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(multiclass_segmentation_loss(model(val_x), val_y))
        history.append({"step": step+1, "train_loss": float(loss.detach()), "val_loss": val_loss})
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "config": model.config,
                        "class_names": ["background", "red", "blue"], "val_loss": best}, destination)
    saved = torch.load(destination, weights_only=True, map_location="cpu")
    restored = swin_unet.TinySwinUNet(**saved["config"])
    restored.load_state_dict(saved["model"])
    restored.eval()
    with torch.no_grad():
        prediction = restored(val_x).argmax(1)  # softmax는 argmax 순위를 바꾸지 않는다.
        accuracy = float((prediction == val_y).float().mean())
    print(f"multiclass train_loss {history[0]['train_loss']:.4f} -> {history[-1]['train_loss']:.4f}; best_val={best:.4f}; pixel_acc={accuracy:.3f}")
    return restored, history


CASES = {
    "yolo_axes": "Conv NCHW를 NHWC로 착각한 13,312 원소 오류",
    "yolo_coordinates": "셀 내부 좌표를 전체 이미지 좌표로 오해",
    "clip_pairing": "텍스트만 shuffle하여 대각선 정답이 깨짐",
    "clip_last_batch": "마지막 배치에서도 고정 batch_size 정답 사용",
    "vit_patch_order": "reshape만 써서 패치 내부 원소 순서가 틀림",
    "vit_position": "CLS 위치를 2D 이미지 위치 보간에 섞음",
    "swin_shift_mask": "cyclic shift 후 이미지 양 끝 attention 허용",
    "swin_mask_resize": "정수 클래스 마스크를 bilinear 보간",
}


def run_case(name: str, mode: str = "fixed"):
    """독립 계약 검증. broken이면 실제 예외 또는 값 불일치 AssertionError가 발생."""
    if name not in CASES or mode not in {"fixed", "broken"}:
        raise ValueError("이름은 --list, mode는 broken/fixed를 확인하세요.")
    function = globals()[("fix_" if mode == "fixed" else "bug_")+name]
    if name == "yolo_axes":
        raw = torch.arange(64*13*4*4).reshape(64, 13, 4, 4).float()
        out = function(raw, 4, 2, 3) if mode == "fixed" else function(raw, 4, 2)
        expected = raw[:, :10].permute(0, 2, 3, 1).reshape(64, 4, 4, 2, 5)
        torch.testing.assert_close(out, expected)
    elif name == "yolo_coordinates":
        encoded = torch.tensor([.8, .4, .2, .1])
        torch.testing.assert_close(function(encoded, 1, 2, 4), torch.tensor([.7, .35, .2, .1]))
    elif name == "clip_pairing":
        z, permutation = torch.eye(4), torch.tensor([2, 0, 3, 1])
        logits = function(z, z, permutation)
        torch.testing.assert_close(logits.argmax(1), torch.arange(4))
        if float(fix_clip_last_batch(logits)) > 1e-3:
            raise AssertionError("완전히 구별되는 대응 쌍에서 손실이 거의 0이어야 합니다.")
    elif name == "clip_last_batch":
        logits = 20*torch.eye(3)
        if float(function(logits, 64)) > 1e-3:
            raise AssertionError("실제 N=3 대각선 짝을 사용해야 합니다.")
    elif name == "vit_patch_order":
        images = torch.arange(2*3*4*6).reshape(2, 3, 4, 6).float()
        expected = F.unfold(images, kernel_size=2, stride=2).transpose(1, 2)
        torch.testing.assert_close(function(images, 2), expected)
    elif name == "vit_position":
        pos = torch.arange(7*8).reshape(1, 7, 8).float()  # CLS + 2×3 grid
        out = function(pos, (2, 3), (3, 5))
        if out.shape != (1, 16, 8):
            raise AssertionError("CLS + 새 3×5 grid 길이여야 합니다.")
        torch.testing.assert_close(out[:, :1], pos[:, :1])
    elif name == "swin_shift_mask":
        allowed = function(8, 8, 4, 2)
        y, x = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
        coords = torch.stack([y, x], -1)[None]
        windows = swin_unet.window_partition(torch.roll(coords, (-2, -2), (1, 2)), 4)
        too_far = (windows[:, :, None]-windows[:, None, :]).abs().amax(-1) > 3
        if (allowed & too_far).any():
            raise AssertionError("cyclic wrap으로 붙은 반대쪽 경계가 attention을 주고받습니다.")
        # 모두 막아 버리는 임시 수정도 정답이 아니다: 원래 이웃 창의 (2,2)와 (4,2)는 허용.
        first = windows[0]
        i = int((first == torch.tensor([2, 2])).all(-1).nonzero()[0])
        j = int((first == torch.tensor([4, 2])).all(-1).nonzero()[0])
        if not allowed[0, i, j]:
            raise AssertionError("정상적인 인접 창 연결까지 차단했습니다.")
    else:
        labels = torch.tensor([[[0, 2], [0, 2]]])
        out = function(labels, (5, 5))
        if set(out.unique().tolist()) != {0, 2}:
            raise AssertionError("원래 없던 class 1이 resize로 만들어졌습니다.")
        torch.testing.assert_close(out, F.interpolate(labels[:, None].float(), (5, 5), mode="nearest")[:, 0].long())
    return {"case": name, "mode": mode, "status": "PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--mode", choices=["broken", "fixed", "all"], default="all")
    parser.add_argument("--demo", choices=["multiclass"], help="별도 완성형 변형 학습 예제")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--checkpoint", default="outputs/swin_multiclass.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.demo:
        run_multiclass_demo(args.steps, args.checkpoint)
        return
    if args.list:
        for key, explanation in CASES.items():
            print(f"{key:22s} {explanation}")
        return
    selected = list(CASES) if args.case == "all" else [args.case]
    for case in selected:
        if args.mode == "all":
            try:
                run_case(case, "broken")
            except (RuntimeError, ValueError, AssertionError) as error:
                print(f"[EXPECTED FAILURE] {case}: {type(error).__name__}: {str(error).splitlines()[0]}")
            else:
                raise AssertionError(f"{case}의 의도한 오류를 검출하지 못했습니다.")
            print(run_case(case, "fixed"))
        else:
            # --mode broken은 원래 예외를 숨기지 않아 traceback 분석을 연습할 수 있다.
            print(run_case(case, args.mode))


if __name__ == "__main__":
    main()
