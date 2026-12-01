"""YOLO v1의 입출력·책임 박스·손실을 끝까지 연결하는 시험용 완전 예제.

이 모델은 원 논문의 24층 YOLO/Fast YOLO 가중치를 재현하지 않는다.
작은 CNN + adaptive pooling을 쓰되 v1의 S*S*(5*B+C) 계약을 유지한다.
주의: 최신 YOLO의 anchor/objectness BCE/CIoU 구조를 섞지 않는다.

실행 (저장소 루트):
    python -m src.yolo_v1 --epochs 8 --checkpoint outputs/yolo.pt
    python -m src.yolo_v1 --data-root DATA --classes 4 --epochs 20
DATA/{train,val}/{images,labels}/ 아래에 이미지와 같은 stem의 .txt를 둔다.
라벨 한 줄: class_id cx cy w h (전체 이미지 기준 0~1 정규화).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class YoloConfig:
    grid: int = 4
    boxes: int = 2
    classes: int = 16
    image_size: int = 64
    # bounded는 학습 안정성을 위한 변형. 논문 마지막 층은 linear이다.
    output_mode: str = "bounded"

    def __post_init__(self):
        if min(self.grid, self.boxes, self.classes) < 1 or self.image_size < 16:
            raise ValueError("grid/boxes/classes >= 1, image_size >= 16 이어야 합니다.")
        if self.output_mode not in {"bounded", "linear"}:
            raise ValueError("output_mode은 bounded 또는 linear입니다.")

    @property
    def channels(self) -> int:
        return 5 * self.boxes + self.classes


def prepare_images(images, layout: str = "NCHW") -> Tensor:
    """uint8 [0,255] 또는 float [0,1] 배치를 float32 NCHW로 변환.

    차원 추측은 하지 않는다. NHWC이면 layout='NHWC'를 명시한다.
    float [0,255] 입력은 조용히 통과시키지 않고 오류를 낸다.
    """
    x = torch.as_tensor(images)
    if x.ndim != 4 or layout not in {"NCHW", "NHWC"}:
        raise ValueError("images는 4차원, layout은 NCHW/NHWC여야 합니다.")
    if layout == "NHWC":
        x = x.permute(0, 3, 1, 2)
    if x.shape[1] != 3:
        raise ValueError(f"RGB 채널은 3이어야 합니다. 현재 shape={tuple(x.shape)}")
    if x.dtype == torch.uint8:
        x = x.float().div(255)
    elif x.is_floating_point():
        x = x.float()
    else:
        raise TypeError("이미지는 uint8 또는 floating tensor여야 합니다.")
    if not torch.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("변환된 이미지 값은 유한한 [0,1]이어야 합니다.")
    return x.contiguous()


class TinyYoloV1(nn.Module):
    """입력 [N,3,H,W], 출력 [N,S,S,B*5+C]의 raw prediction.

    내부 Conv 출력 NCHW를 마지막에 NHWC로 옮긴다.
    출력 채널 순서는 [box0(x,y,w,h,conf), box1(...), class0,...].
    H/W와 S를 같다고 가정하지 않으며 마지막 작은 배치도 허용한다.
    """
    def __init__(self, config: YoloConfig = YoloConfig()):
        super().__init__()
        self.config = config
        layers = []
        channels = [3, 16, 32, 64]
        for cin, cout in zip(channels[:-1], channels[1:]):
            layers += [nn.Conv2d(cin, cout, 3, stride=2, padding=1),
                       nn.LeakyReLU(0.1)]
        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((config.grid, config.grid))
        self.head = nn.Conv2d(64, config.channels, 1)

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError("model 입력은 floating [N,3,H,W]여야 합니다.")
        raw = self.head(self.pool(self.backbone(images)))
        return raw.permute(0, 2, 3, 1).contiguous()


def split_predictions(pred: Tensor, config: YoloConfig) -> tuple[Tensor, Tensor]:
    """raw 예측을 박스 [N,S,S,B,5]와 클래스 [N,S,S,C]로 나눈다.

    reshape 전에 마지막 축을 검사한다. view/reshape는 원소를 없애지 않는다.
    bounded: xywh/conf sigmoid, 클래스 softmax. 이는 논문 대비 명시적 변형.
    linear: 모든 최종 값을 그대로 사용(원 논문 최종 activation에 대응).
    """
    s, b, c = config.grid, config.boxes, config.classes
    if pred.ndim != 4 or tuple(pred.shape[1:]) != (s, s, 5*b+c):
        raise ValueError(f"예측 shape은 [N,{s},{s},{5*b+c}]이어야 합니다. 현재 {tuple(pred.shape)}")
    boxes = pred[..., :5*b].reshape(pred.shape[0], s, s, b, 5)
    classes = pred[..., 5*b:]
    if config.output_mode == "bounded":
        boxes = boxes.sigmoid()
        classes = classes.softmax(dim=-1)
    return boxes, classes


def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    return torch.cat((boxes[..., :2] - boxes[..., 2:]/2,
                      boxes[..., :2] + boxes[..., 2:]/2), dim=-1)


def cell_boxes_to_xyxy(boxes: Tensor, grid: int) -> Tensor:
    """[N,S,S,B,4]의 셀 상대 xy/전체 이미지 상대 wh -> 전체 정규화 xyxy."""
    if boxes.ndim != 5 or tuple(boxes.shape[1:3]) != (grid, grid):
        raise ValueError("boxes shape은 [N,S,S,B,4]여야 합니다.")
    rows, cols = torch.meshgrid(torch.arange(grid, device=boxes.device, dtype=boxes.dtype),
                                torch.arange(grid, device=boxes.device, dtype=boxes.dtype), indexing="ij")
    offset = torch.stack((cols, rows), dim=-1)[None, :, :, None, :]
    center = (boxes[..., :2] + offset) / grid
    # linear 모드의 음수 폭/높이는 IoU 계산에서 크기 0으로 취급한다.
    return cxcywh_to_xyxy(torch.cat((center, boxes[..., 2:4].clamp_min(0)), dim=-1))


def aligned_iou(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-8) -> Tensor:
    """broadcast 가능한 (...,4) xyxy 쌍의 IoU. 연속 좌표이므로 +1 없음."""
    lt = torch.maximum(boxes1[..., :2], boxes2[..., :2])
    rb = torch.minimum(boxes1[..., 2:], boxes2[..., 2:])
    inter = (rb - lt).clamp_min(0).prod(dim=-1)
    area1 = (boxes1[..., 2:] - boxes1[..., :2]).clamp_min(0).prod(dim=-1)
    area2 = (boxes2[..., 2:] - boxes2[..., :2]).clamp_min(0).prod(dim=-1)
    return inter / (area1 + area2 - inter).clamp_min(eps)


def encode_targets(boxes: Sequence[Tensor], labels: Sequence[Tensor], config: YoloConfig,
                   collision: str = "error") -> dict[str, Tensor]:
    """서로 개수가 다른 GT 목록을 v1의 셀별 target으로 변환한다.

    boxes[i]: [Mi,4] 전체 이미지 기준 정규화 cx,cy,w,h.
    labels[i]: [Mi] long, 0 <= label < C. 배경 클래스는 따로 만들지 않는다.
    반환: boxes [N,S,S,4], object_mask [N,S,S], classes [N,S,S,C].
    한 셀에 GT가 2개면 v1 target으로 모두 표현할 수 없다. 기본은 오류.
    collision='largest'이면 면적이 가장 큰 GT만 남긴다(학습 정보 손실 있음).
    """
    if len(boxes) == 0 or len(boxes) != len(labels):
        raise ValueError("비어 있지 않은 같은 길이의 boxes/labels 목록이 필요합니다.")
    if collision not in {"error", "largest"}:
        raise ValueError("collision은 error 또는 largest입니다.")
    device = boxes[0].device
    n, s, c = len(boxes), config.grid, config.classes
    target = {"boxes": torch.zeros(n, s, s, 4, device=device),
              "object_mask": torch.zeros(n, s, s, dtype=torch.bool, device=device),
              "classes": torch.zeros(n, s, s, c, device=device)}
    for i, (b, lab) in enumerate(zip(boxes, labels)):
        b, lab = b.to(device=device, dtype=torch.float32), lab.to(device=device)
        if b.ndim != 2 or b.shape[-1] != 4 or lab.shape != (len(b),):
            raise ValueError("각 boxes는 [Mi,4], labels는 [Mi]여야 합니다.")
        if lab.dtype != torch.long:
            raise TypeError("labels dtype은 torch.long이어야 합니다.")
        if not torch.isfinite(b).all() or ((b < 0) | (b > 1)).any():
            raise ValueError("cxcywh는 유한한 0~1 범위여야 합니다.")
        if ((b[:, 2:] <= 0).any() or (lab < 0).any() or (lab >= c).any()):
            raise ValueError("박스 폭/높이는 양수, class_id는 [0,C)여야 합니다.")
        # 가장자리를 벗어난 GT는 정규화만으로 해결되지 않는다. 명시적으로 거부한다.
        corners = cxcywh_to_xyxy(b)
        if ((corners < -1e-6) | (corners > 1+1e-6)).any():
            raise ValueError("GT 박스 모서리가 이미지 범위를 벗어납니다. 먼저 clip/재계산하세요.")
        # 정렬 후 뒤에서 덮어쓰면 largest 정책을 간단히 구현할 수 있다.
        order = (b[:, 2] * b[:, 3]).argsort() if collision == "largest" else torch.arange(len(b), device=device)
        for j in order.tolist():
            cx, cy, w, h = b[j]
            col = min(int(cx * s), s-1)
            row = min(int(cy * s), s-1)
            if target["object_mask"][i, row, col] and collision == "error":
                raise ValueError(f"샘플 {i}, 셀 ({row},{col})에 GT가 2개 이상입니다. S 증가 또는 largest 정책을 검토하세요.")
            target["boxes"][i, row, col] = torch.stack((cx*s-col, cy*s-row, w, h))
            target["object_mask"][i, row, col] = True
            target["classes"][i, row, col].zero_()
            target["classes"][i, row, col, lab[j]] = 1
    return target


def responsible_boxes(boxes: Tensor, target: dict[str, Tensor], grid: int) -> tuple[Tensor, Tensor]:
    """GT와 IoU가 최대인 predictor 하나를 선택. 동률이면 첫 predictor.

    책임 선택/IoU confidence target은 역전파하지 않는다. argmax 자체도 미분 불가.
    빈 셀에서는 모두 False이다.
    """
    with torch.no_grad():
        pred_xyxy = cell_boxes_to_xyxy(boxes[..., :4], grid)
        gt_xyxy = cell_boxes_to_xyxy(target["boxes"].unsqueeze(-2), grid)
        iou = aligned_iou(pred_xyxy, gt_xyxy)
        responsible = F.one_hot(iou.argmax(-1), boxes.shape[-2]).bool()
        responsible &= target["object_mask"].unsqueeze(-1)
    return responsible, iou


def yolo_loss(pred: Tensor, target: dict[str, Tensor], config: YoloConfig,
              lambda_coord: float = 5.0, lambda_noobj: float = 0.5,
              return_details: bool = False):
    """v1 형태의 SSE 손실. 합을 실제 batch 크기로 나누어 반환한다.

    좌표: 책임 박스만 xy 및 sqrt(wh) 오차.
    object confidence: 책임 박스의 confidence를 현재 IoU(detach)에 맞춤.
    no-object confidence: 나머지 모든 predictor의 confidence를 0에 맞춤.
    class: GT가 있는 셀만 조건부 클래스 확률을 one-hot에 맞춤.
    linear 모드에서는 음수 wh도 유한하게 처리하는 signed-sqrt 확장을 사용한다.
    """
    boxes, classes = split_predictions(pred, config)
    n, s = pred.shape[0], config.grid
    if n == 0:
        raise ValueError("batch 크기 0은 지원하지 않습니다.")
    expected = {"boxes": (n,s,s,4), "object_mask": (n,s,s), "classes": (n,s,s,config.classes)}
    for key, shape in expected.items():
        if target[key].shape != shape or target[key].device != pred.device:
            raise ValueError(f"target[{key}] shape/device 불일치: 기대 {shape}, {pred.device}")
    if target["object_mask"].dtype != torch.bool:
        raise TypeError("object_mask는 bool이어야 합니다.")
    if not torch.isfinite(pred).all():
        raise ValueError("모델 출력에 NaN/Inf가 있습니다.")
    resp, iou = responsible_boxes(boxes, target, s)
    gt = target["boxes"].unsqueeze(-2)
    xy = ((boxes[..., :2] - gt[..., :2]).square().sum(-1) * resp).sum()
    # sqrt(abs(w)+eps)*sign(w): linear negative prediction의 NaN 방지.
    pwh = boxes[..., 2:4]
    sqrt_pwh = pwh.sign() * (pwh.abs()+1e-6).sqrt()
    sqrt_twh = (gt[..., 2:4]+1e-6).sqrt()
    wh = ((sqrt_pwh-sqrt_twh).square().sum(-1) * resp).sum()
    obj = ((boxes[..., 4]-iou).square() * resp).sum()
    noobj = (boxes[..., 4].square() * ~resp).sum()
    cls = ((classes-target["classes"]).square().sum(-1) * target["object_mask"]).sum()
    components = {"xy": lambda_coord*xy/n, "wh": lambda_coord*wh/n,
                  "object_conf": obj/n, "noobject_conf": lambda_noobj*noobj/n, "class": cls/n}
    total = sum(components.values())
    return (total, components) if return_details else total


def nms(boxes: Tensor, scores: Tensor, threshold: float = 0.5) -> Tensor:
    """동일 클래스의 xyxy 박스에 대한 greedy NMS. torchvision 의존 없음."""
    if boxes.ndim != 2 or boxes.shape[-1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("boxes [M,4], scores [M]이 필요합니다.")
    if not 0 <= threshold <= 1:
        raise ValueError("NMS threshold는 0~1입니다.")
    order = scores.argsort(descending=True)
    kept = []
    while order.numel():
        idx = order[0]
        kept.append(idx)
        if order.numel() == 1:
            break
        remaining = order[1:]
        iou = aligned_iou(boxes[idx], boxes[remaining])
        order = remaining[iou <= threshold]
    return torch.stack(kept) if kept else torch.empty(0, dtype=torch.long, device=boxes.device)


@torch.no_grad()
def decode_predictions(pred: Tensor, config: YoloConfig, score_threshold: float = 0.1,
                       nms_threshold: float = 0.5) -> list[dict[str, Tensor]]:
    """이미지별 normalized xyxy/score/label 반환. confidence * P(class|object).

    클래스마다 threshold/NMS를 따로 적용한다. 이 출력의 좌표를 픽셀로 바꾸려면
    [W,H,W,H]를 곱한다. letterbox를 추가했다면 padding/scale 역변환도 필요하다.
    """
    boxes, classes = split_predictions(pred, config)
    xyxy = cell_boxes_to_xyxy(boxes[..., :4], config.grid).clamp(0,1)
    scores = boxes[..., 4, None] * classes.unsqueeze(-2)
    results = []
    for i in range(len(pred)):
        flat_boxes = xyxy[i].reshape(-1,4)
        flat_scores = scores[i].reshape(-1,config.classes)
        found_b, found_s, found_l = [], [], []
        for label in range(config.classes):
            score = flat_scores[:, label]
            positive_area = ((flat_boxes[:,2:] - flat_boxes[:,:2]) > 0).all(-1)
            keep = (score >= score_threshold) & positive_area
            candidates, values = flat_boxes[keep], score[keep]
            selected = nms(candidates, values, nms_threshold)
            found_b.append(candidates[selected])
            found_s.append(values[selected])
            found_l.append(torch.full((len(selected),), label, dtype=torch.long, device=pred.device))
        out = {"boxes": torch.cat(found_b), "scores": torch.cat(found_s), "labels": torch.cat(found_l)}
        order = out["scores"].argsort(descending=True)
        results.append({k: v[order] for k,v in out.items()})
    return results


class YoloTxtDataset(Dataset):
    """DATA/split/images 및 labels. float RGB [0,1], 정규화 cxcywh 반환.

    resize는 직접 직사각형→정사각형이며 정규화 cxcywh는 그대로이다.
    aspect ratio 유지 letterbox/crop을 넣으면 좌표도 같이 변경해야 한다.
    누락 라벨 파일은 오류, 빈 .txt는 object가 없는 이미지라는 명시적 의미.
    """
    def __init__(self, root, split: str, image_size: int = 64):
        root = Path(root) / split
        self.label_dir = root / "labels"
        self.paths = sorted(p for p in (root/"images").iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"})
        self.image_size = image_size
        if not self.paths:
            raise ValueError(f"이미지가 없습니다: {root/'images'}")
        stems = [p.stem for p in self.paths]
        if len(stems) != len(set(stems)):
            raise ValueError("이미지 stem이 중복됩니다. 라벨 파일을 구분할 수 없습니다.")
        for path in self.paths:
            if not (self.label_dir / f"{path.stem}.txt").exists():
                raise FileNotFoundError(f"라벨 파일 없음: {path.stem}.txt (빈 이미지도 빈 파일 필요)")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        with Image.open(path) as im:
            im = im.convert("RGB").resize((self.image_size,self.image_size), Image.Resampling.BILINEAR)
            image = torch.from_numpy(np.array(im, copy=True)).permute(2,0,1).float()/255
        boxes, labels = [], []
        for line in (self.label_dir/f"{path.stem}.txt").read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"{path.stem}: 라벨은 class cx cy w h 5개여야 합니다.")
            label = float(parts[0])
            if not np.isfinite(label) or not label.is_integer():
                raise ValueError("class_id는 정수여야 합니다.")
            labels.append(int(label))
            boxes.append([float(v) for v in parts[1:]])
        return image, torch.tensor(boxes, dtype=torch.float32).reshape(-1,4), torch.tensor(labels,dtype=torch.long)


class ToyDetectionDataset(Dataset):
    """색4×모양4 = 16개 조합 클래스. 이미지당 물체 하나 또는 빈 이미지.

    train/val seed를 다르게 사용한다. 복잡한 검출 성능 검증용이 아니라
    실제 데이터 없이 데이터→모델→손실→저장/복원 경로를 실행하기 위한 데이터.
    """
    COLORS = [(230,40,40),(40,210,60),(40,70,230),(230,200,30)]
    SHAPES = ["rectangle","ellipse","triangle","diamond"]

    def __init__(self, count: int = 128, image_size: int = 64, seed: int = 0, empty_every: int = 0):
        self.count, self.image_size, self.seed, self.empty_every = count,image_size,seed,empty_every

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed+index)
        size = self.image_size
        im = Image.new("RGB", (size,size), (10,10,10))
        if self.empty_every and index % self.empty_every == 0:
            return torch.from_numpy(np.array(im)).permute(2,0,1).float()/255, torch.empty(0,4), torch.empty(0,dtype=torch.long)
        color_id, shape_id = index % 4, (index//4) % 4
        w, h = int(rng.integers(size//4,size//2)), int(rng.integers(size//4,size//2))
        left, top = int(rng.integers(0,size-w)), int(rng.integers(0,size-h))
        right, bottom = left+w, top+h
        draw = ImageDraw.Draw(im)
        color = self.COLORS[color_id]
        if shape_id == 0:
            draw.rectangle((left,top,right-1,bottom-1),fill=color)
        elif shape_id == 1:
            draw.ellipse((left,top,right-1,bottom-1),fill=color)
        elif shape_id == 2:
            draw.polygon(((left+w//2,top),(right-1,bottom-1),(left,bottom-1)),fill=color)
        else:
            draw.polygon(((left+w//2,top),(right-1,top+h//2),(left+w//2,bottom-1),(left,top+h//2)),fill=color)
        image = torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/255
        box = torch.tensor([[(left+w/2)/size,(top+h/2)/size,w/size,h/size]],dtype=torch.float32)
        return image, box, torch.tensor([4*shape_id+color_id],dtype=torch.long)


def detection_collate(batch):
    """이미지만 stack; 이미지별 물체 수가 다르므로 boxes/labels는 list 유지."""
    images, boxes, labels = zip(*batch)
    return torch.stack(images), list(boxes), list(labels)


def _epoch(model, loader, config, device, optimizer=None, collision="error"):
    training = optimizer is not None
    model.train(training)
    total, samples = 0.0, 0
    with torch.set_grad_enabled(training):
        for images, boxes, labels in loader:
            images = prepare_images(images).to(device)
            boxes = [b.to(device) for b in boxes]
            labels = [lab.to(device) for lab in labels]
            target = encode_targets(boxes, labels, config, collision)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = yolo_loss(model(images), target, config)
            if not torch.isfinite(loss):
                raise RuntimeError("손실에 NaN/Inf가 있습니다.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
            total += float(loss.detach()) * len(images)
            samples += len(images)
    if samples == 0:
        raise ValueError("DataLoader가 비어 있습니다.")
    return total/samples


def train_model(train_dataset, val_dataset, config: YoloConfig = YoloConfig(), epochs: int = 8,
                batch_size: int = 16, lr: float = 3e-3, device: str = "cpu",
                checkpoint="outputs/yolo.pt", patience: int = 5, collision: str = "error"):
    """최선 validation loss 모델을 저장하고 다시 불러와 eval 상태로 반환.

    반환 (model, history). 평가 데이터로 optimizer.step을 하지 않는다.
    batch_size는 reshape에 하드코딩하지 않는다. 마지막 미니배치도 사용한다.
    """
    if epochs < 1 or patience < 1:
        raise ValueError("epochs/patience는 양수여야 합니다.")
    model = TinyYoloV1(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True,collate_fn=detection_collate)
    val_loader = DataLoader(val_dataset,batch_size=batch_size,shuffle=False,collate_fn=detection_collate)
    path = Path(checkpoint)
    path.parent.mkdir(parents=True,exist_ok=True)
    best, stale, history = float("inf"), 0, []
    for epoch in range(1,epochs+1):
        train_loss = _epoch(model,train_loader,config,device,optimizer,collision)
        val_loss = _epoch(model,val_loader,config,device,collision=collision)
        history.append({"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss})
        print(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                        "config":asdict(config),"epoch":epoch,"val_loss":val_loss},path)
        else:
            stale += 1
            if stale >= patience:
                break
    # weights_only=True로 tensor/기본 자료구조만 읽는다. 임의 외부 pickle은 사용하지 않는다.
    state = torch.load(path,map_location=device,weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    return model, history


def load_model(checkpoint, device="cpu") -> TinyYoloV1:
    state = torch.load(checkpoint,map_location=device,weights_only=True)
    model = TinyYoloV1(YoloConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def evaluate_detection(model, dataset, device="cpu", score_threshold=0.02, iou_threshold=0.5):
    """동일 클래스/IoU 임계값의 greedy matching precision/recall (mAP 아님).

    작은 toy 데이터에서도 loss만으로 검출 성공을 단정하지 않도록 제공한다.
    score threshold와 NMS는 결과에 영향을 준다. validation에서 선택하고 test는 분리한다.
    """
    model.eval()
    tp, fp, fn = 0,0,0
    loader = DataLoader(dataset,batch_size=16,collate_fn=detection_collate)
    for images, boxes, labels in loader:
        outputs = decode_predictions(model(prepare_images(images).to(device)),model.config,score_threshold)
        for output,gt_box,gt_label in zip(outputs,boxes,labels):
            gt_xyxy = cxcywh_to_xyxy(gt_box).to(device)
            gt_label = gt_label.to(device)
            matched = torch.zeros(len(gt_box),dtype=torch.bool,device=device)
            for pb,pl in zip(output["boxes"],output["labels"]):
                eligible = (~matched) & (gt_label == pl)
                overlaps = aligned_iou(pb,gt_xyxy)
                overlaps = torch.where(eligible,overlaps,torch.full_like(overlaps,-1))
                if len(overlaps) and overlaps.max() >= iou_threshold:
                    matched[overlaps.argmax()] = True
                    tp += 1
                else:
                    fp += 1
            fn += int((~matched).sum())
    return {"tp":tp,"fp":fp,"fn":fn,"precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--grid",type=int,default=4)
    parser.add_argument("--boxes",type=int,default=2)
    parser.add_argument("--classes",type=int,default=16)
    parser.add_argument("--image-size",type=int,default=64)
    parser.add_argument("--output-mode",choices=["bounded","linear"],default="bounded")
    parser.add_argument("--data-root")
    parser.add_argument("--collision",choices=["error","largest"],default="error")
    parser.add_argument("--checkpoint",default="outputs/yolo.pt")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--threads",type=int,default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = YoloConfig(args.grid,args.boxes,args.classes,args.image_size,args.output_mode)
    if args.data_root:
        train = YoloTxtDataset(args.data_root,"train",args.image_size)
        val = YoloTxtDataset(args.data_root,"val",args.image_size)
    else:
        if args.classes != 16:
            parser.error("합성 데이터는 색4×모양4=16 클래스입니다. --classes 16 또는 --data-root 사용")
        train = ToyDetectionDataset(128,args.image_size,1000,empty_every=11)
        val = ToyDetectionDataset(32,args.image_size,9000,empty_every=11)
    model,history = train_model(train,val,config,args.epochs,args.batch_size,
                               device=args.device,checkpoint=args.checkpoint,collision=args.collision)
    print("best checkpoint:",args.checkpoint,"eval mode:",not model.training)
    print("validation detection (not mAP):",evaluate_detection(model,val,args.device))
    example = prepare_images(train[0][0].unsqueeze(0)).to(args.device)
    print("input -> output:",tuple(example.shape),"->",tuple(model(example).shape))


if __name__ == "__main__":
    main()
