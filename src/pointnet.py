"""PointNet 시험용 완전 토이: 분류와 점별 분할, 가변 점 수, T-Net, 저장·추론.

실행: python -m src.pointnet --task both --epochs 20
실데이터: DATA/train/*.npz, DATA/val/*.npz; 각 파일은 points[M,3], class_id,
point_labels[M]를 저장한다. 태스크에 필요 없는 라벨은 생략할 수 있다.
원 PointNet의 원리만 작은 폭으로 재구현했으며 원 체크포인트와 호환되지 않는다.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


def validate_points(points: Tensor, valid: Tensor) -> None:
    """패딩 위치는 NaN도 허용하지만 실제 점은 유한해야 한다. 빈 점군은 거부."""
    if points.ndim != 3 or points.shape[-1] != 3 or not points.is_floating_point():
        raise ValueError('points는 floating [B,N,3]이어야 합니다.')
    if valid.shape != points.shape[:2] or valid.dtype != torch.bool:
        raise ValueError('valid는 bool [B,N], True=실제 점이어야 합니다.')
    if not valid.any(-1).all() or not torch.isfinite(points[valid]).all():
        raise ValueError('각 점군에 유한한 실제 점이 하나 이상 필요합니다.')


def normalize_points(points: Tensor, valid: Tensor, eps=1e-6) -> Tensor:
    """점군별 중심을 빼고 가장 먼 실제 점의 반지름으로 나눈다.

    데이터셋 전체 통계를 fit하는 표준화가 아니라 한 입력의 기하 정규화다.
    절대 위치/물체 크기가 정답에 필요하면 이 정규화로 정보가 사라지므로 끈다.
    NaN 패딩은 곱셈으로 지우지 말고 연산 전에 where로 제거한다.
    """
    validate_points(points, valid)
    safe = torch.where(valid[..., None], points, torch.zeros_like(points))
    center = safe.sum(1, keepdim=True) / valid.sum(1)[:, None, None]
    centered = torch.where(valid[..., None], safe-center, torch.zeros_like(safe))
    radius = centered.norm(dim=-1).amax(1).clamp_min(eps)
    return centered / radius[:, None, None]


def masked_max(features: Tensor, valid: Tensor) -> Tensor:
    """[B,N,D]의 점 N축을 대칭 집계해 [B,D] 반환. 0 패딩은 최대값 후보가 아님."""
    if features.shape[:2] != valid.shape or not valid.any(1).all():
        raise ValueError('features/mask 크기 또는 유효 점을 확인하세요.')
    return features.masked_fill(~valid[..., None], -torch.inf).amax(dim=1)


def shared_mlp(*dims: int) -> nn.Sequential:
    """Linear는 마지막 축에 적용되므로 모든 점에 같은 가중치를 공유한다.

    원본은 주로 shared Conv+BatchNorm을 쓴다. 여기서는 점별 LayerNorm을 써
    패딩 수와 배치 크기가 정규화 통계를 바꾸지 않게 했다(명시적인 변형).
    """
    layers = []
    for cin, cout in zip(dims[:-1], dims[1:]):
        layers.extend((nn.Linear(cin, cout), nn.LayerNorm(cout), nn.ReLU()))
    return nn.Sequential(*layers)


class TransformNet(nn.Module):
    """공유 MLP + max + FC로 [B,K,K] 정렬 행렬 예측. 초기 출력은 항등행렬."""
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.point_mlp = shared_mlp(channels, 32, 64)
        self.global_mlp = shared_mlp(64, 64, 32)
        self.final = nn.Linear(32, channels*channels)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, features, valid):
        global_feature = masked_max(self.point_mlp(features), valid)
        delta = self.final(self.global_mlp(global_feature)).reshape(-1, self.channels, self.channels)
        identity = torch.eye(self.channels, dtype=features.dtype, device=features.device)
        return delta + identity[None]


def orthogonal_regularizer(transform: Tensor) -> Tensor:
    """mean_B sum_(i,j) (T T^T - I)^2. 0이면 직교하지만 회전만인 것은 아니다.

    원본 구현과 reduction 상수는 다를 수 있어 regularizer_weight도 같이 검토한다.
    반사(det=-1)도 직교이며, 이 벌점이 모든 회전 불변성을 보장하지 않는다.
    """
    k = transform.shape[-1]
    identity = torch.eye(k, device=transform.device, dtype=transform.dtype)
    return (transform @ transform.transpose(-1, -2)-identity).square().sum((-2, -1)).mean()


class TinyPointNet(nn.Module):
    """입력 B×N×3 -> 전역 분류 B×C와 점별 분할 B×N×P를 함께 제공.

    분할은 local feature와 각 점으로 복제한 global feature를 연결한다.
    global만 모든 점에 복사하면 각 점의 구별 정보가 부족해진다.
    """
    def __init__(self, classes=4, parts=2, width=32, input_tnet=True, feature_tnet=True):
        super().__init__()
        if min(classes, parts, width) < 1:
            raise ValueError('classes/parts/width는 양수여야 합니다.')
        self.config = dict(classes=classes, parts=parts, width=width,
                           input_tnet=input_tnet, feature_tnet=feature_tnet)
        self.input_tnet = TransformNet(3) if input_tnet else None
        self.local = shared_mlp(3, width, width)
        self.feature_tnet = TransformNet(width) if feature_tnet else None
        self.high = shared_mlp(width, 64, 128)
        self.classifier = nn.Sequential(*shared_mlp(128, 64), nn.Linear(64, classes))
        self.segmenter = nn.Sequential(*shared_mlp(width+128, 64, 32), nn.Linear(32, parts))

    def forward(self, points: Tensor, valid: Tensor | None = None):
        if valid is None:
            valid = torch.ones(points.shape[:2], dtype=torch.bool, device=points.device)
        validate_points(points, valid)
        points = torch.where(valid[..., None], points, torch.zeros_like(points))
        input_transform = None
        if self.input_tnet is not None:
            input_transform = self.input_tnet(points, valid)       # [B,3,3]
            points = points @ input_transform                     # 행벡터 규약
        local = self.local(points)                                # [B,N,width]
        feature_transform = None
        if self.feature_tnet is not None:
            feature_transform = self.feature_tnet(local, valid)   # [B,width,width]
            local = local @ feature_transform
        global_feature = masked_max(self.high(local), valid)      # [B,128]
        global_per_point = global_feature[:, None].expand(-1, points.shape[1], -1)
        point_logits = self.segmenter(torch.cat((local, global_per_point), dim=-1))
        # 패딩 출력 0은 편의상 표시다. loss에서 반드시 valid/-100으로 다시 제외한다.
        point_logits = torch.where(valid[..., None], point_logits, torch.zeros_like(point_logits))
        return dict(class_logits=self.classifier(global_feature), point_logits=point_logits,
                    input_transform=input_transform, feature_transform=feature_transform)


def pointnet_loss(output, class_ids, point_labels, valid, task='both', regularizer_weight=1e-3):
    """CE에는 softmax 전 logits. 분할은 유효한 점의 CE 평균으로 계산한다."""
    if task not in ('classification', 'segmentation', 'both'):
        raise ValueError('task를 확인하세요.')
    loss = output['class_logits'].sum()*0
    if task in ('classification', 'both'):
        if class_ids.dtype != torch.long:
            raise ValueError('class_ids는 long이어야 합니다.')
        loss = loss + F.cross_entropy(output['class_logits'], class_ids)
    if task in ('segmentation', 'both'):
        if point_labels.dtype != torch.long or point_labels.shape != valid.shape:
            raise ValueError('point_labels는 long[B,N]이어야 합니다.')
        supervised = valid & (point_labels != -100)
        if not supervised.any():
            raise ValueError('분할 학습에는 유효한 정답 점이 필요합니다.')
        loss = loss + F.cross_entropy(output['point_logits'][supervised], point_labels[supervised])
    transform = output['feature_transform']
    if transform is not None:
        loss = loss + regularizer_weight * orthogonal_regularizer(transform)
    return loss


def segmentation_confusion(prediction, target, valid, parts):
    """행=GT, 열=예측인 P×P 혼동행렬. 패딩과 -100 라벨은 집계하지 않는다."""
    mask = valid & (target != -100)
    truth, guess = target[mask], prediction[mask]
    if ((truth < 0) | (truth >= parts) | (guess < 0) | (guess >= parts)).any():
        raise ValueError('분할 class id는 0부터 parts-1이어야 합니다.')
    return torch.bincount(truth*parts+guess,minlength=parts*parts).reshape(parts,parts)


def mean_iou(confusion):
    """전체 데이터 confusion을 먼저 합한 뒤 IoU 계산. GT·예측 모두 없는 클래스 제외.

    배치별 IoU를 단순 평균하는 것과 다르다. 이 값은 dataset-level mIoU이며
    ShapeNet 원 평가의 instance/category 평균 규칙을 그대로 재현한 것은 아니다.
    """
    true_positive = confusion.diag().float()
    union = confusion.sum(0)+confusion.sum(1)-confusion.diag()
    present = union > 0
    if not present.any():
        return float('nan')
    return float((true_positive[present]/union[present]).mean())


def augment_points(points, point_labels=None, rotate_z=False, jitter_std=.01, generator=None):
    """점의 순서를 섞을 때 점 라벨도 동일 순열로 섞는다. 점별 대응 유지가 핵심.

    z축 회전은 라벨이 그 회전에 불변인 작업에만 켠다. '원래 x>0인 점' 같은
    좌표 기준 태스크에서는 회전 후 라벨을 재정의하거나 회전을 꺼야 한다.
    """
    x = points.clone()
    if rotate_z:
        angle = torch.rand((), generator=generator)*2*torch.pi
        c, s = angle.cos(), angle.sin()
        rotation = torch.stack((c, -s, c*0, s, c, c*0, c*0, c*0, c*0+1)).reshape(3, 3).to(x)
        x = x @ rotation.T
    if jitter_std:
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        x = x + (noise*jitter_std).clamp(-.05, .05)
    permutation = torch.randperm(len(x), generator=generator, device=x.device)
    return x[permutation], None if point_labels is None else point_labels[permutation]


def point_collate(batch):
    """batch의 (points[Mi,3], class_id, point_labels[Mi])를 패딩.

    실제 점은 앞쪽에 놓고 valid=True, 분할 라벨 패딩=-100으로 설정한다.
    길이가 다른 점군을 그대로 torch.stack하려는 오류를 막는 지점이다.
    """
    points_list, class_ids, labels_list = zip(*batch)
    maximum = max(len(x) for x in points_list)
    points = torch.zeros(len(batch), maximum, 3)
    valid = torch.zeros(len(batch), maximum, dtype=torch.bool)
    labels = torch.full((len(batch), maximum), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(points_list, labels_list)):
        if x.ndim != 2 or x.shape[-1] != 3 or len(x) == 0 or y.shape != (len(x),):
            raise ValueError('각 샘플 points[Mi,3] 및 labels[Mi]를 확인하세요.')
        points[i, :len(x)] = x
        labels[i, :len(x)] = y
        valid[i, :len(x)] = True
    return points, valid, torch.tensor(class_ids, dtype=torch.long), labels


class ToyPointClouds(Dataset):
    """구면/상자/평면/선의 4종 분류와 중심 기준 x부호 2종 분할.

    서로 다른 seed는 다른 점 표본이다. 실제 물체의 part semantics를 학습한 것은
    아니다. 점 수는 매 샘플 달라지며 전체 점군을 중심/반지름으로 정규화한다.
    """
    def __init__(self, count=128, seed=100, augment=False):
        self.count, self.seed, self.augment = count, seed, augment
    def __len__(self):
        return self.count
    def __getitem__(self, index):
        rng = torch.Generator().manual_seed(self.seed+index)
        n = int(torch.randint(40, 81, (), generator=rng))
        cls = index % 4
        x = torch.randn(n, 3, generator=rng)
        if cls == 0:  # 구면 표면
            x = F.normalize(x, dim=-1)
        elif cls == 1:  # 상자 내부
            x = torch.rand(n, 3, generator=rng)*2-1
        elif cls == 2:  # 얇은 평면
            x[:, 2] *= .02
        else:  # 얇은 선
            x[:, 1:] *= .02
        x = normalize_points(x[None], torch.ones(1,n,dtype=torch.bool))[0]
        y = (x[:, 0] >= 0).long()
        if self.augment:
            # 여기서는 좌표 기반 라벨이므로 회전/위치 jitter 없이 순서만 섞는다.
            x, y = augment_points(x, y, rotate_z=False, jitter_std=0)
        return x, cls, y


class PointFileDataset(Dataset):
    """한 샘플당 .npz: points[M,3], class_id scalar, point_labels[M].

    .npy는 points[M,3]만 담고 같은 stem의 .labels.npz에서 라벨을 읽는다.
    class-only면 point_labels 생략, segmentation-only면 class_id 생략 가능.
    bool/float 라벨을 몰래 long으로 절삭하지 않고 정수 자료형인지 먼저 확인한다.
    """
    def __init__(self, directory, task='both', normalize=True):
        self.paths = sorted(p for p in Path(directory).iterdir()
                            if p.suffix in ('.npy','.npz') and not p.name.endswith('.labels.npz'))
        self.task, self.normalize = task, normalize
        if not self.paths:
            raise ValueError(f'점군 파일 없음: {directory}')
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, index):
        path = self.paths[index]
        if path.suffix == '.npy':
            array = np.load(path, allow_pickle=False)
            label_path = path.with_suffix('.labels.npz')
            with np.load(label_path, allow_pickle=False) as data:
                record = {k:data[k].copy() for k in data.files}
            record['points'] = array
        else:
            with np.load(path, allow_pickle=False) as data:
                record = {k:data[k].copy() for k in data.files}
        x = torch.as_tensor(record['points'], dtype=torch.float32)
        if x.ndim != 2 or x.shape[1] != 3 or len(x) == 0 or not torch.isfinite(x).all():
            raise ValueError(f'{path}: points는 유한한 [M,3]이어야 합니다.')
        if self.normalize:
            x = normalize_points(x[None], torch.ones(1,len(x),dtype=torch.bool))[0]
        class_id = np.asarray(record.get('class_id', -100))
        labels = np.asarray(record.get('point_labels', np.full(len(x),-100,dtype=np.int64)))
        if class_id.size != 1 or class_id.dtype.kind not in 'iu' or labels.dtype.kind not in 'iu':
            raise ValueError('class_id/point_labels는 정수여야 합니다.')
        if labels.shape != (len(x),):
            raise ValueError('point_labels 길이는 점 수와 같아야 합니다.')
        if self.task in ('classification','both') and int(class_id.reshape(())) < 0:
            raise ValueError('분류 정답 class_id가 필요합니다.')
        if self.task in ('segmentation','both') and not (labels != -100).any():
            raise ValueError('분할 정답 point_labels가 필요합니다.')
        return x, int(class_id.reshape(())), torch.as_tensor(labels, dtype=torch.long)


def run_epoch(model, loader, task='both', device='cpu', optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, samples, class_ok, points_ok, labeled_points = 0.,0,0,0,0
    confusion = torch.zeros(model.config['parts'],model.config['parts'],dtype=torch.long,device=device)
    with torch.set_grad_enabled(training):
        for batch in loader:
            points, valid, cls, parts = (x.to(device) for x in batch)
            output = model(points, valid)
            loss = pointnet_loss(output, cls, parts, valid, task)
            if not torch.isfinite(loss):
                raise RuntimeError('PointNet loss가 NaN/Inf입니다.')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            total += float(loss.detach())*len(points)
            samples += len(points)
            # 선택하지 않은 태스크의 라벨 범위/클래스 수는 무관하다.
            # 예: 분류만 학습하는데 파일에 50개 part 라벨이 있어도 parts=2 head의
            # 혼동행렬에 넣으면 안 된다. 손실뿐 아니라 지표도 태스크별로 분리한다.
            if task in ('classification','both'):
                class_ok += int((output['class_logits'].argmax(-1) == cls).sum())
            if task in ('segmentation','both'):
                supervised = valid & (parts != -100)
                points_ok += int(((output['point_logits'].argmax(-1) == parts) & supervised).sum())
                labeled_points += int(supervised.sum())
                confusion += segmentation_confusion(output['point_logits'].argmax(-1),parts,valid,model.config['parts'])
    if not samples:
        raise ValueError('빈 DataLoader입니다.')
    # loss 표시값은 배치 loss의 샘플 가중 평균. part accuracy는 실제 점 수 기준.
    return dict(loss=total/samples,
                class_acc=class_ok/samples if task in ('classification','both') else float('nan'),
                point_acc=points_ok/labeled_points if labeled_points else float('nan'),
                point_miou=mean_iou(confusion))


def fit(train_data, val_data, *, task='both', epochs=20, batch_size=16, lr=.002,
        checkpoint='outputs/pointnet.pt', device='cpu', config=None, patience=8):
    if epochs < 1 or patience < 1:
        raise ValueError('epochs/patience는 양수여야 합니다.')
    model = TinyPointNet(**(config or {})).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    train_loader = DataLoader(train_data,batch_size=batch_size,shuffle=True,collate_fn=point_collate)
    val_loader = DataLoader(val_data,batch_size=batch_size,collate_fn=point_collate)
    path = Path(checkpoint); path.parent.mkdir(parents=True,exist_ok=True)
    best, stale, history = float('inf'),0,[]
    for epoch in range(1,epochs+1):
        train = run_epoch(model,train_loader,task,device,optimizer)
        val = run_epoch(model,val_loader,task,device)
        history.append(dict(epoch=epoch,train=train,val=val))
        print(f"epoch={epoch:02d} train={train['loss']:.4f} val={val['loss']:.4f} "
              f"class_acc={val['class_acc']:.3f} point_acc={val['point_acc']:.3f}")
        if val['loss'] < best:
            best, stale = val['loss'],0
            torch.save(dict(model=model.state_dict(),config=model.config,task=task,
                            epoch=epoch,val=val),path)
        else:
            stale += 1
            if stale >= patience:
                break
    model = load_model(path,device)
    return model,history


def load_model(checkpoint, device='cpu'):
    state = torch.load(checkpoint,map_location=device,weights_only=True)
    model = TinyPointNet(**state['config']).to(device)
    model.load_state_dict(state['model'])
    return model.eval()


@torch.no_grad()
def predict(model, point_clouds, normalize=True):
    """list[Tensor(Mi,3)] 또는 동일 길이 Tensor[B,N,3] -> class_ids, list[part_ids]."""
    samples = []
    for cloud in point_clouds:
        x = torch.as_tensor(cloud,dtype=torch.float32).cpu()
        if normalize:
            x = normalize_points(x[None],torch.ones(1,len(x),dtype=torch.bool))[0]
        samples.append((x,0,torch.full((len(x),),-100,dtype=torch.long)))
    if not samples:
        raise ValueError('입력 점군이 비어 있습니다.')
    points,valid,_,_ = point_collate(samples)
    device = next(model.parameters()).device
    model.eval()
    result = model(points.to(device),valid.to(device))
    cls = result['class_logits'].argmax(-1).cpu()
    segments = result['point_logits'].argmax(-1).cpu()
    return cls, [row[mask] for row,mask in zip(segments,valid)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['classification','segmentation','both'],default='both')
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--checkpoint',default='outputs/pointnet.pt')
    parser.add_argument('--classes',type=int,default=4)
    parser.add_argument('--parts',type=int,default=2)
    parser.add_argument('--no-tnet',action='store_true')
    parser.add_argument('--no-normalize',action='store_true',help='실데이터에서 절대 좌표/크기가 필요할 때')
    parser.add_argument('--device',default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.manual_seed(7)
    if args.data_root:
        train = PointFileDataset(args.data_root/'train',args.task,not args.no_normalize)
        val = PointFileDataset(args.data_root/'val',args.task,not args.no_normalize)
    else:
        if args.classes != 4 or args.parts != 2:
            parser.error('기본 toy 데이터는 classes=4,parts=2입니다. 변경 시 --data-root를 사용하세요.')
        train,val = ToyPointClouds(128,100,True),ToyPointClouds(48,10000)
    config = dict(classes=args.classes,parts=args.parts,
                  input_tnet=not args.no_tnet,feature_tnet=not args.no_tnet)
    model,history = fit(train,val,task=args.task,epochs=args.epochs,checkpoint=args.checkpoint,
                        config=config,device=args.device)
    points = [val[i][0] for i in range(min(3,len(val)))]
    a = predict(model,points,normalize=False)
    reloaded = load_model(args.checkpoint,args.device)
    b = predict(reloaded,points,normalize=False)
    equal = torch.equal(a[0],b[0]) and all(torch.equal(x,y) for x,y in zip(a[1],b[1]))
    print('reload predictions equal:',equal,'class predictions:',a[0].tolist())
    print('point output lengths:',[len(x) for x in a[1]])


if __name__ == '__main__':
    main()
