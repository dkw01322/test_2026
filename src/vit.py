"""시험용 소형 ViT: 데이터 → 패치 → CLS/위치 임베딩 → 학습 → 저장/추론.

실행: python -m src.vit --epochs 6
원 논문의 핵심 구조를 구현하되 폭/깊이와 학습 데이터는 축소했다.
의존성은 torch, numpy, Pillow뿐이며 사전학습 가중치를 내려받지 않는다.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


def image_tensor(image: Image.Image, size: tuple[int, int] = (32, 32)) -> torch.Tensor:
    """PIL 이미지 → float32 [3,H,W], [0,1]. size는 (H,W), PIL은 (W,H)."""
    image = image.convert('RGB').resize((size[1], size[0]), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255.0


class ImageFolderDataset(Dataset):
    """root/클래스명/*.png(jpg/jpeg). 검증셋에도 훈련셋 class_names를 전달한다."""
    def __init__(self, root, size=(32, 32), class_names=None):
        self.root, self.size = Path(root), tuple(size)
        if not self.root.is_dir():
            raise ValueError(f'이미지 폴더가 없습니다: {self.root}')
        found = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.class_names = list(class_names) if class_names is not None else found
        if set(found) - set(self.class_names):
            raise ValueError('검증 폴더에 훈련셋에 없는 클래스가 있습니다.')
        self.samples = [(p, label) for label, name in enumerate(self.class_names)
                        for p in sorted((self.root / name).glob('*'))
                        if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}]
        if not self.samples:
            raise ValueError('이미지가 없습니다.')
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as im:
            x = image_tensor(im, self.size)
        return x, torch.tensor(label, dtype=torch.long)


class ColorSquares(Dataset):
    """배경/위치/크기가 달라지는 4색 사각형 분류. 성능 벤치마크가 아닌 연결 확인용."""
    def __init__(self, count=128, size=32, seed=0):
        self.count, self.size, self.seed = count, size, seed
        self.class_names = ['red', 'green', 'blue', 'yellow']
    def __len__(self):
        return self.count
    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed + i)
        s, label = self.size, i % 4
        x = torch.rand(3, s, s, generator=g) * .1
        colors = torch.tensor([[.95,.08,.08],[.08,.95,.08],[.08,.08,.95],[.95,.95,.08]])
        side = int(torch.randint(s//2, 3*s//4+1, (), generator=g))
        y, z = torch.randint(0, s-side+1, (2,), generator=g).tolist()
        x[:, y:y+side, z:z+side] = colors[label, :, None, None]
        return x, torch.tensor(label, dtype=torch.long)


class TransformerBlock(nn.Module):
    """Pre-LN: x + Attention(LN(x)), 이어서 x + MLP(LN(x))."""
    def __init__(self, dim, heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*mlp_ratio), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(dim*mlp_ratio, dim), nn.Dropout(dropout))
    def forward(self, x):
        z = self.norm1(x)
        x = x + self.attn(z, z, z, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TinyViT(nn.Module):
    def __init__(self, image_size=(32,32), patch_size=4, dim=48, depth=2, heads=4, num_classes=4):
        super().__init__()
        image_size = tuple(image_size)
        if any(v % patch_size for v in image_size) or dim % heads:
            raise ValueError('기준 H/W는 patch_size의 배수, dim은 heads의 배수여야 합니다.')
        self.config = dict(image_size=image_size, patch_size=patch_size, dim=dim,
                           depth=depth, heads=heads, num_classes=num_classes)
        self.patch_size = patch_size
        self.base_grid = (image_size[0]//patch_size, image_size[1]//patch_size)
        # kernel=stride=P인 Conv2d는 각 P×P 패치를 같은 선형층으로 임베딩한다.
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1+self.base_grid[0]*self.base_grid[1], dim))
        self.blocks = nn.Sequential(*(TransformerBlock(dim, heads) for _ in range(depth)))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=.02)
        nn.init.trunc_normal_(self.pos_embed, std=.02)

    def position_embedding(self, grid):
        """해상도가 바뀌면 패치 위치만 2D 보간. CLS 위치는 별도로 보존한다."""
        if tuple(grid) == self.base_grid:
            return self.pos_embed
        cls_pos, patch_pos = self.pos_embed[:, :1], self.pos_embed[:, 1:]
        patch_pos = patch_pos.reshape(1, *self.base_grid, -1).permute(0,3,1,2)
        patch_pos = F.interpolate(patch_pos, size=grid, mode='bicubic', align_corners=False)
        return torch.cat([cls_pos, patch_pos.flatten(2).transpose(1,2)], dim=1)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError('입력은 float [B,3,H,W]이어야 합니다.')
        if images.shape[-2] % self.patch_size or images.shape[-1] % self.patch_size:
            raise ValueError('ViT 입력 H/W를 patch_size의 배수로 resize/pad하십시오.')
        patches = self.patch_embed(images)                  # [B,D,H/P,W/P]
        grid = patches.shape[-2:]
        tokens = patches.flatten(2).transpose(1, 2)        # [B,N,D]
        cls = self.cls_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)           # [B,1+N,D]
        tokens = tokens + self.position_embedding(grid)
        cls_feature = self.norm(self.blocks(tokens))[:, 0] # [B,D]
        return self.head(cls_feature)                     # [B,K], softmax 전 logits


@torch.no_grad()
def predict(model, images):
    """이미 전처리한 BCHW를 받아 (클래스 인덱스, 확률)을 반환한다."""
    model.eval()
    probs = model(images.to(next(model.parameters()).device)).softmax(-1)
    return probs.argmax(-1), probs


def run_epoch(model, loader, device='cpu', optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, loss_sum, correct = 0, 0.0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if labels.dtype != torch.long or labels.ndim != 1:
                raise ValueError('CE 정답은 long [B], one-hot이 아닙니다.')
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('손실에 NaN/Inf가 발생했습니다.')
            if training:
                loss.backward()
                optimizer.step()
            n = labels.numel()
            total += n
            loss_sum += loss.item()*n
            correct += (logits.argmax(-1) == labels).sum().item()
    if total == 0:
        raise ValueError('빈 DataLoader입니다.')
    return loss_sum/total, correct/total


def fit(model, train_loader, val_loader, epochs=6, lr=2e-3, patience=4,
        device='cpu', checkpoint='vit_best.pt', class_names=None):
    """검증 손실이 가장 낮은 모델을 저장/복원한다. test set으로 고르지 않는다."""
    if epochs < 1 or patience < 1:
        raise ValueError('epochs와 patience는 양수여야 합니다.')
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    best, stale, history = float('inf'), 0, []
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs+1):
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   val_loss=val_loss, val_acc=val_acc)
        history.append(row)
        print(f'epoch={epoch:02d} train={train_loss:.4f} val={val_loss:.4f} acc={val_acc:.3f}')
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            config=model.config, epoch=epoch, val_loss=best,
                            class_names=class_names), path)
        else:
            stale += 1
            if stale >= patience:
                break
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state['model'])
    model.eval()
    return history, state


def load_model(checkpoint, device='cpu'):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = TinyViT(**state['config']).to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state.get('class_names')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--data-root', type=Path, help='train/클래스명, val/클래스명 폴더')
    p.add_argument('--image', type=Path, help='checkpoint를 읽어 이미지 1장 추론')
    p.add_argument('--checkpoint', default='runs/vit_best.pt')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    if args.image:
        model, names = load_model(args.checkpoint, args.device)
        with Image.open(args.image) as im:
            x = image_tensor(im, tuple(model.config['image_size']))[None]
        idx, prob = predict(model, x)
        label = names[idx.item()] if names else idx.item()
        print({'label':label, 'probability':float(prob.max())})
        return
    if args.data_root:
        train = ImageFolderDataset(args.data_root/'train')
        val = ImageFolderDataset(args.data_root/'val', class_names=train.class_names)
    else:
        train, val = ColorSquares(128, seed=0), ColorSquares(48, seed=10000)
    model = TinyViT(num_classes=len(train.class_names))
    fit(model, DataLoader(train, batch_size=16, shuffle=True),
        DataLoader(val, batch_size=16), epochs=args.epochs, device=args.device,
        checkpoint=args.checkpoint, class_names=train.class_names)
    restored, names = load_model(args.checkpoint, args.device)
    print('best checkpoint 복원 완료:', names, predict(restored, val[0][0][None])[0].item())

if __name__ == '__main__':
    main()
