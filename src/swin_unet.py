"""시험용 소형 Swin-Unet: shifted-window/상대 위치/merge/expand/skip의 실제 구현.

실행: python -m src.swin_unet --epochs 6
원 논문의 4단계를 2단계로 줄인 교육용 모델이며 논문 성능 재현 모델은 아니다.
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


def window_partition(x, window_size):
    """[B,H,W,C] → [B*nW,M*M,C]. 윈도우 순서: batch→행→열."""
    b, h, w, c = x.shape
    m = window_size
    if h % m or w % m:
        raise ValueError('window_partition 전에 H/W를 윈도우 크기의 배수로 pad하십시오.')
    return x.reshape(b,h//m,m,w//m,m,c).permute(0,1,3,2,4,5).reshape(-1,m*m,c)


def window_reverse(windows, window_size, height, width, batch_size):
    """window_partition의 정확한 역변환. reshape로 stride 문제도 피한다."""
    m, c = window_size, windows.shape[-1]
    if height % m or width % m:
        raise ValueError('height/width가 window_size의 배수여야 합니다.')
    return windows.reshape(batch_size,height//m,width//m,m,m,c).permute(0,1,3,2,4,5).reshape(batch_size,height,width,c)


def build_attention_mask(height, width, window_size, shift_size, device=None):
    """반환: allowed[nW,M²,M²], pad 크기, 실제 shift. True=attention 허용.

    1) 원래 유효한 토큰만 query/key로 허용한다.
    2) torch.roll로 양 끝이 붙더라도 원래 멀리 떨어진 영역 사이의 attention은 막는다.
       일반적인 이웃 윈도우 사이 연결은 유지한다.
    """
    m = window_size
    hp, wp = ((height+m-1)//m)*m, ((width+m-1)//m)*m
    shift = shift_size if min(height,width) > m else 0
    if not 0 <= shift_size < m:
        raise ValueError('0 <= shift_size < window_size여야 합니다.')
    valid = torch.zeros(1,hp,wp,1, dtype=torch.bool, device=device)
    valid[:, :height, :width] = True
    if shift:
        valid = torch.roll(valid, shifts=(-shift,-shift), dims=(1,2))
    valid_w = window_partition(valid, m).squeeze(-1)
    allowed = valid_w[:, :, None] & valid_w[:, None, :]
    if shift:
        # 공식 Swin의 3×3 영역 번호: cyclic shift 때문에 생긴 wrap 경계만 분리한다.
        regions = torch.zeros(1,hp,wp,1, dtype=torch.long, device=device)
        hs = (slice(0,-m), slice(-m,-shift), slice(-shift,None))
        ws = (slice(0,-m), slice(-m,-shift), slice(-shift,None))
        label = 0
        for h_slice in hs:
            for w_slice in ws:
                regions[:,h_slice,w_slice] = label
                label += 1
        region_w = window_partition(regions,m).squeeze(-1)
        allowed &= region_w[:, :, None] == region_w[:, None, :]
    return allowed, (hp,wp), shift


class WindowAttention(nn.Module):
    """M×M 로컬 attention + 학습 가능한 상대 위치 bias."""
    def __init__(self, dim, heads, window_size):
        super().__init__()
        if dim % heads:
            raise ValueError('dim은 heads로 나누어져야 합니다.')
        self.dim, self.heads, self.m = dim, heads, window_size
        self.qkv, self.proj = nn.Linear(dim,3*dim), nn.Linear(dim,dim)
        m = window_size
        self.relative_bias = nn.Parameter(torch.zeros((2*m-1)**2, heads))
        yy, xx = torch.meshgrid(torch.arange(m), torch.arange(m), indexing='ij')
        coords = torch.stack((yy,xx)).flatten(1)
        diff = coords[:,:,None] - coords[:,None,:]  # [2,M²,M²]
        index = (diff[0]+m-1)*(2*m-1) + diff[1]+m-1
        self.register_buffer('relative_index', index, persistent=False)
        nn.init.trunc_normal_(self.relative_bias, std=.02)

    def forward(self, x, allowed):
        nw, length, dim = x.shape
        qkv = self.qkv(x).reshape(nw,length,3,self.heads,dim//self.heads).permute(2,0,3,1,4)
        q,k,v = qkv.unbind(0)                   # [B*nW,heads,M²,head_dim]
        logits = (q @ k.transpose(-2,-1)) * ((dim//self.heads)**-.5)
        bias = self.relative_bias[self.relative_index].permute(2,0,1)
        logits = logits + bias[None]
        mask = allowed[:,None]                 # head 방향으로 broadcast
        # pad query처럼 허용 key가 하나도 없는 행도 NaN 없이 0으로 처리한다.
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        weights = logits.softmax(-1).masked_fill(~mask,0)
        weights = weights / weights.sum(-1,keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        out = (weights @ v).transpose(1,2).reshape(nw,length,dim)
        out = self.proj(out)
        return out * allowed.any(-1,keepdim=True).to(out.dtype)


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, window_size=4, shift_size=0):
        super().__init__()
        self.m, self.shift = window_size, shift_size
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, window_size)
        self.mlp = nn.Sequential(nn.Linear(dim,4*dim),nn.GELU(),nn.Linear(4*dim,dim))

    def forward(self, x):
        b,h,w,c = x.shape
        allowed, (hp,wp), shift = build_attention_mask(h,w,self.m,self.shift,x.device)
        z = self.norm1(x)
        # BHWC에서 마지막 채널은 pad하지 않고 W/H의 오른쪽·아래쪽만 채운다.
        z = F.pad(z, (0,0,0,wp-w,0,hp-h))
        if shift:
            z = torch.roll(z, shifts=(-shift,-shift), dims=(1,2))
        windows = window_partition(z,self.m)
        windows = self.attn(windows,allowed.repeat(b,1,1))
        z = window_reverse(windows,self.m,hp,wp,b)
        if shift:
            z = torch.roll(z, shifts=(shift,shift), dims=(1,2))
        x = x + z[:,:h,:w]
        return x + self.mlp(self.norm2(x))


def stage(dim, heads, window_size):
    """W-MSA 다음에 SW-MSA. 단순 roll만 하고 mask를 빼먹으면 양끝이 섞인다."""
    return nn.Sequential(SwinBlock(dim,heads,window_size,0),
                         SwinBlock(dim,heads,window_size,window_size//2))


class PatchMerging(nn.Module):
    """[B,H,W,C] → 이웃 4개 연결 [B,H/2,W/2,4C] → LN → Linear(4C,2C)."""
    def __init__(self, dim):
        super().__init__()
        self.norm, self.reduction = nn.LayerNorm(4*dim), nn.Linear(4*dim,2*dim,bias=False)
    def forward(self,x):
        if x.shape[1]%2 or x.shape[2]%2:
            raise ValueError('PatchMerging에는 짝수 H/W가 필요합니다.')
        x = torch.cat((x[:,0::2,0::2], x[:,1::2,0::2],
                       x[:,0::2,1::2], x[:,1::2,1::2]), dim=-1)
        return self.reduction(self.norm(x))


class PatchExpanding(nn.Module):
    """학습 가능한 Linear 후 채널→공간 재배치. bilinear resize로 대체하지 않는다."""
    def __init__(self, in_dim, out_dim, scale=2):
        super().__init__()
        self.scale, self.out_dim = scale, out_dim
        self.expand = nn.Linear(in_dim,scale*scale*out_dim,bias=False)
        self.norm = nn.LayerNorm(out_dim)
    def forward(self,x):
        b,h,w,_ = x.shape
        r,c = self.scale,self.out_dim
        x = self.expand(x).reshape(b,h,w,r,r,c)
        x = x.permute(0,1,3,2,4,5).reshape(b,h*r,w*r,c)
        return self.norm(x)


class TinySwinUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, dim=24, patch_size=4, window_size=4, heads=3):
        super().__init__()
        self.config = dict(in_channels=in_channels,out_channels=out_channels,dim=dim,
                           patch_size=patch_size,window_size=window_size,heads=heads)
        self.patch_size = patch_size
        self.embed = nn.Conv2d(in_channels,dim,patch_size,patch_size)
        self.patch_norm = nn.LayerNorm(dim)
        self.encoder = stage(dim,heads,window_size)
        self.merge = PatchMerging(dim)
        self.bottleneck = stage(2*dim,heads,window_size)
        self.expand = PatchExpanding(2*dim,dim,2)
        self.skip_fuse = nn.Linear(2*dim,dim)
        self.decoder = stage(dim,heads,window_size)
        self.final_expand = PatchExpanding(dim,dim,patch_size)
        self.head = nn.Linear(dim,out_channels)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != self.config['in_channels'] or not images.is_floating_point():
            raise ValueError('입력은 float [B,C,H,W]이어야 합니다.')
        h,w = images.shape[-2:]
        # 한 번의 merging을 위해 패치 격자를 짝수로 만든다. 출력에서 원래 크기로 crop.
        factor = self.patch_size*2
        ph,pw = (-h)%factor,(-w)%factor
        x = F.pad(images,(0,pw,0,ph))
        x = self.patch_norm(self.embed(x).permute(0,2,3,1))
        skip = self.encoder(x)                            # [B,H'/P,W'/P,C]
        x = self.bottleneck(self.merge(skip))             # [B,H'/2P,W'/2P,2C]
        x = self.expand(x)                               # [B,H'/P,W'/P,C]
        x = self.decoder(self.skip_fuse(torch.cat([x,skip],dim=-1)))
        logits = self.head(self.final_expand(x)).permute(0,3,1,2)
        return logits[:,:,:h,:w]                         # [B,K,H,W], sigmoid 전


class BinaryMaskDataset(Dataset):
    """root/images/name.png와 root/masks/name.png. mask는 0/1 또는 0/255만 허용."""
    def __init__(self, root, size=(32,32), augment=False):
        root=Path(root)
        self.size,self.augment=tuple(size),augment
        self.samples=[]
        seen=set()
        for path in sorted((root/'images').glob('*')):
            if path.suffix.lower() not in {'.png','.jpg','.jpeg'}:
                continue
            if path.stem in seen:
                raise ValueError('같은 stem의 이미지가 중복되었습니다.')
            seen.add(path.stem)
            mask=root/'masks'/f'{path.stem}.png'
            if not mask.exists():
                raise ValueError(f'대응 mask가 없습니다: {mask}')
            self.samples.append((path,mask))
        if not self.samples:
            raise ValueError('이미지가 없습니다.')
    def __len__(self):
        return len(self.samples)
    def __getitem__(self,i):
        ip,mp=self.samples[i]
        with Image.open(ip) as im, Image.open(mp) as mask:
            if im.size != mask.size:
                raise ValueError('원본 이미지와 mask 크기가 다릅니다.')
            raw=np.asarray(mask)
            if raw.ndim != 2 or not np.isin(raw,[0,1,255]).all():
                raise ValueError('이진 단일채널 mask만 허용합니다.')
            size=(self.size[1],self.size[0])
            x=torch.from_numpy(np.array(im.convert('RGB').resize(size,Image.Resampling.BILINEAR),copy=True)).permute(2,0,1).float()/255
            y=torch.from_numpy(np.array(mask.resize(size,Image.Resampling.NEAREST),copy=True)>0)[None].float()
        # 이미지와 mask에 같은 기하 변환을 적용한다. 각자 random flip 하면 정답이 깨진다.
        if self.augment and torch.rand(())<.5:
            x,y=x.flip(-1),y.flip(-1)
        return x,y


class Rectangles(Dataset):
    def __init__(self,count=96,size=32,seed=0):
        self.count,self.size,self.seed=count,size,seed
    def __len__(self):
        return self.count
    def __getitem__(self,i):
        s=self.size
        g=torch.Generator().manual_seed(self.seed+i)
        y=torch.zeros(1,s,s)
        h,w=torch.randint(s//4,3*s//4,(2,),generator=g).tolist()
        top=int(torch.randint(s-h+1,(),generator=g))
        left=int(torch.randint(s-w+1,(),generator=g))
        y[:,top:top+h,left:left+w]=1
        x=torch.rand(3,s,s,generator=g)*.1+y*.8
        return x,y


def segmentation_loss(logits,target):
    """이진 분할: BCEWithLogits + 샘플별 soft Dice. sigmoid를 BCE 앞에 넣지 않는다."""
    if logits.shape != target.shape:
        raise ValueError(f'logits/target shape 불일치: {logits.shape}, {target.shape}')
    if not target.is_floating_point() or not torch.isfinite(target).all() or ((target<0)|(target>1)).any():
        raise ValueError('target은 [0,1] 범위의 유한한 float여야 합니다.')
    prob=logits.sigmoid()
    inter=(prob*target).sum((1,2,3))
    denom=(prob+target).sum((1,2,3))
    dice=(2*inter+1e-6)/(denom+1e-6)
    return F.binary_cross_entropy_with_logits(logits,target)+(1-dice).mean()


def run_epoch(model,loader,device='cpu',optimizer=None):
    training=optimizer is not None
    model.train(training)
    total,loss_sum,dice_sum=0,0.,0.
    with torch.set_grad_enabled(training):
        for images,target in loader:
            images,target=images.to(device),target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits=model(images)
            loss=segmentation_loss(logits,target)
            if not torch.isfinite(loss):
                raise ValueError('손실에 NaN/Inf가 있습니다.')
            if training:
                loss.backward()
                optimizer.step()
            pred=logits.detach().sigmoid()>=.5
            hard=(2*(pred*target).sum((1,2,3))+1e-6)/(pred.sum((1,2,3))+target.sum((1,2,3))+1e-6)
            n=images.shape[0]
            total+=n
            loss_sum+=loss.item()*n
            dice_sum+=hard.sum().item()
    if not total:
        raise ValueError('빈 DataLoader입니다.')
    return loss_sum/total,dice_sum/total


def fit(model,train_loader,val_loader,epochs=6,lr=2e-3,patience=4,device='cpu',checkpoint='swin_best.pt'):
    if epochs<1 or patience<1:
        raise ValueError('epochs와 patience는 양수여야 합니다.')
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    path=Path(checkpoint)
    path.parent.mkdir(parents=True,exist_ok=True)
    history,best,stale=[],float('inf'),0
    for epoch in range(1,epochs+1):
        tr,td=run_epoch(model,train_loader,device,optimizer)
        va,vd=run_epoch(model,val_loader,device)
        history.append(dict(epoch=epoch,train_loss=tr,val_loss=va,val_dice=vd))
        print(f'epoch={epoch:02d} train={tr:.4f} val={va:.4f} dice={vd:.3f}')
        if va<best:
            best,stale=va,0
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),config=model.config,
                            epoch=epoch,val_loss=va),path)
        else:
            stale+=1
            if stale>=patience:
                break
    state=torch.load(path,map_location=device,weights_only=True)
    model.load_state_dict(state['model'])
    model.eval()
    return history,state


def load_model(checkpoint,device='cpu'):
    state=torch.load(checkpoint,map_location=device,weights_only=True)
    model=TinySwinUNet(**state['config']).to(device)
    model.load_state_dict(state['model'])
    return model.eval()


@torch.no_grad()
def predict(model,images,threshold=.5):
    model.eval()
    probs=model(images.to(next(model.parameters()).device)).sigmoid()
    return probs>=threshold,probs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--data-root',type=Path,help='train/images,masks와 val/images,masks')
    p.add_argument('--checkpoint',default='runs/swin_best.pt')
    p.add_argument('--device',default='cpu')
    p.add_argument('--image',type=Path,help='저장한 모델로 원본 크기 이미지 추론')
    p.add_argument('--output',type=Path,default=Path('runs/swin_mask.png'))
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    if args.image:
        model=load_model(args.checkpoint,args.device)
        with Image.open(args.image) as im:
            x=torch.from_numpy(np.array(im.convert('RGB'),copy=True)).permute(2,0,1).float()/255
        mask,_=predict(model,x[None])
        args.output.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(mask[0,0].cpu().numpy().astype(np.uint8)*255).save(args.output)
        print('분할 mask 저장:',args.output)
        return
    if args.data_root:
        train=BinaryMaskDataset(args.data_root/'train',augment=True)
        val=BinaryMaskDataset(args.data_root/'val')
    else:
        train,val=Rectangles(96,seed=0),Rectangles(32,seed=10000)
    model=TinySwinUNet()
    fit(model,DataLoader(train,batch_size=8,shuffle=True),DataLoader(val,batch_size=8),
        epochs=args.epochs,device=args.device,checkpoint=args.checkpoint)
    restored=load_model(args.checkpoint,args.device)
    print('best checkpoint 복원 완료, 출력 크기:',tuple(predict(restored,val[0][0][None])[0].shape))

if __name__=='__main__':
    main()
