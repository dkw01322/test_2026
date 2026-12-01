"""Depth Anything V1의 시험용 구성 요소와 끝까지 실행되는 작은 깊이 예제.

원 DINOv2+DPT 모델이나 대규모 학습의 복제가 아니다. 작은 CNN의 여러 해상도
특징을 합치는 decoder를 사용한다. 원문에 가까운 median 기반 상대 깊이 손실,
일반적인 LS scale/shift 정렬, teacher/student 경로를 구분하여 제공한다.

실행: python -m src.depth_anything_toy --mode both --epochs 8
실데이터: DATA/{train,val}/{images/*.png,depths/*.npy}, 깊이는 양수 float.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def _masked_pair(pred: Tensor, target: Tensor, valid: Tensor):
    """NaN*0도 NaN이므로 산술 전에 invalid 값을 0으로 치환한다."""
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 1:
        raise ValueError("pred/target은 같은 [N,1,H,W]이어야 합니다.")
    if valid.shape != pred.shape or valid.dtype != torch.bool:
        raise ValueError("valid는 같은 크기의 bool이어야 합니다.")
    if not torch.isfinite(pred[valid]).all() or not torch.isfinite(target[valid]).all():
        raise ValueError("유효한 픽셀의 예측/정답은 유한해야 합니다.")
    return torch.where(valid, pred, 0), torch.where(valid, target, 0)


def masked_l1(pred, target, valid):
    """배치 전체 유효 픽셀의 MAE. 전부 invalid이면 경사가 연결된 0 반환."""
    p, t = _masked_pair(pred, target, valid)
    return (p-t).abs().sum() / valid.sum().clamp_min(1)


def scale_shift_align(pred, target, valid, eps=1e-8):
    """샘플별 min_{a,b} Σ_valid (a*pred+b-target)^2의 닫힌 해.

    평균 중심화하면 a=cov(pred,target)/var(pred), b=mean_t-a*mean_p.
    상수 예측/한 점만 유효하면 scale을 식별할 수 없으므로 a=1, b=평균 차이.
    유효 픽셀이 없으면 a=1,b=0이며 정렬 출력은 0. 이 LS 방식은 원 V1의
    median 정규화식과 다른 선택이다. 음의 a도 허용하므로 방향 반전까지 맞춘다.
    """
    p, t = _masked_pair(pred, target, valid)
    dims = (1,2,3)
    count = valid.sum(dims, keepdim=True).clamp_min(1)
    mean_p, mean_t = p.sum(dims, keepdim=True)/count, t.sum(dims, keepdim=True)/count
    centered_p = torch.where(valid, p-mean_p, 0)
    centered_t = torch.where(valid, t-mean_t, 0)
    var = centered_p.square().sum(dims, keepdim=True)/count
    cov = (centered_p*centered_t).sum(dims, keepdim=True)/count
    # torch.where의 미선택 분기도 계산되므로 나눗셈의 분모 자체도 보호한다.
    scale = torch.where(var > eps, cov/var.clamp_min(eps), torch.ones_like(var))
    shift = mean_t-scale*mean_p
    aligned = torch.where(valid, scale*p+shift, 0)
    return aligned, scale, shift


def median_normalize(values: Tensor, valid: Tensor, eps=1e-6):
    """V1 방식: 유효 픽셀의 median을 빼고 평균 절대편차로 나눈다.

    각 이미지가 서로 다른 depth scale/shift를 가질 수 있으므로 샘플별 계산.
    가변 개수의 masked median은 짧은 batch 루프로 명료하게 구현한다.
    양의 affine 변환에 불변. 음의 scale은 가까움/멀어짐을 뒤집으므로 불변 아님.
    """
    if values.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError("values/valid는 같은 크기이며 valid는 bool이어야 합니다.")
    clean = torch.where(valid, values, 0)
    if not torch.isfinite(clean).all():
        raise ValueError("유효 픽셀에 NaN/Inf가 있습니다.")
    normalized = []
    for row, mask in zip(clean, valid):
        selected = row[mask]
        if selected.numel() == 0:
            normalized.append(row*0)
            continue
        center = selected.median()
        scale = (selected-center).abs().mean().clamp_min(eps)
        normalized.append(torch.where(mask, (row-center)/scale, 0))
    return torch.stack(normalized)


def affine_invariant_l1(pred, target, valid):
    """원 V1의 median/MAD 형태. 각 샘플 loss를 동일 가중 평균한다."""
    p, t = _masked_pair(pred, target, valid)
    p, t = median_normalize(p,valid), median_normalize(t,valid)
    per_sample = (p-t).abs().sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)
    usable = valid.flatten(1).any(1)
    return (per_sample*usable).sum()/usable.sum().clamp_min(1)


def gradient_loss(pred, target, valid):
    """인접 두 픽셀이 모두 유효한 곳에서만 x/y 차분의 차이를 비교한다.

    depth 그 자체의 매끄러움이 아니라 '예측-정답 경계의 차이'를 벌점화한다.
    원 V1 주 손실에 자동 포함되는 항이 아니며 시험용 선택적 regularizer이다.
    """
    p, t = _masked_pair(pred,target,valid)
    residual = p-t
    vx = valid[...,1:] & valid[...,:-1]
    vy = valid[...,1:,:] & valid[...,:-1,:]
    gx = (residual[...,1:]-residual[...,:-1]).abs()
    gy = (residual[...,1:,:]-residual[...,:-1,:]).abs()
    return ((gx*vx).sum()+(gy*vy).sum())/(vx.sum()+vy.sum()).clamp_min(1)


def depth_loss(pred, target, valid, kind="metric", gradient_weight=.1):
    """metric는 절대 값, median/scale_shift는 정렬 뒤의 상대 구조를 학습한다."""
    p,t = _masked_pair(pred,target,valid)
    if kind == "metric":
        data = masked_l1(p,t,valid)
    elif kind == "median":
        data = affine_invariant_l1(p,t,valid)
        p,t = median_normalize(p,valid), median_normalize(t,valid)
    elif kind == "scale_shift":
        p,_,_ = scale_shift_align(p,t,valid)
        data = masked_l1(p,t,valid)
    else:
        raise ValueError("kind는 metric/median/scale_shift입니다.")
    return data + gradient_weight*gradient_loss(p,t,valid)


def feature_cosine_loss(student_features, frozen_features, valid=None, margin=.9):
    """BCHW에서 채널 축 cosine. 높은 유사도는 더 강요하지 않는 tolerance.

    예제에서는 작은 teacher CNN을 frozen feature 기준으로 사용한다.
    원 논문은 사전학습된 DINOv2의 semantic feature를 사용하므로 같은 실험이 아니다.
    """
    if student_features.shape != frozen_features.shape or student_features.ndim != 4:
        raise ValueError("같은 크기의 [N,C,Hf,Wf] 특징이 필요합니다.")
    cosine = F.cosine_similarity(student_features, frozen_features.detach(),dim=1)
    active = cosine < margin
    if valid is not None:
        mask = F.interpolate(valid.float(),size=cosine.shape[-2:],mode="nearest")[:,0].bool()
        active &= mask
    return ((1-cosine)*active).sum()/active.sum().clamp_min(1)


def paired_horizontal_flip(image, depth, valid):
    """image CHW/BCHW, depth/mask의 마지막 W 축을 모두 같은 방향으로 뒤집는다."""
    return image.flip(-1), depth.flip(-1), valid.flip(-1)


def photometric_augment(images):
    """밝기/색/잡음/약한 blur만 적용: 픽셀 위치를 바꾸지 않아 pseudo target 유지."""
    gain = .85 + .3*torch.rand(len(images),3,1,1,device=images.device)
    out = (images*gain + .02*torch.randn_like(images)).clamp(0,1)
    if torch.rand((),device=images.device) < .5:
        out = F.avg_pool2d(F.pad(out,(1,1,1,1),mode="replicate"),3,stride=1)
    return out


def cutmix_unlabeled(images, pseudo, valid, permutation=None):
    """두 이미지/teacher target의 대응을 유지. 영역별 상대손실용 두 mask 반환.

    하나의 혼합 depth를 전체 이미지에서 한 번 정렬하면 서로 다른 원본의 scale을
    섞게 된다. 반환된 mask_a/mask_b로 각 원본과 따로 비교해야 한다.
    """
    n,_,h,w = images.shape
    permutation = torch.randperm(n,device=images.device) if permutation is None else permutation
    region = torch.zeros(n,1,h,w,dtype=torch.bool,device=images.device)
    top,left = h//4,w//4
    region[...,top:top+max(1,h//2),left:left+max(1,w//2)] = True
    mixed = torch.where(region,images,images[permutation])
    return mixed, pseudo, pseudo[permutation], valid&region, valid[permutation]&~region


def cutmix_relative_loss(pred, target_a, target_b, mask_a, mask_b):
    """각 원본 영역을 독립 정규화하고 유효 영역 면적으로 가중 평균."""
    total = pred.new_zeros(())
    used = 0
    for i in range(len(pred)):
        ma,mb = mask_a[i:i+1],mask_b[i:i+1]
        na,nb = ma.sum(),mb.sum()
        if int(na+nb)==0:
            total = total + torch.where(ma,pred[i:i+1],0).sum()*0
            continue
        la = affine_invariant_l1(pred[i:i+1],target_a[i:i+1],ma)
        lb = affine_invariant_l1(pred[i:i+1],target_b[i:i+1],mb)
        total = total + (na*la+nb*lb)/(na+nb)
        used += 1
    return total/max(used,1)


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(nn.Conv2d(cin,cout,3,stride,padding=1),nn.GELU(),
                         nn.Conv2d(cout,cout,3,padding=1),nn.GELU())


class TinyDepthNet(nn.Module):
    """3단계 CNN + 여러 해상도 fusion. DPT의 '다중 수준 융합'만 축소 차용.

    입력 [N,3,H,W] float[0,1] -> 양수 [N,1,H,W]. ViT token reassemble이나
    DPT 원 decoder가 아니다. output 단위는 dataset의 representation과 loss로 결정.
    """
    def __init__(self, width=12):
        super().__init__()
        self.config = {"width":width}
        self.enc1,self.enc2,self.enc3 = ConvBlock(3,width),ConvBlock(width,2*width,2),ConvBlock(2*width,4*width,2)
        self.proj2,self.proj3 = nn.Conv2d(2*width,width,1),nn.Conv2d(4*width,width,1)
        self.fuse2,self.fuse1 = ConvBlock(width,width),ConvBlock(width,width)
        self.head = nn.Conv2d(width,1,1)

    def forward(self,images,return_features=False):
        if images.ndim!=4 or images.shape[1]!=3 or not images.is_floating_point():
            raise ValueError("images는 float [N,3,H,W]여야 합니다.")
        f1=self.enc1(images)                   # [N,D,H,W]
        f2=self.enc2(f1)                       # [N,2D,ceil(H/2),ceil(W/2)]
        f3=self.enc3(f2)                       # [N,4D,ceil(H/4),ceil(W/4)]
        z=self.proj3(f3)
        z=F.interpolate(z,size=f2.shape[-2:],mode="bilinear",align_corners=False)+self.proj2(f2)
        z=self.fuse2(z)
        z=F.interpolate(z,size=f1.shape[-2:],mode="bilinear",align_corners=False)+f1
        z=self.fuse1(z)
        prediction=F.softplus(self.head(z))+1e-4
        return (prediction,f3) if return_features else prediction


class ToyDepthDataset(Dataset):
    """깊이 신호가 RGB에 반영되는 합성 평면/둥근 물체. 실제 3D 렌더러는 아니다.

    depth는 0.8~2.8 범위의 양수. RGB가 depth와 상관되도록 생성해서 작은 모델도
    학습 흐름을 검증할 수 있다. 이 관계는 자연영상 일반화의 증거가 아니다.
    """
    def __init__(self,count=64,size=24,seed=10,representation="depth",augment=False):
        if representation not in ("depth","disparity"):
            raise ValueError("representation은 depth/disparity입니다.")
        self.count,self.size,self.seed,self.representation,self.augment=count,size,seed,representation,augment
    def __len__(self):return self.count
    def __getitem__(self,index):
        g=torch.Generator().manual_seed(self.seed+index)
        y,x=torch.meshgrid(torch.linspace(-1,1,self.size),torch.linspace(-1,1,self.size),indexing="ij")
        coeff=torch.rand(4,generator=g)
        depth=1.8+.25*(coeff[0]*2-1)*x+.25*(coeff[1]*2-1)*y
        bump=torch.exp(-((x-(coeff[2]-.5))**2+(y-(coeff[3]-.5))**2)/.15)
        depth=(depth-.65*bump)[None]
        signal=(depth[0]-.7)/2
        image=torch.stack((signal,.2+.7*signal,.3+.5*signal),0)
        image=(image+.015*torch.randn(image.shape,generator=g)).clamp(0,1)
        valid=torch.ones_like(depth,dtype=torch.bool)
        valid[:,0,:]=False                       # 센서 invalid border를 흉내 냄
        target=depth if self.representation=="depth" else depth.reciprocal()
        if self.augment and torch.rand(())<.5:
            image,target,valid=paired_horizontal_flip(image,target,valid)
        return image,target,valid


class DepthNpyDataset(Dataset):
    """root/images/name.png와 root/depths/name.npy. npy는 H0×W0 metric depth.

    유효값: finite & depth>0. invalid는 보존 mask로 분리한다. float depth를
    uint8/255로 나누지 않는다. nearest resize는 sparse invalid의 번짐을 피한다.
    representation='disparity'이면 유효 위치에만 1/depth; 단위는 1/(원래 단위).
    """
    def __init__(self,root,size=(24,24),representation="depth",augment=False):
        self.root,self.size,self.representation,self.augment=Path(root),tuple(size),representation,augment
        if representation not in ("depth","disparity"):raise ValueError("representation 오류")
        self.paths=sorted(p for p in (self.root/"images").iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg"})
        if not self.paths:raise ValueError("이미지가 없습니다.")
        if len({p.stem for p in self.paths})!=len(self.paths):raise ValueError("이미지 stem 중복")
        for p in self.paths:
            if not (self.root/"depths"/(p.stem+".npy")).exists():raise FileNotFoundError(p.stem+".npy")
    def __len__(self):return len(self.paths)
    def __getitem__(self,index):
        path=self.paths[index]
        depth=np.load(self.root/"depths"/(path.stem+".npy"),allow_pickle=False)
        with Image.open(path) as im:
            im=im.convert("RGB")
            if depth.ndim!=2 or depth.shape!=(im.height,im.width):raise ValueError("RGB/depth 원본 크기 불일치")
            # size는 (H,W), PIL resize는 (W,H): 이 순서 차이를 주의한다.
            image=torch.from_numpy(np.array(im.resize((self.size[1],self.size[0]),Image.Resampling.BILINEAR),copy=True)).permute(2,0,1).float()/255
        depth=torch.as_tensor(depth.copy(),dtype=torch.float32)[None,None]
        valid=torch.isfinite(depth)&(depth>0)
        depth=torch.where(valid,depth,0)
        depth=F.interpolate(depth,size=self.size,mode="nearest")[0]
        valid=F.interpolate(valid.float(),size=self.size,mode="nearest")[0].bool()
        if self.representation=="disparity":depth=torch.where(valid,depth.clamp_min(1e-8).reciprocal(),0)
        if self.augment and torch.rand(())<.5:image,depth,valid=paired_horizontal_flip(image,depth,valid)
        return image,depth,valid


class RGBOnlyDataset(Dataset):
    """깊이 파일이 전혀 없는 이미지 폴더. DataLoader 출력은 float BCHW Tensor.

    root 바로 아래의 png/jpg/jpeg를 읽는다. --unlabeled-root DATA/unlabeled/images
    처럼 실제 이미지 폴더를 지정한다. teacher가 정답을 만들므로 dummy depth나
    dummy mask를 만들지 않는다. 크기는 (H,W), RGB는 0~1이다.
    """
    def __init__(self,root,size=(24,24)):
        self.root,self.size=Path(root),tuple(size)
        self.paths=sorted(p for p in self.root.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg"})
        if not self.paths:raise ValueError(f"비라벨 이미지가 없습니다: {self.root}")
        if len(self.size)!=2 or min(self.size)<1:raise ValueError("size는 양수 (H,W)")
    def __len__(self):return len(self.paths)
    def __getitem__(self,index):
        with Image.open(self.paths[index]) as image:
            image=image.convert("RGB").resize((self.size[1],self.size[0]),Image.Resampling.BILINEAR)
            return torch.from_numpy(np.array(image,copy=True)).permute(2,0,1).float()/255


def extract_unlabeled_images(batch):
    """Tensor 배치를 [0]으로 잘라 첫 이미지로 만드는 실수를 막는다.

    지원: BCHW Tensor, (images, ...) tuple/list, {'images': images} dict.
    tuple의 나머지 라벨 필드는 사용하지 않는다. 원시 CHW 한 장은 배치가 아니므로
    명시적으로 unsqueeze(0)하거나 DataLoader로 배치화해야 한다.
    """
    if isinstance(batch,Tensor):images=batch
    elif isinstance(batch,dict):images=batch["images"]
    elif isinstance(batch,(tuple,list)) and len(batch):images=batch[0]
    else:raise ValueError("비라벨 배치는 Tensor / tuple / images 키의 dict여야 합니다.")
    if not isinstance(images,Tensor) or images.ndim!=4 or images.shape[1]!=3:
        raise ValueError("비라벨 images는 [N,3,H,W] Tensor여야 합니다.")
    if not images.is_floating_point():raise ValueError("비라벨 images를 float로 전처리하세요.")
    return images


def _batch(batch,device):return tuple(t.to(device) for t in batch)


@torch.no_grad()
def evaluate(model,loader,device="cpu",loss_kind="metric"):
    model.eval()
    total,count=0.,0
    for images,target,valid in loader:
        images,target,valid=_batch((images,target,valid),device)
        total+=float(depth_loss(model(images),target,valid,loss_kind))*len(images)
        count+=len(images)
    if count==0:raise ValueError("검증 loader가 비어 있습니다.")
    return total/count


def fit_depth(model,train_loader,val_loader,*,epochs=8,lr=.003,device="cpu",loss_kind="metric",
              checkpoint="outputs/depth.pt",representation="depth",teacher=None,
              unlabeled_loader=None,use_cutmix=False,feature_weight=0.,patience=5):
    """supervised 또는 labeled+pseudo mixed training; best val 상태를 eval로 반환.

    teacher는 clean image로 target 생성, student는 perturb image를 받는다.
    unlabeled_loader는 RGBOnlyDataset의 Tensor 또는 images를 첫 원소로 가진
    tuple/list 배치를 받을 수 있다. tuple의 depth/valid GT는 학습에 사용하지 않는다.
    pseudo mask는 finite&positive일 뿐, 잘 보정된 confidence score가 아니다.
    """
    if epochs<1 or patience<1:raise ValueError("epochs/patience는 양수")
    model=model.to(device)
    if teacher is not None:
        if teacher is model:raise ValueError("teacher와 student는 다른 객체여야 합니다.")
        if unlabeled_loader is None:raise ValueError("student 학습에는 unlabeled_loader 필요")
        teacher=teacher.to(device).requires_grad_(False).eval()
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True)
    best,stale,history=float("inf"),0,[]
    for epoch in range(1,epochs+1):
        model.train();total,count=0.,0
        unlabel_iter=iter(unlabeled_loader) if teacher is not None else None
        for batch in train_loader:
            images,target,valid=_batch(batch,device)
            optimizer.zero_grad(set_to_none=True)
            loss=depth_loss(model(images),target,valid,loss_kind)
            if teacher is not None:
                try:unlabeled_batch=next(unlabel_iter)
                except StopIteration:
                    unlabel_iter=iter(unlabeled_loader)
                    try:unlabeled_batch=next(unlabel_iter)
                    except StopIteration:raise ValueError("비라벨 DataLoader가 비어 있습니다.")
                unlabeled=extract_unlabeled_images(unlabeled_batch).to(device)
                with torch.no_grad():
                    pseudo,teacher_feat=teacher(unlabeled,return_features=True)
                    pseudo_valid=torch.isfinite(pseudo)&(pseudo>0)
                perturbed=photometric_augment(unlabeled)
                if use_cutmix:
                    mixed,ta,tb,ma,mb=cutmix_unlabeled(perturbed,pseudo,pseudo_valid)
                    pred_u=model(mixed)
                    pseudo_loss=cutmix_relative_loss(pred_u,ta,tb,ma,mb)
                else:
                    pred_u=model(perturbed)
                    pseudo_loss=affine_invariant_l1(pred_u,pseudo,pseudo_valid)
                loss=loss+.25*pseudo_loss
                if feature_weight:
                    # mixed image에는 unmixed feature를 대조하지 않는다. clean image 별도 forward.
                    _,student_feat=model(unlabeled,return_features=True)
                    loss=loss+feature_weight*feature_cosine_loss(student_feat,teacher_feat,pseudo_valid)
            if not torch.isfinite(loss):raise RuntimeError("depth loss NaN/Inf")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step()
            total+=float(loss.detach())*len(images);count+=len(images)
        if not count:raise ValueError("훈련 loader가 비어 있습니다.")
        score=evaluate(model,val_loader,device,loss_kind)
        history.append({"epoch":epoch,"train_loss":total/count,"val_loss":score})
        print(f"epoch={epoch:02d} train={total/count:.4f} val={score:.4f}")
        if score<best:
            best,stale=score,0
            torch.save({"model":model.state_dict(),"config":model.config,"representation":representation,
                        "loss_kind":loss_kind,"epoch":epoch,"val_loss":score},path)
        else:
            stale+=1
            if stale>=patience:break
    restored=load_depth_model(path,device)[0]
    model.load_state_dict(restored.state_dict())
    return model.eval(),history


def load_depth_model(path,device="cpu"):
    state=torch.load(path,map_location=device,weights_only=True)
    model=TinyDepthNet(**state["config"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval(),state


@torch.no_grad()
def predict_image(model,path,device="cpu"):
    """원본 크기를 유지한 float 출력. 상대 깊이 모델이면 값을 meter로 부르지 않는다."""
    model.eval()
    with Image.open(path) as im:
        x=torch.from_numpy(np.array(im.convert("RGB"),copy=True)).permute(2,0,1).float()[None]/255
    return model(x.to(device))[0,0].cpu().numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("supervised","student","both"),default="both")
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--teacher-epochs",type=int,default=8)
    parser.add_argument("--representation",choices=("depth","disparity"),default="depth")
    parser.add_argument("--loss",choices=("metric","median","scale_shift"),default="metric")
    parser.add_argument("--cutmix",action="store_true")
    parser.add_argument("--feature-weight",type=float,default=0.)
    parser.add_argument("--data-root",type=Path)
    parser.add_argument("--unlabeled-root",type=Path,help="깊이 정답 없이 RGB 파일만 있는 폴더")
    parser.add_argument("--checkpoint",type=Path,default=Path("outputs/depth_student.pt"))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--image",type=Path)
    parser.add_argument("--output",type=Path,default=Path("outputs/depth_prediction.npy"))
    args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(7)
    if args.image:
        model,state=load_depth_model(args.checkpoint,args.device)
        result=predict_image(model,args.image,args.device)
        args.output.parent.mkdir(parents=True,exist_ok=True);np.save(args.output,result)
        print("saved",args.output,"shape",result.shape,"representation",state["representation"],"loss",state["loss_kind"])
        return
    if args.data_root:
        train=DepthNpyDataset(args.data_root/"train",representation=args.representation,augment=True)
        val=DepthNpyDataset(args.data_root/"val",representation=args.representation)
        # 별도 비라벨 폴더가 없으면 train의 RGB만 재사용한다. depth 파일을 읽지 않는다.
        unlabeled=RGBOnlyDataset(args.data_root/"train"/"images")
    else:
        train=ToyDepthDataset(64,seed=100,representation=args.representation,augment=True)
        val=ToyDepthDataset(16,seed=900,representation=args.representation)
        unlabeled=ToyDepthDataset(64,seed=1600,representation=args.representation)
    if args.unlabeled_root:
        unlabeled=RGBOnlyDataset(args.unlabeled_root)
    tl=DataLoader(train,batch_size=8,shuffle=True);vl=DataLoader(val,batch_size=8)
    ul=DataLoader(unlabeled,batch_size=8,shuffle=True)
    teacher_path=args.checkpoint if args.mode=="supervised" else args.checkpoint.with_name(args.checkpoint.stem+"_teacher.pt")
    print("teacher supervised training")
    teacher,history=fit_depth(TinyDepthNet(),tl,vl,epochs=args.epochs if args.mode=="supervised" else args.teacher_epochs,
        device=args.device,loss_kind=args.loss,checkpoint=teacher_path,representation=args.representation)
    model=teacher
    if args.mode in ("student","both"):
        print("fresh student: labeled + clean-teacher/perturbed-student pseudo")
        model,history=fit_depth(TinyDepthNet(),tl,vl,epochs=args.epochs,device=args.device,loss_kind=args.loss,
            checkpoint=args.checkpoint,representation=args.representation,teacher=teacher,unlabeled_loader=ul,
            use_cutmix=args.cutmix,feature_weight=args.feature_weight)
    restored,state=load_depth_model(args.checkpoint,args.device)
    sample=next(iter(vl))[0].to(args.device)
    with torch.no_grad():equal=torch.allclose(model(sample),restored(sample))
    print("best validation loss",state["val_loss"],"reload equal",equal,"output",tuple(restored(sample).shape))
    print("주의: 합성 데이터 학습 경로 검증이며 원 Depth Anything 성능 재현이 아닙니다.")


if __name__=="__main__":main()
