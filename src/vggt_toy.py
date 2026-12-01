"""VGGT의 교대 attention과 다중 기하 출력을 연습하는 작은 완결 프로젝트.

실행: python -m src.vggt_toy --epochs 8
원 VGGT의 DINOv2/DPT/CoTracker2/대규모 가중치를 재현하지 않는다.
RGB 여러 장만 모델에 넣고, 정답 카메라/깊이는 손실 계산에만 사용한다.
좌표 규약: 카메라 x=오른쪽, y=아래, z=앞; depth는 광선 길이가 아니라 camera Z.
카메라 출력은 camera-to-first-camera 변환이며 원본 코드의 w2c와 혼동하지 않는다.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def pixel_grid(height: int, width: int, *, device=None, dtype=torch.float32) -> Tensor:
    """[H,W,3]의 (u,v,1). u는 열/x, v는 행/y, 정수 위치가 픽셀 중심."""
    v, u = torch.meshgrid(torch.arange(height, device=device, dtype=dtype),
                           torch.arange(width, device=device, dtype=dtype), indexing='ij')
    return torch.stack((u, v, torch.ones_like(u)), -1)


def transform_points(points: Tensor, transform: Tensor) -> Tensor:
    """[...,N...,3]와 [...,4,4]. transform의 batch 축 다음 공간 축은 자유롭다.

    열벡터 수식 p_out = R p_in + t. torch의 마지막 축을 좌표로 유지한 einsum.
    예: points[B,V,H,W,3], transform[B,V,4,4] -> [B,V,H,W,3].
    """
    if points.shape[-1] != 3 or transform.shape[-2:] != (4, 4):
        raise ValueError('points 마지막 축=3, transform 마지막 축=4,4가 필요합니다.')
    prefix = transform.shape[:-2]
    if points.shape[:len(prefix)] != prefix:
        raise ValueError('변환 행렬과 점의 batch/view 축이 다릅니다.')
    flat = points.reshape(*prefix, -1, 3)
    result = torch.einsum('...ij,...nj->...ni', transform[..., :3, :3], flat)
    result = result + transform[..., None, :3, 3]
    return result.reshape_as(points)


def backproject_depth(depth: Tensor, intrinsics: Tensor) -> Tensor:
    """depth[...,H,W], K[...,3,3] -> 카메라 좌표 [...,H,W,3].

    p_cam = Z * K^-1 [u,v,1]. depth가 유클리드 거리라면 먼저 광선을 단위화해야
    하므로 이 함수를 그대로 쓰면 안 된다. K는 이미지 resize/crop 후 값이어야 한다.
    """
    if depth.shape[:-2] != intrinsics.shape[:-2]:
        raise ValueError('depth와 K의 batch/view 축이 다릅니다.')
    grid = pixel_grid(*depth.shape[-2:], device=depth.device, dtype=depth.dtype)
    rays = torch.einsum('...ij,hwj->...hwi', torch.linalg.inv(intrinsics), grid)
    return rays * depth[..., None]


def project_points(points: Tensor, world_to_camera: Tensor, intrinsics: Tensor,
                   image_hw: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """공통 좌표의 점을 픽셀로 투영. 반환 uv[...,H,W,2], valid[...,H,W].

    일반적인 공간 축 개수에도 동작한다. valid는 앞쪽/화면 내 판정이며 가림 판정은 아니다.
    """
    camera = transform_points(points, world_to_camera)
    prefix = intrinsics.shape[:-2]
    flat = camera.reshape(*prefix, -1, 3)
    homogeneous = torch.einsum('...ij,...nj->...ni', intrinsics, flat).reshape_as(camera)
    positive = camera[..., 2] > 1e-6
    denominator = torch.where(positive, homogeneous[..., 2], torch.ones_like(camera[..., 2]))
    uv = homogeneous[..., :2] / denominator[..., None]
    h, w = image_hw
    valid = positive & torch.isfinite(camera).all(-1) & torch.isfinite(uv).all(-1)
    valid &= (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    return torch.where(valid[..., None], uv, torch.zeros_like(uv)), valid


def cameras_to_first(camera_to_world: Tensor) -> Tensor:
    """[B,V,4,4] c2w -> [B,V,4,4] camera-to-camera0. 첫 카메라는 항등행렬."""
    if camera_to_world.ndim != 4 or camera_to_world.shape[-2:] != (4, 4):
        raise ValueError('camera_to_world는 [B,V,4,4]여야 합니다.')
    return torch.linalg.inv(camera_to_world[:, :1]) @ camera_to_world


def normalize_geometry(points: Tensor, depth: Tensor, cameras: Tensor,
                       valid: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """한 scene의 평균 점 거리로 정답만 정규화. points[B,V,H,W,3].

    먼저 첫 카메라 좌표로 표현한 뒤 호출한다. 점/깊이/translation을 같은 scale로
    나눠야 투영이 보존된다. 회전과 K는 바꾸지 않는다. 예측을 매번 다시 정규화하지 않는다.
    """
    if points.shape[:-1] != depth.shape or valid.shape != depth.shape:
        raise ValueError('points/depth/valid의 B,V,H,W가 일치해야 합니다.')
    good = valid & torch.isfinite(points).all(-1) & torch.isfinite(depth)
    if not good.flatten(1).any(1).all():
        raise ValueError('각 scene에 유효한 기하 정답이 필요합니다.')
    clean = torch.where(good[..., None], points, torch.zeros_like(points))
    distance = torch.linalg.vector_norm(clean, dim=-1)
    scale = (distance.flatten(1).sum(1) / good.flatten(1).sum(1)).clamp_min(1e-6)
    p = clean / scale[:, None, None, None, None]
    d = torch.where(good, depth, torch.zeros_like(depth)) / scale[:, None, None, None]
    c = cameras.clone()
    c[..., :3, 3] = c[..., :3, 3] / scale[:, None, None]
    return p, d, c, scale


def rotation_6d_to_matrix(values: Tensor, eps: float = 1e-6) -> Tensor:
    """두 3D 벡터를 Gram-Schmidt로 SO(3)에 매핑. 퇴화 벡터에도 유한한 fallback.

    원 VGGT의 quaternion head와 다른 교육용 선택이다. 행렬의 열이 세 축이며
    b3=cross(b1,b2)로 오른손 좌표계(det=+1)를 만든다.
    """
    if values.shape[-1] != 6:
        raise ValueError('회전 표현 마지막 축은 6이어야 합니다.')
    a, b = values[..., :3], values[..., 3:]
    norm = a.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(a); fallback[..., 0] = 1
    first = torch.where(norm > eps, a / norm.clamp_min(eps), fallback)
    orthogonal = b - (b * first).sum(-1, keepdim=True) * first
    # 첫 축과 가장 덜 평행한 좌표축을 선택하면 fallback도 안정적으로 직교화된다.
    basis = F.one_hot(first.abs().argmin(-1), 3).to(first.dtype)
    fallback2 = basis - (basis * first).sum(-1, keepdim=True) * first
    fallback2 = F.normalize(fallback2, dim=-1, eps=eps)
    norm2 = orthogonal.norm(dim=-1, keepdim=True)
    second = torch.where(norm2 > eps, orthogonal / norm2.clamp_min(eps), fallback2)
    third = torch.linalg.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def confidence_regression(prediction: Tensor, target: Tensor, raw_confidence: Tensor,
                          valid: Tensor, alpha: float = .05) -> Tensor:
    """점당 L1 오차 * confidence - alpha*log(confidence).

    confidence를 곱하기만 하면 0으로 낮춰 loss를 회피할 수 있다. 로그 항으로 막고,
    0.1~10 범위로 제한해 완벽한 예측에서 무한대로 커지는 것도 막는다.
    invalid NaN은 빼기 전에 제거한다. prediction 마지막 좌표축은 1 또는 3 등.
    """
    if prediction.shape != target.shape or prediction.shape[:-1] != valid.shape:
        raise ValueError('prediction/target [...,D], valid [...]가 필요합니다.')
    if raw_confidence.shape != valid.shape:
        raise ValueError('confidence는 점/픽셀마다 하나여야 합니다.')
    good = valid & torch.isfinite(target).all(-1)
    safe_target = torch.where(good[..., None], target, torch.zeros_like(target))
    safe_pred = torch.where(good[..., None], prediction, torch.zeros_like(prediction))
    error = (safe_pred - safe_target).abs().mean(-1)
    safe_raw = torch.where(good, raw_confidence, torch.zeros_like(raw_confidence))
    confidence = .1 + 9.9 * safe_raw.sigmoid()
    term = confidence * error - alpha * confidence.log()
    return torch.where(good, term, torch.zeros_like(term)).sum() / good.sum().clamp_min(1)


def masked_l1(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """좌표 마지막 축에 대해 평균하는 단순 masked L1. 패딩 NaN에 안전."""
    good = valid & torch.isfinite(target).all(-1)
    p = torch.where(good[..., None], prediction, torch.zeros_like(prediction))
    t = torch.where(good[..., None], target, torch.zeros_like(target))
    error = (p - t).abs().mean(-1)
    return error.sum() / good.sum().clamp_min(1)


def reprojection_loss(points: Tensor, cameras: Tensor, intrinsics: Tensor,
                      target_uv: Tensor, valid: Tensor, image_hw: tuple[int, int]) -> Tensor:
    """첫 카메라 좌표 pointmap을 각 카메라로 재투영한 픽셀 L1.

    프로젝트에서 추가 정합성 loss로 선택할 수 있는 부품이다. 예측이 화면 밖으로
    도망가면 valid도 없어질 수 있으므로 단독 목표로 쓰지 않고 기하 supervision과 병행한다.
    """
    uv, projected_valid = project_points(points, torch.linalg.inv(cameras), intrinsics, image_hw)
    return masked_l1(uv, target_uv, valid & projected_valid)


class AttentionBlock(nn.Module):
    """Pre-LN self-attention. valid=True는 사용할 토큰, all-padding 행도 안전하게 0."""
    def __init__(self, dim=32, heads=4):
        super().__init__()
        if dim % heads:
            raise ValueError('dim은 heads의 배수여야 합니다.')
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3*dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(), nn.Linear(2*dim, dim))

    def forward(self, x, valid):
        b, t, d = x.shape
        x = torch.where(valid[..., None], x, torch.zeros_like(x))
        qkv = self.qkv(self.norm1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        q, k, v = qkv.unbind(0)
        logits = q @ k.transpose(-1,-2) / (d//self.heads)**.5
        allowed = valid[:,None,:,None] & valid[:,None,None,:]
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
        weights = logits.softmax(-1).masked_fill(~allowed, 0)
        weights = weights / weights.sum(-1,keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        out = (weights @ v).transpose(1,2).reshape(b,t,d)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return torch.where(valid[..., None], x, torch.zeros_like(x))


class AlternatingAttention(nn.Module):
    """[B,V,T,D] -> frame별 [B*V,T,D] -> global [B,V*T,D].

    frame attention은 같은 이미지 안에서만, global attention은 같은 scene의
    모든 이미지 토큰 사이에서 작동한다. B를 token 축에 합치면 scene 누수다.
    """
    def __init__(self, dim=32, heads=4):
        super().__init__()
        self.frame, self.global_block = AttentionBlock(dim,heads), AttentionBlock(dim,heads)

    def frame_step(self, x, valid):
        b,v,t,d=x.shape
        return self.frame(x.reshape(b*v,t,d),valid.reshape(b*v,t)).reshape(b,v,t,d)

    def global_step(self, x, valid):
        b,v,t,d=x.shape
        return self.global_block(x.reshape(b,v*t,d),valid.reshape(b,v*t)).reshape(b,v,t,d)

    def forward(self, x, valid):
        return self.global_step(self.frame_step(x,valid),valid)


class TinyVGGT(nn.Module):
    """RGB[B,V,3,H,W]만 입력하여 깊이/카메라/점맵을 동시에 출력한다.

    H/W는 patch_size의 배수. 가변 view는 view_valid로 패딩하며 첫 view는 항상 유효.
    dense head는 Linear로 patch pixels를 출력한다(DPT 대신 사용하는 명시적 축소).
    """
    def __init__(self, dim=32, patch_size=4, layers=2, heads=4):
        super().__init__()
        self.config=dict(dim=dim,patch_size=patch_size,layers=layers,heads=heads)
        self.patch_size=patch_size
        self.patch=nn.Conv2d(3,dim,patch_size,patch_size)
        self.position=nn.Linear(2,dim)
        self.camera_tokens=nn.Parameter(torch.randn(2,dim)*.02) # first / other
        self.blocks=nn.ModuleList([AlternatingAttention(dim,heads) for _ in range(layers)])
        self.norm=nn.LayerNorm(dim)
        self.camera_head=nn.Linear(dim,11) # rot6 + translation3 + focal2
        nn.init.zeros_(self.camera_head.weight); nn.init.zeros_(self.camera_head.bias)
        with torch.no_grad(): self.camera_head.bias[:6].copy_(torch.tensor([1.,0.,0.,0.,1.,0.]))
        self.dense_head=nn.Linear(dim,patch_size*patch_size*6) # depth1, point3, conf2

    def forward(self, images, view_valid=None):
        if images.ndim!=5 or images.shape[2]!=3 or not images.is_floating_point():
            raise ValueError('이미지는 float[B,V,3,H,W]여야 합니다.')
        b,v,_,h,w=images.shape; p=self.patch_size
        if h%p or w%p: raise ValueError('H/W는 patch_size의 배수여야 합니다.')
        if view_valid is None: view_valid=torch.ones(b,v,dtype=torch.bool,device=images.device)
        if view_valid.shape!=(b,v) or view_valid.dtype!=torch.bool or not view_valid[:,0].all():
            raise ValueError('view_valid는 bool[B,V]이며 첫 view가 유효해야 합니다.')
        images=torch.where(view_valid[:,:,None,None,None],images,torch.zeros_like(images))
        feature=self.patch(images.reshape(b*v,3,h,w))
        gh,gw=feature.shape[-2:]
        patches=feature.flatten(2).transpose(1,2).reshape(b,v,gh*gw,-1)
        xy=pixel_grid(gh,gw,device=images.device,dtype=images.dtype)[...,:2]
        xy=xy/xy.new_tensor([max(gw-1,1),max(gh-1,1)])*2-1
        patches=patches+self.position(xy.reshape(-1,2))[None,None]
        camera=self.camera_tokens[1].expand(b,v,-1).clone()
        camera[:,0]=self.camera_tokens[0]
        tokens=torch.cat((camera[:,:,None],patches),dim=2) # [B,V,1+P,D]
        valid=view_valid[:,:,None].expand(-1,-1,tokens.shape[2])
        for block in self.blocks: tokens=block(tokens,valid)
        tokens=self.norm(tokens)
        camera_values=self.camera_head(tokens[:,:,0])
        rotation=rotation_6d_to_matrix(camera_values[...,:6])
        cameras=torch.eye(4,device=images.device,dtype=images.dtype).expand(b,v,4,4).clone()
        cameras[...,:3,:3]=rotation
        cameras[...,:3,3]=camera_values[...,6:9]
        # 기준 좌표계의 게이지를 고정. 첫 head의 회전/이동을 학습시키지 않는다.
        cameras[:,0]=torch.eye(4,device=images.device,dtype=images.dtype)
        focal=(F.softplus(camera_values[...,9:11])+.5)*images.new_tensor([w,h])
        intrinsics=torch.zeros(b,v,3,3,device=images.device,dtype=images.dtype)
        intrinsics[...,0,0]=focal[...,0]; intrinsics[...,1,1]=focal[...,1]
        intrinsics[...,0,2]=(w-1)/2; intrinsics[...,1,2]=(h-1)/2; intrinsics[...,2,2]=1
        raw=self.dense_head(tokens[:,:,1:]).reshape(b,v,gh,gw,p,p,6)
        raw=raw.permute(0,1,2,4,3,5,6).reshape(b,v,h,w,6)
        depth=F.softplus(raw[...,0])+.001
        points=raw[...,1:4]
        return {'depth':depth,'points':points,'cameras':cameras,'K':intrinsics,
                'depth_conf':raw[...,4],'point_conf':raw[...,5],
                'features':tokens[:,:,1:].reshape(b,v,gh,gw,-1),'view_valid':view_valid}


def geometry_loss(output, target):
    """카메라/깊이/점맵을 각각 감독. 수식·가중치는 시험용 축소 설정이다."""
    valid=target['valid'] & target['view_valid'][:,:,None,None]
    depth=confidence_regression(output['depth'][...,None],target['depth'][...,None],output['depth_conf'],valid)
    points=confidence_regression(output['points'],target['points'],output['point_conf'],valid)
    camera_valid=target['view_valid']
    # 회전행렬의 원소 차이는 단순 surrogate이며 엄밀한 SO(3) geodesic loss는 아니다.
    rotation=masked_l1(output['cameras'][...,:3,:3].flatten(-2),target['cameras'][...,:3,:3].flatten(-2),camera_valid)
    translation=masked_l1(output['cameras'][...,:3,3],target['cameras'][...,:3,3],camera_valid)
    h,w=target['depth'].shape[-2:]
    focal_scale=output['K'].new_tensor([w,h])
    pred_f=torch.stack((output['K'][...,0,0],output['K'][...,1,1]),-1)/focal_scale
    true_f=torch.stack((target['K'][...,0,0],target['K'][...,1,1]),-1)/focal_scale
    focal=masked_l1(pred_f,true_f,camera_valid)
    total=depth+points+rotation+translation+focal
    return total,dict(depth=depth,points=points,rotation=rotation,translation=translation,focal=focal)


def match_query_points(reference_features: Tensor, target_features: Tensor, query_uv: Tensor,
                       target_valid: Tensor | None=None, temperature: float=.05):
    """정규화 특징 상관으로 2D 대응을 구하는 부품. CoTracker2 구현은 아니다.

    features[B,D,H,W], query_uv[B,Q,2] (이 특징 격자의 픽셀 단위).
    grid_sample로 query 특징을 추출하고 soft-argmax로 target (u,v)를 계산한다.
    반환 좌표[B,Q,2], match_valid[B,Q]. 반복 무늬/가림은 이 단순 부품이 해결하지 못한다.
    """
    b,d,h,w=reference_features.shape
    if target_features.shape!=reference_features.shape or query_uv.shape[0]!=b or query_uv.shape[-1]!=2:
        raise ValueError('동일 features[B,D,H,W], query[B,Q,2]가 필요합니다.')
    if temperature<=0: raise ValueError('temperature는 양수여야 합니다.')
    if target_valid is None: target_valid=torch.ones(b,h,w,dtype=torch.bool,device=reference_features.device)
    qvalid=torch.isfinite(query_uv).all(-1)&(query_uv[...,0]>=0)&(query_uv[...,0]<w)&(query_uv[...,1]>=0)&(query_uv[...,1]<h)
    safe_query=torch.where(qvalid[...,None],query_uv,torch.zeros_like(query_uv))
    grid=2*(safe_query+.5)/query_uv.new_tensor([w,h])-1
    query=F.grid_sample(reference_features,grid[:,:,None],align_corners=False).squeeze(-1).transpose(1,2)
    query=F.normalize(query,dim=-1)
    safe_target=torch.where(target_valid[:,None],target_features,torch.zeros_like(target_features))
    target=F.normalize(safe_target.flatten(2),dim=1)
    logits=query@target/temperature
    allowed=target_valid.flatten(1)[:,None,:]&qvalid[...,None]
    weights=logits.masked_fill(~allowed,torch.finfo(logits.dtype).min).softmax(-1).masked_fill(~allowed,0)
    weights=weights/weights.sum(-1,keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
    xy=pixel_grid(h,w,device=query.device,dtype=query.dtype)[...,:2].reshape(-1,2)
    return weights@xy,allowed.any(-1)


class PlaneScenes(Dataset):
    """동일한 3D 텍스처 평면을 여러 카메라에서 ray-plane intersection으로 렌더링.

    모델 입력은 RGB뿐이다. 카메라·깊이 정답을 입력 채널로 넣지 않는다. 단순한
    평면/고정된 화각/작은 이동만 사용하므로 일반 3D 복원 능력을 평가하는 데이터는 아니다.
    """
    def __init__(self,count=48,size=16,views=3,seed=100):
        self.count,self.size,self.views,self.seed=count,size,views,seed
        if size<4 or views<1: raise ValueError('size>=4, views>=1이 필요합니다.')
    def __len__(self): return self.count
    def __getitem__(self,index):
        g=torch.Generator().manual_seed(self.seed+index)
        h=w=self.size; v=self.views
        z0=2+torch.rand((),generator=g); slope=(torch.rand(2,generator=g)-.5)*.35
        phase=torch.rand(3,generator=g)*6.28
        K=torch.tensor([[float(w),0,(w-1)/2],[0,float(h),(h-1)/2],[0,0,1.]]).expand(v,3,3).clone()
        cameras=torch.eye(4).expand(v,4,4).clone()
        for j in range(1,v):
            cameras[j,0,3]=.12*j
            cameras[j,1,3]=(.04 if j%2 else -.04)
        ray=torch.einsum('vij,hwj->vhwi',torch.linalg.inv(K),pixel_grid(h,w))
        origin=cameras[:,:3,3,None,None].permute(0,2,3,1)
        t=(z0+slope[0]*origin[...,0]+slope[1]*origin[...,1]-origin[...,2])/(ray[...,2]-slope[0]*ray[...,0]-slope[1]*ray[...,1])
        points=origin+t[...,None]*ray
        # 절차적 표면 텍스처를 시점별로 샘플. depth를 RGB에 직접 복사하는 방식이 아니다.
        rgb=torch.stack((torch.sin(points[...,0]*4+phase[0]),
                         torch.cos(points[...,1]*5+phase[1]),
                         torch.sin((points[...,0]+points[...,1])*3+phase[2])),-1)*.4+.5
        images=rgb.permute(0,3,1,2).contiguous()
        valid=torch.ones(v,h,w,dtype=torch.bool)
        view_valid=torch.ones(v,dtype=torch.bool)
        # 가변 view 수를 연습하기 위해 일부 샘플의 마지막 view를 패딩 처리.
        if v>2 and index%3==0: view_valid[-1]=False; valid[-1]=False; images[-1]=0
        points,depth,cameras,_=normalize_geometry(points[None],t[None],cameras[None],valid[None])
        return dict(images=images,depth=depth[0],points=points[0],cameras=cameras[0],K=K,
                    valid=valid,view_valid=view_valid)


class GeometryNPZDataset(Dataset):
    """파일 하나가 scene 하나: images[V,3,H,W], depth[V,H,W], K[V,3,3], c2w[V,4,4].

    images=float [0,1], depth=camera Z, 원 카메라는 공통 world 기준 c2w.
    valid[V,H,W]는 선택. 첫 카메라 좌표 변환 및 scene별 scale 정규화는 여기서 수행.
    기본 DataLoader는 동일 V/H/W를 요구한다. V만 다르면 geometry_collate 사용.
    """
    def __init__(self,directory):
        self.files=sorted(Path(directory).glob('*.npz'))
        if not self.files: raise ValueError('NPZ 파일이 없습니다.')
    def __len__(self): return len(self.files)
    def __getitem__(self,index):
        with np.load(self.files[index],allow_pickle=False) as data:
            x=torch.as_tensor(data['images'].copy(),dtype=torch.float32)
            depth=torch.as_tensor(data['depth'].copy(),dtype=torch.float32)
            K=torch.as_tensor(data['K'].copy(),dtype=torch.float32)
            c2w=torch.as_tensor(data['c2w'].copy(),dtype=torch.float32)
            valid=torch.as_tensor(data['valid'].copy(),dtype=torch.bool) if 'valid' in data else torch.isfinite(depth)&(depth>0)
        if x.ndim!=4 or x.shape[1]!=3 or depth.shape!=(x.shape[0],*x.shape[-2:]):
            raise ValueError('NPZ images/depth 축을 확인하세요.')
        if not torch.isfinite(x).all() or x.min()<0 or x.max()>1: raise ValueError('RGB는 유한한 [0,1] float입니다.')
        valid=valid&torch.isfinite(depth)&(depth>0)
        camera=cameras_to_first(c2w[None])[0]
        points=transform_points(backproject_depth(torch.where(valid,depth,torch.zeros_like(depth)),K),camera)
        points,depth,camera,_=normalize_geometry(points[None],depth[None],camera[None],valid[None])
        return dict(images=x,depth=depth[0],points=points[0],cameras=camera[0],K=K,valid=valid,
                    view_valid=torch.ones(len(x),dtype=torch.bool))


def geometry_collate(samples):
    """V만 다른 scene을 오른쪽에 패딩. H/W는 batch에서 같아야 한다."""
    max_v=max(len(s['images']) for s in samples); out={}
    for key in samples[0]:
        rows=[]
        for sample in samples:
            value=sample[key]
            padding=value.new_zeros((max_v-len(value),*value.shape[1:]))
            if key in ('K','cameras') and len(padding):
                padding[:]=torch.eye(value.shape[-1],dtype=value.dtype,device=value.device)
            rows.append(torch.cat((value,padding),0))
        out[key]=torch.stack(rows)
    return out


def run_epoch(model,loader,optimizer=None,device='cpu'):
    model.train(optimizer is not None); total=0.; count=0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            if optimizer is not None: optimizer.zero_grad(set_to_none=True)
            loss,_=geometry_loss(model(batch['images'],batch['view_valid']),batch)
            if not torch.isfinite(loss): raise RuntimeError('loss가 NaN/Inf입니다.')
            if optimizer is not None:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            total+=float(loss.detach())*len(batch['images']); count+=len(batch['images'])
    if not count: raise ValueError('빈 데이터셋입니다.')
    return total/count


def train_model(train_dataset,val_dataset,epochs=8,checkpoint='artifacts/vggt.pt',device='cpu',config=None):
    if epochs<1: raise ValueError('epochs는 양수여야 합니다.')
    model=TinyVGGT(**(config or {})).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    train_loader=DataLoader(train_dataset,batch_size=8,shuffle=True,collate_fn=geometry_collate)
    val_loader=DataLoader(val_dataset,batch_size=8,collate_fn=geometry_collate)
    path=Path(checkpoint); path.parent.mkdir(parents=True,exist_ok=True)
    best=float('inf'); history=[]
    for epoch in range(1,epochs+1):
        train_loss=run_epoch(model,train_loader,optimizer,device); val_loss=run_epoch(model,val_loader,device=device)
        history.append(dict(epoch=epoch,train_loss=train_loss,val_loss=val_loss))
        print(f'epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f}')
        if val_loss<best:
            best=val_loss
            torch.save(dict(model=model.state_dict(),config=model.config,epoch=epoch,val_loss=val_loss,
                            coordinate='camera-to-first; normalized scene; depth=camera Z'),path)
    return load_model(path,device),history


def load_model(checkpoint,device='cpu'):
    state=torch.load(checkpoint,map_location=device,weights_only=True)
    model=TinyVGGT(**state['config']).to(device); model.load_state_dict(state['model'])
    return model.eval()


@torch.no_grad()
def predict(model,images,view_valid=None):
    """출력 점맵 두 종류를 구별: 직접 head 출력 vs depth+camera 역투영."""
    model.eval(); output=model(images,view_valid)
    output['points_from_depth']=transform_points(backproject_depth(output['depth'],output['K']),output['cameras'])
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=8); p.add_argument('--views',type=int,default=3)
    p.add_argument('--size',type=int,default=16); p.add_argument('--checkpoint',default='artifacts/vggt.pt')
    p.add_argument('--data-root',type=Path,help='train/*.npz, val/*.npz 디렉터리')
    p.add_argument('--device',default='cpu'); args=p.parse_args()
    torch.manual_seed(7); torch.set_num_threads(1)
    train=GeometryNPZDataset(args.data_root/'train') if args.data_root else PlaneScenes(48,args.size,args.views,100)
    val=GeometryNPZDataset(args.data_root/'val') if args.data_root else PlaneScenes(16,args.size,args.views,900)
    model,history=train_model(train,val,args.epochs,args.checkpoint,args.device)
    sample=geometry_collate([val[0]]); images=sample['images'].to(args.device); vm=sample['view_valid'].to(args.device)
    output=predict(model,images,vm); reloaded=load_model(args.checkpoint,args.device)
    print('output:',{k:tuple(v.shape) for k,v in output.items()})
    print('reload depth equal:',torch.allclose(output['depth'],predict(reloaded,images,vm)['depth']))
    print('주의: 평면 toy의 학습 경로 검증이며 원 VGGT 성능 재현이 아닙니다.')


if __name__=='__main__': main()
