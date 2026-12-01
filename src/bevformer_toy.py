"""BEVFormer의 투영·공간 집계·시간 정렬을 끝까지 잇는 작은 점유 분할 프로젝트.

실행: python -m src.bevformer_toy --epochs 8
원 논문의 multi-scale/multi-head deformable attention 및 검출 head 재현은 아니다.
그 대신 카메라 기하, 유효 mask, 학습 offset, 시간 warp를 실제로 계산한다.
의존성: torch, numpy. 외부 모델·데이터 다운로드 없음.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import math

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class BEVConfig:
    height: int = 12
    width: int = 12
    x_min: float = -2.0
    x_max: float = 2.0
    y_min: float = -2.0
    y_max: float = 2.0
    heights: tuple[float, ...] = (0.0, 0.5)
    dim: int = 16
    samples: int = 3
    max_offset_pixels: float = 1.5
    temporal_fusion: str = "gate"

    def __post_init__(self):
        if min(self.height, self.width, self.dim, self.samples) < 1:
            raise ValueError("BEV 크기·특징 차원·sample 수는 양수여야 합니다.")
        if self.x_max <= self.x_min or self.y_max <= self.y_min or not self.heights:
            raise ValueError("올바른 BEV 범위와 하나 이상의 높이가 필요합니다.")
        if self.max_offset_pixels < 0:
            raise ValueError("offset 범위는 0 이상이어야 합니다.")
        if self.temporal_fusion not in {"gate", "attention"}:
            raise ValueError("temporal_fusion은 gate 또는 attention입니다.")


def bev_reference_points(config: BEVConfig, device=None, dtype=torch.float32) -> Tensor:
    """[Q,Z,3] ego 좌표. Q=Hbev*Wbev, Z=높이 수. 모든 좌표의 단위는 m.

    열은 x가 증가하고 행은 y가 증가한다. 첫 점은 격자 '중심'이다.
    z는 위쪽. 차량 관습 x-forward/y-left와 다르므로 혼용하지 않는다.
    """
    c = config
    xs = c.x_min + (torch.arange(c.width, device=device, dtype=dtype)+.5)*(c.x_max-c.x_min)/c.width
    ys = c.y_min + (torch.arange(c.height, device=device, dtype=dtype)+.5)*(c.y_max-c.y_min)/c.height
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xy = torch.stack((xx, yy), -1).reshape(-1, 1, 2)
    z = torch.tensor(c.heights, device=device, dtype=dtype)
    return torch.cat((xy.expand(-1, len(z), -1), z[None, :, None].expand(len(xy), -1, -1)), -1)


def project_reference_points(points: Tensor, ego_to_camera: Tensor, intrinsics: Tensor,
                             image_hw: tuple[int, int], eps=1e-6):
    """ego [B,Q,Z,3] -> uv [B,Ncam,Q,Z,2], depth/valid [B,Ncam,Q,Z].

    T는 반드시 ego→camera. camera x-right,y-down,z-forward이며 K는 픽셀 단위.
    world→camera 행렬을 받았다면 현재 ego pose를 곱해 ego→camera로 바꾼다.
    앞쪽/영상 안 여부만 확인하며 다른 물체에 의한 가림 판정은 하지 않는다.
    """
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("points는 [B,Q,Z,3]이어야 합니다.")
    b = len(points)
    if ego_to_camera.ndim != 4 or ego_to_camera.shape[0] != b or ego_to_camera.shape[-2:] != (4,4):
        raise ValueError("ego_to_camera는 [B,Ncam,4,4]이어야 합니다.")
    if intrinsics.shape != ego_to_camera.shape[:2] + (3,3):
        raise ValueError("intrinsics는 [B,Ncam,3,3]이어야 합니다.")
    height, width = image_hw
    if min(height, width) < 1:
        raise ValueError("이미지 크기는 양수여야 합니다.")
    if not torch.isfinite(points).all() or not torch.isfinite(ego_to_camera).all() or not torch.isfinite(intrinsics).all():
        raise ValueError("기하 입력에 NaN/Inf를 허용하지 않습니다.")
    r, t = ego_to_camera[..., :3, :3], ego_to_camera[..., :3, 3]
    camera = torch.einsum("bnij,bqzj->bnqzi", r, points) + t[:, :, None, None]
    depth = camera[..., 2]
    homogeneous = torch.einsum("bnij,bnqzj->bnqzi", intrinsics, camera)
    # 뒤쪽 점을 작은 양수로 바꿔 valid로 오인하지 않도록 원 depth를 따로 보존.
    denominator = homogeneous[..., 2]
    safe = torch.where(denominator.abs() > eps, denominator, torch.ones_like(denominator))
    uv = homogeneous[..., :2] / safe[..., None]
    valid = ((depth > eps) & (denominator.abs() > eps) & torch.isfinite(uv).all(-1)
             & (uv[..., 0] >= 0) & (uv[..., 0] <= width-1)
             & (uv[..., 1] >= 0) & (uv[..., 1] <= height-1))
    uv = torch.where(valid[..., None], uv, torch.zeros_like(uv))
    return uv, depth, valid


def sample_camera_features(features: Tensor, uv: Tensor, valid: Tensor,
                           image_hw: tuple[int, int]) -> Tensor:
    """BNCameraCHW 특징에서 uv[B,N,Q,Z,K,2]를 샘플 -> [B,N,Q,Z,K,C].

    uv는 '원본 모델 입력 이미지'의 픽셀 중심 좌표다. 특징 맵은 그 이미지와 같은
    범위를 덮는다고 가정한다. crop/letterbox/특징 offset이 있으면 별도 보정이 필요하다.
    align_corners=False이므로 grid_x=2*(u+.5)/W-1. 좌표 순서는 (x,y)이다.
    """
    if features.ndim != 5 or uv.ndim != 6 or uv.shape[-1] != 2 or valid.shape != uv.shape[:-1]:
        raise ValueError("features[B,N,C,Hf,Wf], uv[B,N,Q,Z,K,2], valid[B,N,Q,Z,K]가 필요합니다.")
    if valid.dtype != torch.bool or features.shape[:2] != uv.shape[:2]:
        raise ValueError("valid는 bool이며 batch/camera 수가 일치해야 합니다.")
    b, n, c, hf, wf = features.shape
    q, z, k = uv.shape[2:5]
    height, width = image_hw
    clean_uv = torch.where(valid[..., None], uv, torch.zeros_like(uv))
    size = clean_uv.new_tensor((width, height))
    grid = 2*(clean_uv+.5)/size-1
    sampled = F.grid_sample(features.reshape(b*n,c,hf,wf), grid.reshape(b*n,q,z*k,2),
                            mode="bilinear", padding_mode="border", align_corners=False)
    sampled = sampled.reshape(b,n,c,q,z,k).permute(0,1,3,4,5,2)
    return torch.where(valid[..., None], sampled, torch.zeros_like(sampled))


def masked_softmax(logits: Tensor, valid: Tensor, dim=-1) -> Tensor:
    """True=유효. 전부 무효인 행은 NaN 대신 합계 0의 가중치를 반환한다."""
    scores = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
    weights = scores.softmax(dim).masked_fill(~valid, 0)
    return weights / weights.sum(dim, keepdim=True).clamp_min(torch.finfo(logits.dtype).tiny)


class SpatialCrossAttention(nn.Module):
    """BEV query마다 여러 카메라·높이·지역 sample을 한 번에 모아 attention.

    원본의 multi-head/multi-scale deformable attention을 단일 scale/head로 축소했다.
    query로 offset을 예측하되 weight는 query와 sampled key의 내적으로 계산한다.
    따라서 원본의 attention weight 생성식과도 동일하지 않은 교육용 변형이다.
    """
    def __init__(self, config: BEVConfig):
        super().__init__()
        self.config = config
        z, k, d = len(config.heights), config.samples, config.dim
        self.query = nn.Parameter(torch.randn(config.height*config.width, d)*.02)
        self.offset = nn.Linear(d, z*k*2)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        # 처음부터 모두 같은 점만 읽는 대칭을 피하도록 작은 고정 지역 간격을 둔다.
        base = torch.stack((torch.linspace(-.5,.5,k), torch.zeros(k)), -1)
        self.register_buffer("base_offsets", base)
        self.key, self.value, self.output = nn.Linear(d,d), nn.Linear(d,d), nn.Linear(d,d)
        self.norm = nn.LayerNorm(d)

    def forward(self, features, intrinsics, ego_to_camera, image_hw, camera_valid=None):
        b, n, d, _, _ = features.shape
        c = self.config
        ref = bev_reference_points(c, features.device, features.dtype).expand(b,-1,-1,-1)
        uv, _, valid = project_reference_points(ref, ego_to_camera, intrinsics, image_hw)
        if camera_valid is not None:
            if camera_valid.shape != (b,n) or camera_valid.dtype != torch.bool:
                raise ValueError("camera_valid는 bool[B,Ncam]이어야 합니다.")
            valid = valid & camera_valid[:,:,None,None]
        # [Q,Z,K,2], offset 단위는 이미지 픽셀. 해상도 변경 시 이 단위를 함께 고려한다.
        offsets = self.offset(self.query).reshape(-1,len(c.heights),c.samples,2).tanh()
        offsets = (offsets + self.base_offsets[None,None])*c.max_offset_pixels
        sampled_uv = uv[..., None, :] + offsets[None,None]
        h,w = image_hw
        sample_valid = (valid[...,None] & (sampled_uv[...,0]>=0) & (sampled_uv[...,0]<=w-1)
                        & (sampled_uv[...,1]>=0) & (sampled_uv[...,1]<=h-1))
        values = sample_camera_features(features,sampled_uv,sample_valid,image_hw)
        # camera/Z/K를 후보 축으로 합치고 Q는 유지한다.
        values = values.permute(0,2,1,3,4,5).reshape(b,-1,n*len(c.heights)*c.samples,d)
        mask = sample_valid.permute(0,2,1,3,4).reshape(b,-1,n*len(c.heights)*c.samples)
        logits = (self.key(values)*self.query[None,:,None]).sum(-1)/math.sqrt(d)
        weight = masked_softmax(logits, mask)
        aggregate = (weight[...,None]*self.value(values)).sum(-2)
        seen = mask.any(-1)
        aggregate = self.output(aggregate)*seen[...,None]  # Linear bias도 무효 행에서 제거
        tokens = self.norm(self.query[None] + aggregate)
        return tokens.transpose(1,2).reshape(b,d,c.height,c.width), seen.reshape(b,1,c.height,c.width)


def warp_previous_bev(previous: Tensor, current_to_previous: Tensor, config: BEVConfig,
                      previous_valid: Tensor | None = None):
    """현재 각 셀 중심을 이전 좌표로 옮겨 '이전 맵에서 읽는' backward warp.

    T_prev_from_cur = inverse(T_world_from_prev) @ T_world_from_cur.
    전방 변환으로 previous pixel을 흩뿌리는 방식이 아니다. SE(2) 평면 ego motion만
    지원한다. current/previous의 BEV 범위와 격자 설정은 같아야 한다.
    """
    b, channels, height, width = previous.shape
    c = config
    if (height,width) != (c.height,c.width) or current_to_previous.shape != (b,4,4):
        raise ValueError("이전 BEV 격자와 [B,4,4] 변환을 확인하세요.")
    if not torch.isfinite(current_to_previous).all():
        raise ValueError("pose에 NaN/Inf가 있습니다.")
    # roll/pitch 또는 z translation은 평면 occupancy의 재투영으로 충분하지 않다.
    bottom = current_to_previous.new_tensor([0,0,1,0])
    if not torch.allclose(current_to_previous[:,2], bottom.expand(b,-1), atol=1e-5):
        raise ValueError("이 toy warp는 z 변화 없는 평면 SE(2) pose만 지원합니다.")
    ground = bev_reference_points(c, previous.device, previous.dtype)[:,0].clone()
    ground[:,2] = 0
    transformed = torch.einsum("bij,qj->bqi", current_to_previous[:,:3,:3],ground)+current_to_previous[:,:3,3,None].transpose(1,2)
    x,y = transformed[...,0], transformed[...,1]
    # metric 셀 경계를 [-1,1]에 매핑하면 align_corners=False의 셀 중심 규약과 일치.
    gx = 2*(x-c.x_min)/(c.x_max-c.x_min)-1
    gy = 2*(y-c.y_min)/(c.y_max-c.y_min)-1
    grid = torch.stack((gx,gy),-1).reshape(b,height,width,2)
    in_bounds = ((gx>=-1)&(gx<=1)&(gy>=-1)&(gy<=1)).reshape(b,1,height,width)
    if previous_valid is None:
        previous_valid = torch.ones(b,1,height,width,dtype=torch.bool,device=previous.device)
    if previous_valid.shape != (b,1,height,width) or previous_valid.dtype != torch.bool:
        raise ValueError("previous_valid는 bool[B,1,Hbev,Wbev]여야 합니다.")
    clean = torch.where(previous_valid,previous,torch.zeros_like(previous))
    # 마스크도 bilinear로 읽어 유효 기여의 비율을 계산한다. 경계의 0 padding에 의한
    # 진폭 감소를 막기 위해 유효한 기여만 가중 평균한다.
    weights = F.grid_sample(previous_valid.float(),grid,align_corners=False,padding_mode="zeros")
    warped = F.grid_sample(clean,grid,align_corners=False,padding_mode="zeros")
    valid = in_bounds & (weights>1e-6)
    warped = torch.where(valid,warped/weights.clamp_min(1e-6),torch.zeros_like(warped))
    return warped,valid


class TemporalTwoFrameAttention(nn.Module):
    """현재와 정렬된 과거의 같은 셀 두 개를 읽는 작은 시간 attention.

    전체 격자 간 self-attention 또는 원 BEVFormer의 deformable temporal attention은
    아니다. 시간 후보 축(2)에 softmax하며, 과거가 없는 셀은 현재 특징을 그대로 쓴다.
    """
    def __init__(self, dim):
        super().__init__()
        self.query, self.key, self.value = [nn.Conv2d(dim,dim,1) for _ in range(3)]
        self.output = nn.Conv2d(dim,dim,1)

    def forward(self,current,previous,previous_valid):
        if previous.shape != current.shape or previous_valid.shape != current.shape[:1]+(1,)+current.shape[-2:]:
            raise ValueError("시간 특징 및 mask shape 불일치")
        clean=torch.where(previous_valid,previous,torch.zeros_like(previous))
        q=self.query(current)
        keys=torch.stack((self.key(current),self.key(clean)),dim=1)
        values=torch.stack((self.value(current),self.value(clean)),dim=1)
        logits=(q[:,None]*keys).sum(2)/math.sqrt(current.shape[1])  # [B,2,H,W]
        allowed=torch.cat((torch.ones_like(previous_valid),previous_valid),dim=1)
        weights=masked_softmax(logits,allowed,dim=1)
        update=self.output((weights[:,:,None]*values).sum(1))
        return current+update*previous_valid


class TinyBEVFormer(nn.Module):
    def __init__(self, config: BEVConfig = BEVConfig()):
        super().__init__()
        self.config = config
        d = config.dim
        self.backbone = nn.Sequential(nn.Conv2d(3,d,3,padding=1),nn.ReLU(),
                                      nn.Conv2d(d,d,3,padding=1),nn.ReLU())
        self.spatial = SpatialCrossAttention(config)
        # 시간 self-attention 대신 현재/정렬된 과거를 섞는 gate로 축소.
        self.temporal_gate = nn.Conv2d(2*d,d,1)
        self.temporal_attention = (TemporalTwoFrameAttention(d)
                                   if config.temporal_fusion == "attention" else None)
        self.head = nn.Sequential(nn.Conv2d(d,d,3,padding=1),nn.ReLU(),nn.Conv2d(d,1,1))

    def forward(self, images, intrinsics, ego_to_camera, previous_bev=None,
                current_to_previous=None, previous_valid=None, camera_valid=None):
        if images.ndim != 5 or images.shape[2] != 3 or not images.is_floating_point():
            raise ValueError("images는 float[B,Ncam,3,H,W]이어야 합니다.")
        b,n,_,h,w = images.shape
        if camera_valid is not None:
            if camera_valid.shape != (b,n) or camera_valid.dtype != torch.bool:
                raise ValueError("camera_valid는 bool[B,Ncam]이어야 합니다.")
            # 고장 카메라의 NaN을 CNN 전에 제거한다. attention mask만 나중에 곱하면
            # NaN * 0으로 남거나 이미 convolution에 전파된 뒤일 수 있다.
            images=torch.where(camera_valid[:,:,None,None,None],images,torch.zeros_like(images))
        if not torch.isfinite(images).all():
            raise ValueError("유효 카메라 images에 NaN/Inf가 있습니다.")
        feature = self.backbone(images.reshape(b*n,3,h,w))
        feature = feature.reshape(b,n,-1,h,w)
        bev, seen = self.spatial(feature,intrinsics,ego_to_camera,(h,w),camera_valid)
        if previous_bev is not None:
            if current_to_previous is None:
                raise ValueError("과거 BEV를 주면 current_to_previous pose도 필요합니다.")
            warped, valid = warp_previous_bev(previous_bev,current_to_previous,self.config,previous_valid)
            if self.temporal_attention is None:
                gate = self.temporal_gate(torch.cat((bev,warped),1)).sigmoid()*valid
                bev = bev + gate*(warped-bev)
            else:
                bev = self.temporal_attention(bev,warped,valid)
            # 관측의 출처는 현재뿐 아니라 정렬된 과거일 수도 있다. 과거로 복원한 셀을
            # 다음 시점에 곧바로 무효로 버리지 않도록 두 유효 영역의 합집합을 보존한다.
            seen = seen | valid
        return {"logits":self.head(bev),"bev":bev,"visible":seen}


def camera_rig(cameras=3, image_size=32):
    """z=4m 위에서 지면을 보는 원근 카메라. 차량 수평 카메라와 다른 쉬운 toy 배치."""
    if cameras < 1 or image_size < 8:
        raise ValueError("cameras>=1, image_size>=8이어야 합니다.")
    matrices=[]
    for i in range(cameras):
        angle = 2*math.pi*i/cameras
        center=torch.tensor([1.0*math.cos(angle),1.0*math.sin(angle),4.0])
        forward=F.normalize(-center,dim=0)
        right=F.normalize(torch.linalg.cross(forward,torch.tensor([0.,1.,0.])),dim=0)
        down=torch.linalg.cross(forward,right)
        rotation=torch.stack((right,down,forward))
        transform=torch.eye(4)
        transform[:3,:3]=rotation
        transform[:3,3]=-rotation@center
        matrices.append(transform)
    k=torch.tensor([[image_size*.68,0.,(image_size-1)/2],
                    [0.,image_size*.68,(image_size-1)/2],[0.,0.,1.]])
    return k.expand(cameras,-1,-1).clone(),torch.stack(matrices)


def planar_pose(x=0.,y=0.,yaw=0.):
    pose=torch.eye(4)
    cosine,sine=math.cos(yaw),math.sin(yaw)
    pose[:2,:2]=torch.tensor([[cosine,-sine],[sine,cosine]])
    pose[0,3],pose[1,3]=x,y
    return pose


def ground_occupancy(xy, rectangles):
    """연속 세계 좌표에서 직사각형들의 합집합 판정. 입력/타깃 모두 같은 세계에서 생성."""
    delta=(xy[...,None,:]-rectangles[:,:2]).abs()
    return (delta<=rectangles[:,2:]/2).all(-1).any(-1)


def render_cameras(rectangles, intrinsics, ego_to_camera, world_from_ego, image_size, generator):
    """각 픽셀의 ray와 world z=0 평면의 교점으로 RGB를 렌더링한다.

    target BEV를 모델에 전달하거나 target을 단순 reshape하여 이미지를 만들지 않는다.
    같은 3D 장면을 다른 원근 카메라와 pose에서 관찰하는 과정을 독립 계산한다.
    """
    n=len(intrinsics)
    yy,xx=torch.meshgrid(torch.arange(image_size),torch.arange(image_size),indexing="ij")
    pixel=torch.stack((xx,yy,torch.ones_like(xx)),-1).float().reshape(-1,3)
    camera_rays=torch.einsum("nij,pj->npi",torch.linalg.inv(intrinsics),pixel)
    camera_to_world=world_from_ego[None]@torch.linalg.inv(ego_to_camera)
    origins=camera_to_world[:,:3,3]
    world_rays=torch.einsum("nij,npj->npi",camera_to_world[:,:3,:3],camera_rays)
    denom=world_rays[...,2]
    safe=torch.where(denom.abs()>1e-6,denom,torch.ones_like(denom))
    distance=-origins[:,None,2]/safe
    points=origins[:,None,:]+distance[...,None]*world_rays
    visible=(distance>0)&(denom.abs()>1e-6)
    occ=ground_occupancy(points[...,:2],rectangles)&visible
    color=torch.tensor([.9,.3,.12]) + torch.rand(3,generator=generator)*.08
    rgb=torch.where(occ[...,None],color,torch.tensor([.07,.10,.13]))
    rgb=(rgb+torch.randn(rgb.shape,generator=generator)*.015).clamp(0,1)
    return rgb.reshape(n,image_size,image_size,3).permute(0,3,1,2).contiguous()


class ToyGroundScenes(Dataset):
    """고정 세계 물체 + 작은 ego translation/yaw의 두 시점. split은 서로 다른 seed.

    현재 이미지는 20% 확률로 카메라 하나를 가려 과거 특징을 쓸 여지를 만든다.
    속도·동적 물체·실제 가림 기하는 검증하지 않는 단순 ground occupancy 과제다.
    """
    def __init__(self,count=64,config=BEVConfig(),image_size=32,cameras=3,seed=0):
        self.count,self.config,self.image_size,self.cameras,self.seed=count,config,image_size,cameras,seed
        self.intrinsics,self.extrinsics=camera_rig(cameras,image_size)
        self.cache=[self._make(i) for i in range(count)]

    def __len__(self):return self.count
    def __getitem__(self,index):return self.cache[index]

    def _make(self,index):
        g=torch.Generator().manual_seed(self.seed+index)
        centers=(torch.rand(3,2,generator=g)-.5)*2.5
        sizes=.7+torch.rand(3,2,generator=g)*.9
        rectangles=torch.cat((centers,sizes),-1)
        motion=(torch.rand(3,generator=g)-.5)*torch.tensor([.5,.5,.25])
        pose=planar_pose(*motion.tolist())
        previous=render_cameras(rectangles,self.intrinsics,self.extrinsics,torch.eye(4),self.image_size,g)
        current=render_cameras(rectangles,self.intrinsics,self.extrinsics,pose,self.image_size,g)
        camera_valid=torch.ones(self.cameras,dtype=torch.bool)
        if index%5==0:
            current[index%self.cameras]=0
            camera_valid[index%self.cameras]=False
        ref=bev_reference_points(self.config)[:,0].clone();ref[:,2]=0
        world=ref@pose[:3,:3].T+pose[:3,3]
        target=ground_occupancy(world[:,:2],rectangles).reshape(1,self.config.height,self.config.width).float()
        return {"images":current,"previous_images":previous,"intrinsics":self.intrinsics,
                "ego_to_camera":self.extrinsics,"current_to_previous":pose,"target":target,
                "camera_valid":camera_valid}


class NPZBEVDataset(Dataset):
    """root/*.npz의 명시적 계약을 DataLoader에 연결한다. allow_pickle=False.

    필수 keys: images[N,3,H,W], intrinsics[N,3,3], ego_to_camera[N,4,4],target[1,Hb,Wb].
    시간 경로를 쓰려면 previous_images와 current_to_previous[4,4] 모두 필요하다.
    정규화·좌표계는 자동 추측하지 않는다. 이미지 float[0,1] 또는 uint8만 허용한다.
    카메라 수와 이미지/BEV 크기는 동일 batch 안에서 같아야 한다.
    """
    def __init__(self,root):
        self.paths=sorted(Path(root).glob("*.npz"))
        if not self.paths:raise ValueError("npz 파일이 없습니다.")

    def __len__(self):return len(self.paths)
    def __getitem__(self,index):
        with np.load(self.paths[index],allow_pickle=False) as data:
            required={"images","intrinsics","ego_to_camera","target"}
            if not required.issubset(data.files):raise ValueError(f"필수 key: {required}")
            row={key:torch.from_numpy(np.array(data[key],copy=True)) for key in data.files}
        for key in ("images","previous_images"):
            if key in row:
                image=row[key]
                if image.ndim!=4 or image.shape[1]!=3:raise ValueError("이미지는 [Ncam,3,H,W]여야 합니다.")
                mask_key="camera_valid" if key=="images" else "previous_camera_valid"
                if mask_key in row:
                    mask=row[mask_key]
                    if mask.shape!=(len(image),) or not ((mask==0)|(mask==1)).all():
                        raise ValueError("카메라 mask는 bool/0·1 [Ncam]이어야 합니다.")
                    image=torch.where(mask.bool()[:,None,None,None],image,torch.zeros_like(image))
                row[key]=image.float()/255 if image.dtype==torch.uint8 else image.float()
                if not torch.isfinite(row[key]).all() or row[key].min()<0 or row[key].max()>1:
                    raise ValueError("이미지 값은 [0,1]이어야 합니다.")
        temporal={"previous_images","current_to_previous"}&row.keys()
        if temporal and len(temporal)!=2:raise ValueError("과거 이미지와 pose가 함께 필요합니다.")
        for key in ("camera_valid","previous_camera_valid"):
            if key in row and not ((row[key]==0)|(row[key]==1)).all():
                raise ValueError("카메라 valid mask는 0/1 또는 bool이어야 합니다.")
        return {k:(v.bool() if k in {"camera_valid","previous_camera_valid"} else v.float()) for k,v in row.items()}


def occupancy_loss(logits,target):
    if logits.shape!=target.shape or not torch.isfinite(target).all() or ((target<0)|(target>1)).any():
        raise ValueError("target은 logits와 같은 [B,1,Hbev,Wbev]의 유한한 0~1 값입니다.")
    bce=F.binary_cross_entropy_with_logits(logits,target)
    prob=logits.sigmoid()
    dice=1-(2*(prob*target).sum((1,2,3))+1e-6)/(prob.sum((1,2,3))+target.sum((1,2,3))+1e-6)
    return bce+dice.mean()


def forward_batch(model,batch,temporal=True):
    previous=None
    if temporal and "previous_images" in batch:
        # 짧은 시험용 truncated history: 이전 프레임까지 역전파하지 않는다.
        # 이전 BEV를 target 정답으로 대체하면 정답 누수가 되므로 금지한다.
        with torch.no_grad():
            previous=model(batch["previous_images"],batch["intrinsics"],batch["ego_to_camera"],
                           camera_valid=batch.get("previous_camera_valid"))
    return model(batch["images"],batch["intrinsics"],batch["ego_to_camera"],
                 None if previous is None else previous["bev"].detach(),
                 None if previous is None else batch["current_to_previous"],
                 None if previous is None else previous["visible"],batch.get("camera_valid"))


def run_epoch(model,loader,optimizer=None,device="cpu",temporal=True):
    model.train(optimizer is not None)
    total,count,intersection,predicted,truth=0.,0,0.,0.,0.
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            if optimizer is not None:optimizer.zero_grad(set_to_none=True)
            result=forward_batch(model,batch,temporal)
            loss=occupancy_loss(result["logits"],batch["target"])
            if not torch.isfinite(loss):raise RuntimeError("유한하지 않은 loss")
            if optimizer is not None:
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            n=len(batch["images"]);total+=float(loss.detach())*n;count+=n
            p=result["logits"].detach()>0;t=batch["target"]>.5
            intersection+=float((p&t).sum());predicted+=float(p.sum());truth+=float(t.sum())
    if count==0:raise ValueError("빈 loader")
    return {"loss":total/count,"dice":(2*intersection+1e-6)/(predicted+truth+1e-6)}


def train_model(train_dataset,val_dataset,config=BEVConfig(),epochs=8,batch_size=8,lr=.003,
                checkpoint="outputs/bevformer.pt",device="cpu",temporal=True):
    if epochs<1:raise ValueError("epochs>=1이어야 합니다.")
    model=TinyBEVFormer(config).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    train=DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    val=DataLoader(val_dataset,batch_size=batch_size)
    best=float("inf");history=[];path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,epochs+1):
        tr=run_epoch(model,train,optimizer,device,temporal)
        va=run_epoch(model,val,None,device,temporal)
        history.append({"epoch":epoch,"train":tr,"val":va})
        print(f"epoch={epoch:02d} train={tr['loss']:.4f} val={va['loss']:.4f} dice={va['dice']:.3f}")
        if va["loss"]<best:
            best=va["loss"]
            torch.save({"model":model.state_dict(),"config":asdict(config),"epoch":epoch,
                        "val":va,"temporal":temporal,"optimizer":optimizer.state_dict()},path)
    restored=load_model(path,device)
    return restored,history


def load_model(path,device="cpu"):
    state=torch.load(path,map_location=device,weights_only=True)
    model=TinyBEVFormer(BEVConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def stream_step(model,images,intrinsics,ego_to_camera,world_from_ego,state=None,camera_valid=None):
    """한 시점 추론 + 다음 시점 상태. 시퀀스/장면이 바뀌면 state=None으로 초기화.

    state를 사용하면 batch의 각 행은 이전과 같은 장면/차량을 유지해야 한다.
    훈련 미니배치를 shuffle한 결과를 이런 state에 그대로 이어 붙이지 않는다.
    """
    model.eval()
    relative=None if state is None else torch.linalg.inv(state["world_from_ego"])@world_from_ego
    result=model(images,intrinsics,ego_to_camera,
                 None if state is None else state["bev"],relative,
                 None if state is None else state["visible"],camera_valid)
    new_state={"bev":result["bev"].detach(),"visible":result["visible"].detach(),
               "world_from_ego":world_from_ego.detach().clone()}
    return result["logits"].sigmoid(),new_state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--cameras",type=int,default=3)
    parser.add_argument("--grid",type=int,default=12)
    parser.add_argument("--image-size",type=int,default=32)
    parser.add_argument("--spatial-only",action="store_true")
    parser.add_argument("--temporal-fusion",choices=["gate","attention"],default="gate")
    parser.add_argument("--data-root",help="train/*.npz 와 val/*.npz")
    parser.add_argument("--checkpoint",default="outputs/bevformer.pt")
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(7)
    config=BEVConfig(height=args.grid,width=args.grid,temporal_fusion=args.temporal_fusion)
    if args.data_root:
        train=NPZBEVDataset(Path(args.data_root)/"train");val=NPZBEVDataset(Path(args.data_root)/"val")
    else:
        train=ToyGroundScenes(64,config,args.image_size,args.cameras,1000)
        val=ToyGroundScenes(16,config,args.image_size,args.cameras,9000)
    model,history=train_model(train,val,config,args.epochs,checkpoint=args.checkpoint,
                              device=args.device,temporal=not args.spatial_only)
    row=next(iter(DataLoader(val,batch_size=2)));row={k:v.to(args.device) for k,v in row.items()}
    restored=load_model(args.checkpoint,args.device)
    with torch.no_grad():
        first=forward_batch(model,row,not args.spatial_only)["logits"]
        second=forward_batch(restored,row,not args.spatial_only)["logits"]
    print("reload logits equal:",torch.allclose(first,second),"output:",tuple(first.shape))
    print("toy ground occupancy 검증이며 원 BEVFormer/실제 주행 성능이 아닙니다.")


if __name__=="__main__":main()
