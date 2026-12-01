"""Qwen2.5-VL / InternVL3.5 관련 시험용 텐서·손실 부품.

원 모델 전체의 재현은 아니다. 각 함수는 독립적으로 읽고 수정할 수 있으며
특히 축, mask의 의미, gradient가 흘러야 하는 대상을 한글로 명시한다.
전체 실행 예제: python -m examples.vlm_variants --mode all
"""
from __future__ import annotations

from pathlib import Path
import math
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


def video_position_ids(timestamps: Tensor, grid_h: int, grid_w: int,
                       tokens_per_second: float = 2.0) -> Tensor:
    """프레임 실제 시각 [T] -> [T*H*W,3]의 (time,row,col) 위치.

    출력 순서: frame -> row -> col. time=timestamps*초당 위치 단위이며
    float를 유지한다. 원 Qwen processor의 정수화/temporal patch stride 규약과
    동일하지 않으므로 원본 가중치에 직접 끼워 넣지 않는다.
    FPS가 변해도 같은 실제 시각에는 같은 time 좌표가 배정되는 것이 핵심이다.
    """
    timestamps = torch.as_tensor(timestamps)
    if timestamps.ndim != 1 or timestamps.numel() == 0:
        raise ValueError("timestamps는 비어 있지 않은 1차원 초 단위 배열입니다.")
    if grid_h < 1 or grid_w < 1 or tokens_per_second <= 0:
        raise ValueError("grid 크기와 tokens_per_second는 양수여야 합니다.")
    if not torch.isfinite(timestamps).all() or (timestamps < 0).any():
        raise ValueError("시각은 유한한 0 이상의 초 단위입니다.")
    if (timestamps[1:] < timestamps[:-1]).any():
        raise ValueError("프레임 시각은 시간 순서대로 입력합니다.")
    t, y, x = torch.meshgrid(timestamps.float()*tokens_per_second,
                            torch.arange(grid_h, device=timestamps.device, dtype=torch.float32),
                            torch.arange(grid_w, device=timestamps.device, dtype=torch.float32), indexing="ij")
    return torch.stack([t, y, x], -1).reshape(-1, 3)


def multi_axis_rope(q: Tensor, k: Tensor, positions: Tensor,
                    axis_dims: tuple[int, int, int], base: float = 10000.) -> tuple[Tensor, Tensor]:
    """q/k [B,heads,L,D]에 시간·높이·너비별 회전을 적용한다.

    positions: [B,L,3] 또는 [L,3]. axis_dims는 세 축에 배정할 실제 채널 수,
    각각 짝수이고 합=D. 각 축 안에서 인접 두 채널을 한 평면으로 회전한다.
    원 Qwen MRoPE의 section 배열·rotate_half와 동일한 weight layout이 아니다.
    이미 RoPE가 적용된 query/key에 한 번 더 적용하지 않는다.
    """
    if q.shape != k.shape or q.ndim != 4:
        raise ValueError("q/k는 같은 [B,heads,L,D] 크기여야 합니다.")
    if len(axis_dims) != 3 or any(d < 0 or d % 2 for d in axis_dims) or sum(axis_dims) != q.shape[-1]:
        raise ValueError("axis_dims는 합이 D인 세 개의 0 이상 짝수입니다.")
    if base <= 0:
        raise ValueError("base는 양수여야 합니다.")
    pos = torch.as_tensor(positions, device=q.device)
    if pos.ndim == 2:
        pos = pos.unsqueeze(0).expand(q.shape[0], -1, -1)
    if pos.shape != (q.shape[0], q.shape[2], 3) or not torch.isfinite(pos).all():
        raise ValueError("positions는 유한한 [B,L,3] 또는 [L,3]입니다.")
    def rotate(value):
        outputs, start = [], 0
        for axis, width in enumerate(axis_dims):
            if not width:
                continue
            # 삼각함수는 float32에서 계산 후 입력 dtype으로 변환한다.
            inverse_freq = base ** (-torch.arange(0, width, 2, device=q.device).float()/width)
            theta = pos[..., axis].float()[..., None] * inverse_freq
            cosine, sine = theta.cos()[:, None], theta.sin()[:, None]
            pair = value[..., start:start+width].float().reshape(*value.shape[:-1], width//2, 2)
            a, b = pair.unbind(-1)
            rotated = torch.stack([a*cosine-b*sine, a*sine+b*cosine], -1).flatten(-2)
            outputs.append(rotated.to(value.dtype))
            start += width
        return torch.cat(outputs, -1)
    return rotate(q), rotate(k)


def merge_video_grids(grids: list[Tensor], masks: list[Tensor] | None = None):
    """서로 다른 [T,H,W,D] 영상/이미지 토큰을 프레임별 2×2 연결한다.

    정지 이미지는 T=1. 시간 축은 합치지 않는다. 출력 [B,Vmax,4D]와 bool mask.
    홀수 H/W는 오른쪽/아래 0 padding; 그룹 중 하나라도 유효하면 유효 토큰이다.
    concat 순서는 TL,TR,BL,BR. 실제 LM 차원 변환은 별도 Linear(4D,Dlm)가 한다.
    invalid 위치에 NaN이 들어와도 where로 제거한 뒤 재배열한다.
    """
    if not grids:
        raise ValueError("grid 목록이 비어 있습니다.")
    if masks is not None and len(masks) != len(grids):
        raise ValueError("masks와 grids의 샘플 수가 다릅니다.")
    sequences, valid_sequences = [], []
    dimension = grids[0].shape[-1]
    for i, grid in enumerate(grids):
        if grid.ndim != 4 or min(grid.shape[:3]) < 1 or grid.shape[-1] != dimension:
            raise ValueError("모든 grid는 같은 D의 비어 있지 않은 [T,H,W,D]입니다.")
        valid = torch.ones(grid.shape[:3], dtype=torch.bool, device=grid.device) if masks is None else masks[i]
        if valid.shape != grid.shape[:3] or valid.dtype != torch.bool:
            raise ValueError("각 mask는 bool[T,H,W]입니다.")
        if not torch.isfinite(grid[valid]).all():
            raise ValueError("유효 토큰의 특징에는 NaN/Inf가 없어야 합니다.")
        clean = torch.where(valid[..., None], grid, 0.)
        t,h,w,d = grid.shape
        clean = F.pad(clean, (0,0,0,w%2,0,h%2))
        valid = F.pad(valid, (0,w%2,0,h%2), value=False)
        hp,wp = clean.shape[1:3]
        merged = clean.reshape(t,hp//2,2,wp//2,2,d).permute(0,1,3,2,4,5).reshape(-1,4*d)
        merged_valid = valid.reshape(t,hp//2,2,wp//2,2).permute(0,1,3,2,4).reshape(-1,4).any(-1)
        sequences.append(merged)
        valid_sequences.append(merged_valid)
    return pad_sequence(sequences,batch_first=True), pad_sequence(valid_sequences,batch_first=True,padding_value=False)


def insert_visual_placeholders(input_ids: Tensor, text_embeddings: Tensor,
                              visual_features: list[Tensor], placeholder_id: int,
                              text_valid: Tensor, labels: Tensor | None = None):
    """placeholder 한 개당 visual token 한 개를 넣는다. 시퀀스 길이는 유지한다.

    input_ids [B,L], embeddings [B,L,D], visual_features[i] [Vi,D].
    여러 이미지면 각 이미지의 토큰을 등장 순서대로 연결해 visual_features[i]로 준다.
    placeholder는 유효 text 위치여야 하고 개수는 Vi와 정확히 일치해야 한다.
    하나의 <image>를 V개 토큰으로 늘리는 방식은 별도의 packing이 필요하다.
    """
    if input_ids.ndim != 2 or input_ids.dtype != torch.long:
        raise ValueError("input_ids는 long[B,L]입니다.")
    if text_embeddings.shape[:2] != input_ids.shape or text_embeddings.ndim != 3:
        raise ValueError("embedding shape은 [B,L,D]입니다.")
    if text_valid.shape != input_ids.shape or text_valid.dtype != torch.bool:
        raise ValueError("text_valid는 bool[B,L]입니다.")
    if len(visual_features) != len(input_ids):
        raise ValueError("배치별 visual_features가 필요합니다.")
    if labels is not None and (labels.shape != input_ids.shape or labels.dtype != torch.long):
        raise ValueError("labels는 input_ids와 같은 long tensor입니다.")
    result = text_embeddings.clone()
    output_labels = None if labels is None else labels.clone()
    for i, feature in enumerate(visual_features):
        slots = input_ids[i] == placeholder_id
        if (slots & ~text_valid[i]).any():
            raise ValueError("padding 위치에는 visual placeholder를 둘 수 없습니다.")
        if feature.ndim != 2 or feature.shape != (int(slots.sum()),result.shape[-1]):
            raise ValueError(f"샘플 {i}: placeholder 수와 visual token 수/차원이 일치해야 합니다.")
        result[i,slots] = feature.to(result)  # CopySlices 덕분에 연결부 gradient가 유지된다.
        if output_labels is not None:
            output_labels[i,slots | ~text_valid[i]] = -100
    return result, output_labels


def masked_token_kl(student_logits: Tensor, teacher_logits: Tensor, valid: Tensor,
                    temperature: float = 1.0, reduction: str = "mean") -> Tensor:
    """KL(teacher || student), 입력 [B,L,V], valid=답변 토큰 bool[B,L].

    teacher는 detach, student만 학습. T² 보정은 일반적인 distillation 선택이며
    원 ViCO의 기본 T=1에서 추가 효과가 없다. 평균은 샘플마다 유효 token 평균 후
    유효 답변이 있는 샘플들 평균이다. prompt/패딩을 token 수에 넣지 않는다.
    """
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("두 logits는 같은 [B,L,V] 크기여야 합니다.")
    if valid.shape != student_logits.shape[:2] or valid.dtype != torch.bool or temperature <= 0:
        raise ValueError("valid shape/dtype과 temperature를 확인하세요.")
    if reduction not in ("mean","none"):
        raise ValueError("reduction은 mean 또는 none입니다.")
    if not torch.isfinite(student_logits[valid]).all() or not torch.isfinite(teacher_logits[valid]).all():
        raise ValueError("유효 위치의 logits는 유한해야 합니다.")
    s = torch.where(valid[...,None],student_logits,0.).float()/temperature
    t = torch.where(valid[...,None],teacher_logits.detach(),0.).float()/temperature
    log_s,log_t = F.log_softmax(s,-1),F.log_softmax(t,-1)
    token_kl = (log_t.exp()*(log_t-log_s)).sum(-1) * temperature**2
    token_kl = torch.where(valid,token_kl,0.)
    counts = valid.sum(-1)
    per_sample = token_kl.sum(-1)/counts.clamp_min(1)
    if reduction == "none":
        return per_sample
    return per_sample.sum()/(counts>0).sum().clamp_min(1)


@torch.no_grad()
def compression_router_targets(high_kl: Tensor, low_kl: Tensor, *, threshold: float | None = None,
                               quantile: float = .5, eps: float = 1e-3):
    """압축 손실 비율로 0=low token, 1=high token 정답을 만든다.

    입력은 동일 frozen reference에 대한 고/저해상도 KL [B].
    ratio=low/max(high,eps); 둘 다 eps 이하이면 비율=1로 처리한다.
    threshold가 없으면 현재 TRAIN 표본의 quantile로 정한다. 실전 원 ViCO는
    sliding window 통계로 threshold를 갱신한다. 검증/추론에서는 훈련 threshold 고정.
    """
    if high_kl.shape != low_kl.shape or high_kl.ndim != 1 or high_kl.numel()==0:
        raise ValueError("high/low KL은 비어 있지 않은 같은 [B]입니다.")
    if not 0 <= quantile <= 1 or eps <= 0:
        raise ValueError("quantile은 [0,1], eps는 양수입니다.")
    if not torch.isfinite(high_kl).all() or not torch.isfinite(low_kl).all():
        raise ValueError("KL에 NaN/Inf가 있습니다.")
    high,low = high_kl.clamp_min(0),low_kl.clamp_min(0)
    ratio = low/high.clamp_min(eps)
    ratio = torch.where((high<=eps)&(low<=eps),torch.ones_like(ratio),ratio)
    cutoff = float(torch.quantile(ratio.float(),quantile)) if threshold is None else float(threshold)
    if not math.isfinite(cutoff):
        raise ValueError("threshold는 유한해야 합니다.")
    return (ratio>=cutoff).long(),cutoff,ratio


def response_logprobs(logits: Tensor, labels: Tensor):
    """Causal logits [B,L,V]와 labels[B,L] -> logp[B,L-1], answer mask.

    labels=-100은 질문/visual/padding. 한 번만 shift하며, DPO는 합,
    GSPO ratio는 token 개수로 나눈 평균을 사용하므로 reduction은 여기서 하지 않는다.
    """
    if logits.shape[:2] != labels.shape or labels.dtype != torch.long:
        raise ValueError("labels는 logits의 B/L과 같은 long tensor입니다.")
    target = labels[:,1:]
    valid = target != -100
    safe_target = target.masked_fill(~valid,0)
    safe_logits = torch.where(valid[...,None],logits[:,:-1],0.)
    values = F.log_softmax(safe_logits.float(),-1).gather(-1,safe_target[...,None]).squeeze(-1)
    return torch.where(valid,values,0.),valid


def sequence_logprob(token_logp: Tensor, valid: Tensor, average: bool = False):
    if token_logp.shape != valid.shape or token_logp.ndim != 2 or valid.dtype != torch.bool:
        raise ValueError("token_logp와 bool valid는 같은 [B,L]입니다.")
    if not valid.any(-1).all() or not torch.isfinite(token_logp[valid]).all():
        raise ValueError("각 응답에 하나 이상의 유한한 정답 token logprob가 필요합니다.")
    result = torch.where(valid,token_logp,0.).sum(-1)
    return result/valid.sum(-1) if average else result


def dpo_pair_loss(policy_chosen: Tensor, policy_rejected: Tensor,
                  reference_chosen: Tensor, reference_rejected: Tensor, beta: float = .1):
    """응답 전체 logprob 합 [B]의 선호 손실. reference는 자동 detach.

    chosen/rejected는 같은 질문의 선호/비선호 응답이다. 단순 클래스 점수가 아니라
    정답 응답 토큰의 logprob 합을 넣는다. 이것만으로 InternVL MPO 전체가 되지 않는다.
    """
    values=(policy_chosen,policy_rejected,reference_chosen,reference_rejected)
    if any(v.ndim!=1 or v.shape!=policy_chosen.shape for v in values) or beta<=0:
        raise ValueError("네 입력은 같은 [B], beta는 양수입니다.")
    if any(not torch.isfinite(v).all() for v in values):
        raise ValueError("logprob는 유한해야 합니다.")
    margin=(policy_chosen-policy_rejected)-(reference_chosen-reference_rejected).detach()
    return -F.logsigmoid(beta*margin).mean()


def group_advantages(rewards: Tensor, eps: float = 1e-6):
    """동일 질문마다 G개 응답 보상 [Q,G]을 정규화. 같은 보상이면 모두 0."""
    if rewards.ndim!=2 or rewards.shape[1]<2 or not torch.isfinite(rewards).all():
        raise ValueError("질문별 2개 이상의 유한한 보상이 필요합니다.")
    reward=rewards.detach()
    return (reward-reward.mean(-1,keepdim=True))/reward.std(-1,keepdim=True,unbiased=False).clamp_min(eps)


def sequence_clipped_policy_loss(new_logp: Tensor, old_logp: Tensor, valid: Tensor,
                                 advantage: Tensor, epsilon: float = .2):
    """GSPO 형태의 응답 단위 ratio/clipping 부품. 전체 rollout 엔진은 아니다.

    logp [B,L]은 동일한 old-policy sampled response의 token logprob.
    ratio=exp(mean(new-old)); advantage는 응답별 [B]이며 detach한다.
    양/음 advantage 모두 min(r*A,clip(r)*A)로 처리한 뒤 최적화용 음수를 취한다.
    수치 오버플로우를 숨기지 않도록 극단 ratio는 명시적 오류로 보고한다.
    """
    if new_logp.shape!=old_logp.shape or advantage.shape!=(new_logp.shape[0],):
        raise ValueError("new/old logp와 advantage의 크기가 다릅니다.")
    if not 0<epsilon<1 or not torch.isfinite(advantage).all():
        raise ValueError("epsilon은 (0,1), advantage는 유한해야 합니다.")
    # 각각 검사한 뒤 빼므로 무효 위치의 NaN도 연산 전에 제거한다.
    new_avg=sequence_logprob(new_logp,valid,average=True)
    old_avg=sequence_logprob(old_logp.detach(),valid,average=True)
    log_ratio=new_avg-old_avg
    if (log_ratio.abs()>60).any():
        raise ValueError("정책 차이가 비정상적으로 큽니다. old logp/응답 대응을 확인하세요.")
    ratio=log_ratio.exp()
    a=advantage.detach()
    objective=torch.minimum(ratio*a,ratio.clamp(1-epsilon,1+epsilon)*a)
    return -objective.mean(),ratio.detach()


class CompressionStudent(nn.Module):
    """토큰 압축의 정보 손실을 흉내 내는 작은 분포 예측기. 실제 VLM이 아니다."""
    def __init__(self,dim=6,vocab=4):
        super().__init__();self.dim,self.vocab=dim,vocab
        self.high=nn.Linear(dim,vocab);self.low=nn.Linear(dim,vocab)
    def forward(self,features,high=True):
        if high:
            logits=self.high(features)
        else:
            # 저해상도에서 뒤쪽 3개 세부 특징이 사라지는 단순한 가정.
            mask=torch.arange(self.dim,device=features.device)<self.dim//2
            logits=self.low(features*mask)
        return logits[:,None,:].expand(-1,2,-1)


def compression_demo(steps=150,router_steps=200,checkpoint="artifacts/compression.pt"):
    """단계1 high/low student KL 학습 -> 단계2 student 고정 후 router CE 학습.

    독립 seed로 validation 특징을 만들고 최선 validation 상태를 복구한다.
    threshold는 훈련 집합에서만 만든다. checkpoint에는 구성/분기/threshold를 저장한다.
    """
    if steps<1 or router_steps<1:
        raise ValueError("학습 step 수는 양수입니다.")
    torch.manual_seed(19)
    teacher=nn.Linear(6,4,bias=False).requires_grad_(False).eval()
    with torch.no_grad():
        teacher.weight.copy_(torch.tensor([[2.,0,0,2.,0,0],[-2.,0,0,-2.,0,0],
                                          [0,2.,0,0,2.,0],[0,-2.,0,0,-2.,0]]))
    student=CompressionStudent()
    router=nn.Sequential(nn.Linear(6,32),nn.GELU(),nn.Linear(32,2))
    train=torch.randn(192,6,generator=torch.Generator().manual_seed(21))
    val=torch.randn(96,6,generator=torch.Generator().manual_seed(79))
    valid=torch.ones(192,2,dtype=torch.bool)
    vvalid=torch.ones(96,2,dtype=torch.bool)
    with torch.no_grad():
        target=teacher(train)[:,None].expand(-1,2,-1)
        vtarget=teacher(val)[:,None].expand(-1,2,-1)
    optimizer=torch.optim.Adam(student.parameters(),lr=.04)
    history=[];best=float("inf");best_state=None
    for _ in range(steps):
        student.train();optimizer.zero_grad(set_to_none=True)
        loss=(masked_token_kl(student(train,True),target,valid)+masked_token_kl(student(train,False),target,valid))/2
        loss.backward();optimizer.step();student.eval()
        with torch.no_grad():
            score=float((masked_token_kl(student(val,True),vtarget,vvalid)+masked_token_kl(student(val,False),vtarget,vvalid))/2)
        history.append(float(loss.detach()))
        if score<best:
            best=score;best_state={k:v.detach().clone() for k,v in student.state_dict().items()}
    student.load_state_dict(best_state);student.requires_grad_(False).eval()
    with torch.no_grad():
        high=masked_token_kl(student(train,True),target,valid,reduction="none")
        low=masked_token_kl(student(train,False),target,valid,reduction="none")
        labels,threshold,_=compression_router_targets(high,low)
        vhigh=masked_token_kl(student(val,True),vtarget,vvalid,reduction="none")
        vlow=masked_token_kl(student(val,False),vtarget,vvalid,reduction="none")
        vlabels,_,_=compression_router_targets(vhigh,vlow,threshold=threshold)
    optimizer=torch.optim.Adam(router.parameters(),lr=.02)
    rbest=float("inf");rstate=None
    for _ in range(router_steps):
        router.train();optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(router(train),labels);loss.backward();optimizer.step()
        router.eval()
        with torch.no_grad():score=float(F.cross_entropy(router(val),vlabels))
        if score<rbest:
            rbest=score;rstate={k:v.detach().clone() for k,v in router.state_dict().items()}
    router.load_state_dict(rstate);router.eval()
    with torch.no_grad():accuracy=float((router(val).argmax(-1)==vlabels).float().mean())
    state={"student":student.state_dict(),"router":router.state_dict(),"teacher":teacher.state_dict(),
           "config":{"dim":6,"vocab":4},"threshold":threshold,"history":history}
    path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True);torch.save(state,path)
    restored_student,restored_router,restored=load_compression_checkpoint(path)
    with torch.no_grad():
        equal=torch.equal(student(val),restored_student(val)) and torch.equal(router(val),restored_router(val))
    return {"first_loss":history[0],"last_loss":history[-1],"best_val_kl":best,
            "router_val_accuracy":accuracy,"threshold":threshold,"reload_equal":equal}


def load_compression_checkpoint(path):
    state=torch.load(path,map_location="cpu",weights_only=True)
    student=CompressionStudent(**state["config"])
    router=nn.Sequential(nn.Linear(state["config"]["dim"],32),nn.GELU(),nn.Linear(32,2))
    student.load_state_dict(state["student"]);router.load_state_dict(state["router"])
    return student.eval(),router.eval(),state
