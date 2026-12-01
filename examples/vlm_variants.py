"""추가 VLM 실습: 토큰 배치·위치, 압축 router, 선호/정책 손실, 답변 생성.

python -m examples.vlm_variants --mode all
각 mode는 외부 모델 다운로드 없이 실행한다. 실제 논문 전체 학습 recipe는 아니다.
"""
import argparse
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from src.vlm_exam_ops import (video_position_ids,multi_axis_rope,merge_video_grids,
    insert_visual_placeholders,compression_demo,dpo_pair_loss,sequence_clipped_policy_loss,
    group_advantages)
from src.vlm_bridge import (SimpleTokenizer,make_demo_model,pretrain_toy_lm,color_batch,
    train_bridge,demo_metadata,load_demo_checkpoint)


def layout_demo():
    """가변 동영상 토큰을 합치고 placeholder에 넣는 과정을 실제로 실행."""
    video=torch.arange(2*3*4*3,dtype=torch.float32).reshape(2,3,4,3)
    still=torch.randn(1,2,2,3)
    merged,valid=merge_video_grids([video,still])
    projector=nn.Linear(12,12)
    visual=projector(merged)
    count=valid.sum(-1).tolist()
    length=max(count)+3
    ids=torch.zeros(2,length,dtype=torch.long)
    text_valid=torch.zeros_like(ids,dtype=torch.bool)
    labels=torch.full_like(ids,-100)
    for i,n in enumerate(count):
        # 토큰 9를 image placeholder로 정의한 toy vocabulary.
        ids[i,:n]=9;ids[i,n:n+3]=torch.tensor([1,4,2])
        text_valid[i,:n+3]=True;labels[i,n+1:n+3]=torch.tensor([4,2])
    embedding=nn.Embedding(10,12)
    packed,packed_labels=insert_visual_placeholders(ids,embedding(ids),
        [visual[i,valid[i]] for i in range(2)],9,text_valid,labels)
    positions=video_position_ids(torch.tensor([0.,.5]),2,2)
    q=torch.randn(1,2,len(positions),12);k=torch.randn_like(q)
    qr,kr=multi_axis_rope(q,k,positions,(4,4,4))
    packed.square().mean().backward()
    print("merged:",tuple(merged.shape),"valid tokens:",count)
    print("placeholder packed:",tuple(packed.shape),"answer counts:",(packed_labels!=-100).sum(-1).tolist())
    print("video positions first/last:",positions[0].tolist(),positions[-1].tolist())
    print("RoPE norm preserved:",torch.allclose(q.norm(dim=-1),qr.norm(dim=-1),atol=1e-5))
    print("projector gradient:",float(projector.weight.grad.abs().sum()))


def policy_demo(steps=60):
    """선호 응답의 확률을 올리는 DPO optimizer와 GSPO surrogate 한 단계.

    이 데모는 고정 응답 logprob를 다루는 부품 검증이다. 롤아웃/보상모델/BCO를
    결합한 InternVL Cascade RL 전체 구현이나 일반 LLM reasoning 개선은 아니다.
    """
    raw=nn.Parameter(torch.zeros(2))
    optimizer=torch.optim.Adam([raw],lr=.1)
    initial=None
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logp=F.log_softmax(raw,0)
        reference=torch.full((1,),-torch.log(torch.tensor(2.)).item())
        loss=dpo_pair_loss(logp[0:1],logp[1:2],reference,reference,beta=.5)
        if initial is None:initial=float(loss.detach())
        loss.backward();optimizer.step()
    print(f"DPO toy loss {initial:.4f}->{float(loss.detach()):.4f}, preferred probability={float(raw.softmax(0)[0]):.4f}")
    # 동일 질문의 두 응답: 좋은 응답은 양의 advantage, 나쁜 응답은 음의 advantage.
    advantage=group_advantages(torch.tensor([[1.,0.]])).reshape(-1)
    old=torch.full((2,3),-1.0)
    new=old.clone().requires_grad_(True)
    mask=torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool)
    objective,ratio=sequence_clipped_policy_loss(new,old,mask,advantage)
    objective.backward()
    print("GSPO ratios:",ratio.tolist(),"logp gradients:",new.grad.tolist())


def generation_demo(steps=100,checkpoint="artifacts/variants_generation.pt"):
    """새 spatial merger를 연결부 관점에서 사용하는 작은 답변 학습·EOS·복원 검증."""
    tokenizer=SimpleTokenizer()
    model=make_demo_model(tokenizer,"merge","full")
    pretrain_toy_lm(model.lm,tokenizer,steps=150,visual_tokens=1)
    model.set_train_mode("bridge")
    x,names=color_batch(24,seed=81)
    vx,vnames=color_batch(8,seed=82)
    prompt=tokenizer(["what color ?"]*len(x),bos=True)
    answer=tokenizer(names,eos=True)
    vp=tokenizer(["what color ?"]*len(vx),bos=True)
    va=tokenizer(vnames,eos=True)
    model,history=train_bridge(model,x,prompt,answer,steps=steps,validation=(vx,vp,va),
        checkpoint=checkpoint,metadata=demo_metadata(tokenizer,"merge","bridge"))
    restored,tok,_=load_demo_checkpoint(checkpoint)
    outputs=restored.generate(vx,vp,eos_id=tok.eos_id,max_new_tokens=3)
    decoded=[tok.decode(row) for row in outputs]
    exact=sum(a==b for a,b in zip(decoded,vnames))/len(vnames)
    print("generation loss:",history[0]["train_loss"],"->",history[-1]["train_loss"])
    print("generation exact-match:",exact,"all EOS:",all(row[-1]==tok.eos_id for row in outputs))
    print(list(zip(vnames[:4],decoded[:4])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["all","layout","compression","policy","generate"],default="all")
    parser.add_argument("--steps",type=int,default=150)
    parser.add_argument("--router-steps",type=int,default=200)
    parser.add_argument("--output-dir",type=Path,default=Path("artifacts/vlm_variants"))
    args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(7)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.mode in ("all","layout"):layout_demo()
    if args.mode in ("all","compression"):
        print("compression:",compression_demo(args.steps,args.router_steps,args.output_dir/"compression.pt"))
    if args.mode in ("all","policy"):policy_demo()
    if args.mode in ("all","generate"):
        generation_demo(args.steps,args.output_dir/"generation.pt")


if __name__=="__main__":
    main()
