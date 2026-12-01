"""VLM 연결부 시험용 완전 실행 예제 (Qwen2.5-VL 원본 재현이 아님).

실행: python -m src.vlm_bridge --steps 160 --checkpoint outputs/bridge.pt
의존: torch. 네트워크/사전학습 가중치 다운로드 없이 CPU에서 학습한다.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


class SimpleTokenizer:
    """시험용 공백 토크나이저. PAD=0, BOS=1, EOS=2, UNK=3을 고정한다."""
    def __init__(self, words: Sequence[str] = ("what", "color", "?", "red", "green", "blue", "yellow")):
        self.tokens = ["<pad>", "<bos>", "<eos>", "<unk>"] + list(dict.fromkeys(words))
        self.stoi = {word: i for i, word in enumerate(self.tokens)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = 0, 1, 2, 3

    def __len__(self):
        return len(self.tokens)

    def __call__(self, texts: Sequence[str], *, bos=False, eos=False, max_length=None):
        if not texts:
            raise ValueError("빈 배치는 지원하지 않습니다.")
        rows = []
        for text in texts:
            ids = ([self.bos_id] if bos else []) + [self.stoi.get(x, self.unk_id) for x in text.lower().split()]
            if eos:
                ids.append(self.eos_id)
            if max_length is not None:
                if max_length < int(bos) + int(eos):
                    raise ValueError("max_length가 특수 토큰 수보다 작습니다.")
                ids = ids[:max_length]
                if eos and ids:
                    ids[-1] = self.eos_id
            if not ids:
                raise ValueError("각 문장은 한 토큰 이상이어야 합니다.")
            rows.append(torch.tensor(ids, dtype=torch.long))
        return pad_sequence(rows, batch_first=True, padding_value=self.pad_id)

    def decode(self, ids):
        return " ".join(self.tokens[int(i)] for i in ids if int(i) not in (0, 1, 2))


class LoRALinear(nn.Module):
    """y = W x + (alpha/r) B A x. 원래 W는 동결하고 A/B만 학습한다."""
    def __init__(self, base: nn.Linear, rank=4, alpha=8.0):
        super().__init__()
        if rank < 1:
            raise ValueError("rank는 양수여야 합니다.")
        self.base = base
        self.base.requires_grad_(False)
        self.A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def inject_lora(module: nn.Module, rank=4, alpha=8.0):
    """모든 nn.Linear에 LoRA를 설치한다. 중복 호출은 금지한다.

    nn.MultiheadAttention의 out_proj처럼 내부에서 .weight를 직접 읽는 모듈에는
    이 함수를 그대로 쓰지 않는다. 이 파일의 attention은 명시적 Linear를 사용한다.
    """
    if any(isinstance(m, LoRALinear) for m in module.modules()):
        raise ValueError("이미 LoRA가 설치되어 있습니다.")
    module.requires_grad_(False)
    def visit(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, rank, alpha))
            else:
                visit(child)
    visit(module)


class CausalBlock(nn.Module):
    def __init__(self, dim=32, heads=4):
        super().__init__()
        if dim % heads:
            raise ValueError("dim은 heads의 배수여야 합니다.")
        self.heads, self.dim = heads, dim
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, valid):
        b, length, dim = x.shape
        qkv = self.qkv(self.ln1(x)).reshape(b, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = q @ k.transpose(-1, -2) / math.sqrt(dim // self.heads)
        # True=참조 허용. causal과 key-padding은 목적이 서로 다르다.
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        allowed = causal[None, None] & valid[:, None, None, :]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1) * allowed.to(scores.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        y = (weights @ v).transpose(1, 2).reshape(b, length, dim)
        x = x + self.out(y)
        x = x + self.mlp(self.ln2(x))
        return x * valid.unsqueeze(-1)


class TinyCausalLM(nn.Module):
    """주어진 언어모델을 대신하는 작은 decoder-only LM. 입력 embedding 경로를 공개한다."""
    def __init__(self, vocab_size, dim=32, depth=2, heads=4, max_length=256):
        super().__init__()
        self.dim, self.max_length = dim, max_length
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.position = nn.Embedding(max_length, dim)
        self.blocks = nn.ModuleList([CausalBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, inputs_embeds, attention_mask):
        valid = attention_mask.bool()
        if inputs_embeds.shape[:2] != valid.shape:
            raise ValueError("embedding과 attention_mask의 B/T가 다릅니다.")
        # padding 수에 관계없이 실제 토큰의 위치를 세므로 padding 불변성이 유지된다.
        position_ids = (valid.long().cumsum(-1) - 1).clamp_min(0)
        if int(position_ids.max()) >= self.max_length:
            raise ValueError("문맥 길이가 max_length를 초과했습니다.")
        x = inputs_embeds + self.position(position_ids)
        for block in self.blocks:
            x = block(x, valid)
        return self.lm_head(self.norm(x))  # [B,T,vocab], shift는 loss에서 딱 한 번


class HFDecoderAdapter(nn.Module):
    """이미 제공된 HF causal LM을 주입할 때의 얇은 어댑터. 추가 패키지를 import하지 않는다.

    model은 get_input_embeddings(), forward(inputs_embeds,attention_mask,
    position_ids,use_cache,return_dict)를 지원해야 한다. Qwen2.5-VL 전체 wrapper가
    아닌 텍스트 causal decoder에 대한 계약이다. 실제 HF 모델 실행 검증은 별도이다.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.dim = model.get_input_embeddings().weight.shape[1]

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def forward(self, *, inputs_embeds, attention_mask):
        pos = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        return self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                          position_ids=pos, use_cache=False, return_dict=True).logits


class TinyVisionEncoder(nn.Module):
    """가변 해상도 RGB 이미지 -> patch tokens, 유효 mask, (grid_h,grid_w) 목록.

    Tensor[B,3,H,W] 또는 서로 다른 H/W를 가진 list[Tensor[3,H,W]]를 받는다.
    H/W를 patch_size 배수로 우측/하단 패딩하며 각 이미지의 실제 patch 수를 보존한다.
    """
    def __init__(self, dim=24, patch_size=8):
        super().__init__()
        self.dim, self.patch_size = dim, patch_size
        self.patch = nn.Conv2d(3, dim, patch_size, patch_size)

    def forward(self, images):
        samples = list(images)  # BCHW Tensor도 sample별 CHW로 순회 가능
        if not samples:
            raise ValueError("빈 이미지 배치입니다.")
        tokens, grids = [], []
        for image in samples:
            if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
                raise ValueError("이미지는 float CHW, 채널=3이어야 합니다.")
            if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError("데모 입력 범위는 유한한 [0,1]입니다. 정규화는 백본에 맞게 수정하세요.")
            h, w = image.shape[-2:]
            if h == 0 or w == 0:
                raise ValueError("빈 이미지는 지원하지 않습니다.")
            p = self.patch_size
            padded = F.pad(image[None], (0, (-w) % p, 0, (-h) % p))
            feature = self.patch(padded)
            grids.append(tuple(feature.shape[-2:]))
            tokens.append(feature.flatten(2).transpose(1, 2).squeeze(0))
        features = pad_sequence(tokens, batch_first=True)
        valid = torch.arange(features.shape[1], device=features.device)[None] < torch.tensor(
            [len(row) for row in tokens], device=features.device)[:, None]
        return features, valid, grids


class TokenProjector(nn.Module):
    """token 수를 유지하는 Linear 또는 2층 MLP 연결부."""
    def __init__(self, vision_dim, text_dim, kind="mlp"):
        super().__init__()
        if kind not in ("linear", "mlp"):
            raise ValueError("kind는 linear 또는 mlp입니다.")
        self.net = nn.Linear(vision_dim, text_dim) if kind == "linear" else nn.Sequential(
            nn.Linear(vision_dim, text_dim * 2), nn.GELU(), nn.Linear(text_dim * 2, text_dim))

    def forward(self, features, valid, grids=None):
        return self.net(features) * valid.unsqueeze(-1), valid


class QueryResampler(nn.Module):
    """학습 query K개가 가변 길이 vision tokens를 읽어 [B,K,D_text]로 압축한다."""
    def __init__(self, vision_dim, text_dim, queries=4, heads=4):
        super().__init__()
        if text_dim % heads or queries < 1:
            raise ValueError("text_dim/heads 및 queries를 확인하세요.")
        self.query = nn.Parameter(torch.randn(queries, text_dim) * 0.02)
        self.key_value = nn.Linear(vision_dim, text_dim)
        self.attn = nn.MultiheadAttention(text_dim, heads, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(text_dim)

    def forward(self, features, valid, grids=None):
        if not valid.any(1).all():
            raise ValueError("각 이미지에 유효한 vision token이 필요합니다.")
        kv = self.key_value(features)
        query = self.query[None].expand(len(features), -1, -1)
        # nn.MultiheadAttention에서는 key_padding_mask=True가 '차단'이다.
        out, _ = self.attn(query, kv, kv, key_padding_mask=~valid, need_weights=False)
        out = self.norm(out + query)
        return out, torch.ones(out.shape[:2], dtype=torch.bool, device=out.device)


class SpatialMergeProjector(nn.Module):
    """Qwen2.5-VL의 인접 2×2 patch -> 4D concat -> MLP 아이디어를 구현한다.

    이 예제는 row-major TL,TR,BL,BR 순서. 원본 토큰 배열/정규화 계약과의 동일성을
    가정하지 않는다. 홀수 grid는 0 패딩; 원 논문 입력은 resize로 정렬한다.
    """
    def __init__(self, vision_dim, text_dim):
        super().__init__()
        self.norm = nn.LayerNorm(vision_dim)
        self.mlp = nn.Sequential(nn.Linear(4 * vision_dim, 2 * text_dim), nn.GELU(),
                                 nn.Linear(2 * text_dim, text_dim))

    @staticmethod
    def group_2x2(grid):
        # [H,W,D] -> [ceil(H/2)*ceil(W/2),4D]
        h, w, d = grid.shape
        grid = F.pad(grid, (0, 0, 0, w % 2, 0, h % 2))
        hp, wp = grid.shape[:2]
        return grid.reshape(hp // 2, 2, wp // 2, 2, d).permute(0, 2, 1, 3, 4).reshape(-1, 4 * d)

    def forward(self, features, valid, grids):
        if grids is None or len(grids) != len(features):
            raise ValueError("공간 병합에는 각 이미지의 grid 크기가 필요합니다.")
        rows = []
        for row, mask, (h, w) in zip(features, valid, grids):
            # 이 vision encoder는 유효 token을 앞쪽에 연속 배치한다.
            if int(mask.sum()) != h * w or not mask[:h * w].all():
                raise ValueError("grid 크기와 valid token 수가 다릅니다.")
            grid = self.norm(row[:h * w]).reshape(h, w, -1)
            rows.append(self.mlp(self.group_2x2(grid)))
        out = pad_sequence(rows, batch_first=True)
        mask = torch.arange(out.shape[1], device=out.device)[None] < torch.tensor(
            [len(row) for row in rows], device=out.device)[:, None]
        return out, mask


def causal_answer_loss(logits, labels):
    """위치 t의 logit으로 token t+1을 예측한다. -100은 손실에서만 무시한다."""
    if logits.shape[:2] != labels.shape:
        raise ValueError("logit/label 시퀀스 크기가 다릅니다.")
    target = labels[:, 1:]
    if not (target != -100).any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100)


class VLMBridge(nn.Module):
    """vision + connector + causal LM을 입력 계약으로 연결한다.

    vision(images)->(features[B,P,Dv],valid[B,P],grids)
    connector(features,valid,grids)->(visual[B,K,Dt],visual_valid[B,K])
    LM.get_input_embeddings()(ids)->[B,L,Dt]
    LM(inputs_embeds=...,attention_mask=...)->logits[B,T,V]
    """
    def __init__(self, vision, connector, lm, pad_id=0, mode="bridge"):
        super().__init__()
        self.vision, self.connector, self.lm = vision, connector, lm
        self.pad_id = pad_id
        self.mode = ""
        self.set_train_mode(mode)

    def set_train_mode(self, mode):
        if mode not in ("bridge", "full", "lora"):
            raise ValueError("mode는 bridge/full/lora입니다.")
        if mode == "full" and any(isinstance(m, LoRALinear) for m in self.lm.modules()):
            raise ValueError("LoRA 주입 후 full 모드 전환은 새 원본 LM에서 시작하세요.")
        self.vision.requires_grad_(mode == "full")
        self.connector.requires_grad_(True)
        self.lm.requires_grad_(mode == "full")
        if mode == "lora":
            # 현재 tiny LM의 명시적 Linear에 한하여 검증했다.
            if not any(isinstance(m, LoRALinear) for m in self.lm.modules()):
                inject_lora(self.lm)
            for module in self.lm.modules():
                if isinstance(module, LoRALinear):
                    module.A.requires_grad_(True)
                    module.B.requires_grad_(True)
        self.mode = mode
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        # requires_grad=False만으로 Dropout/BN의 학습 동작이 꺼지지 않는다.
        if self.mode != "full":
            self.vision.eval()
            self.lm.eval()
        return self

    def visual_tokens(self, images):
        if any(p.requires_grad for p in self.vision.parameters()):
            features, valid, grids = self.vision(images)
        else:
            with torch.no_grad():
                features, valid, grids = self.vision(images)
        return self.connector(features, valid, grids)

    def pack(self, visual, visual_valid, prompt_ids, answer_ids=None):
        if prompt_ids.dtype != torch.long or (answer_ids is not None and answer_ids.dtype != torch.long):
            raise ValueError("텍스트 ids는 torch.long이어야 합니다.")
        if len(prompt_ids) != len(visual) or (answer_ids is not None and len(answer_ids) != len(visual)):
            raise ValueError("이미지/프롬프트/정답 배치 크기가 다릅니다.")
        embedding = self.lm.get_input_embeddings()
        rows, label_rows = [], []
        for i in range(len(visual)):
            v = visual[i, visual_valid[i]]
            p = prompt_ids[i, prompt_ids[i] != self.pad_id]
            if not len(p) or not len(v):
                raise ValueError("visual/prompt token이 한 개 이상 필요합니다.")
            a = prompt_ids.new_empty(0) if answer_ids is None else answer_ids[i, answer_ids[i] != self.pad_id]
            if answer_ids is not None and not len(a):
                raise ValueError("학습 정답은 EOS를 포함하여 한 토큰 이상이어야 합니다.")
            # 유효 visual/prompt/answer만 연결한 뒤 우측 padding -> 중간 padding 없음.
            rows.append(torch.cat([v, embedding(p), embedding(a)], dim=0))
            label_rows.append(torch.cat([p.new_full((len(v) + len(p),), -100), a]))
        packed = pad_sequence(rows, batch_first=True)
        labels = pad_sequence(label_rows, batch_first=True, padding_value=-100)
        valid = torch.arange(packed.shape[1], device=packed.device)[None] < torch.tensor(
            [len(row) for row in rows], device=packed.device)[:, None]
        return packed, valid, labels

    def forward(self, images, prompt_ids, answer_ids):
        visual, vmask = self.visual_tokens(images)
        packed, valid, labels = self.pack(visual, vmask, prompt_ids, answer_ids)
        # 핵심: LM 파라미터가 동결되어도 입력 visual embedding으로 향하는 역전파는 필요하다.
        # 따라서 여기에서 torch.no_grad()나 .detach()를 쓰면 connector 학습이 끊어진다.
        logits = self.lm(inputs_embeds=packed, attention_mask=valid)
        return {"loss": causal_answer_loss(logits, labels), "logits": logits, "labels": labels,
                "attention_mask": valid}

    @torch.no_grad()
    def generate(self, images, prompt_ids, *, eos_id=2, max_new_tokens=8):
        self.eval()
        visual, mask = self.visual_tokens(images)
        outputs = []
        # 시험용 단순 greedy decoder. cache/배치 고속화보다 EOS와 위치 정합성을 우선한다.
        for i in range(len(visual)):
            generated = []
            prompt = prompt_ids[i, prompt_ids[i] != self.pad_id]
            for _ in range(max_new_tokens):
                ids = torch.cat([prompt, prompt.new_tensor(generated)])[None]
                x, valid, _ = self.pack(visual[i:i+1], mask[i:i+1], ids)
                logits = self.lm(inputs_embeds=x, attention_mask=valid)
                token = int(logits[0, int(valid.sum()) - 1].argmax())
                generated.append(token)
                if token == eos_id:
                    break
            outputs.append(generated)
        return outputs


def color_batch(count=32, seed=123, size=16, device="cpu"):
    """연결부 데이터 계약 확인용 색상 데이터. 실제 자연영상 성능의 증거가 아니다."""
    generator = torch.Generator().manual_seed(seed)
    colors = torch.tensor([[1., .04, .04], [.04, 1., .04], [.04, .04, 1.], [1., 1., .04]])
    labels = torch.arange(count) % 4
    images = colors[labels, :, None, None].expand(-1, -1, size, size).clone()
    images = (images + torch.randn(images.shape, generator=generator) * .025).clamp(0, 1)
    names = ["red", "green", "blue", "yellow"]
    return images.to(device), [names[int(i)] for i in labels]



def load_image_text_json(path, tokenizer, *, device="cpu"):
    """JSON의 [{"image":"relative.png","prompt":"...","answer":"..."},...]를 읽는다.

    이미지 크기를 강제로 통일하지 않는다. 제공 백본의 resize/normalize가 있다면
    아래 [0,1] 변환을 그 전처리로 교체한다. 정답 끝에는 EOS를 반드시 붙인다.
    """
    import numpy as np
    from PIL import Image
    source = Path(path)
    records = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("JSON 최상위는 비어 있지 않은 record 목록이어야 합니다.")
    images, prompts, answers = [], [], []
    for row in records:
        if not all(key in row for key in ("image", "prompt", "answer")):
            raise ValueError("각 record에 image/prompt/answer가 필요합니다.")
        image_path = Path(row["image"])
        if not image_path.is_absolute():
            image_path = source.parent / image_path
        with Image.open(image_path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
        images.append(torch.from_numpy(array).permute(2, 0, 1).contiguous().to(device))
        prompts.append(row["prompt"])
        answers.append(row["answer"])
    return images, tokenizer(prompts, bos=True).to(device), tokenizer(answers, eos=True).to(device)


def pretrain_toy_lm(lm, tokenizer, *, steps=150, visual_tokens=4, device="cpu"):
    """'주어진 사전학습 LM'을 외부 다운로드 없이 만드는 toy 사전학습.

    색상 단어를 visual prefix 대신 반복 제공한 뒤 질문 -> 색상/EOS를 학습한다.
    이는 실제 대규모 LM 사전학습을 대신하는 단순 통합 테스트 준비 단계다.
    """
    if steps < 1:
        raise ValueError("pretrain steps는 1 이상이어야 합니다.")
    lm.to(device).train()
    lm.requires_grad_(True)
    colors = ["red", "green", "blue", "yellow"]
    prompt = tokenizer(["what color ?"] * 4, bos=True).to(device)
    answer = tokenizer(colors, eos=True).to(device)
    prefix = tokenizer(colors).to(device).expand(-1, visual_tokens)
    ids = torch.cat([prefix, prompt, answer], dim=1)
    labels = ids.clone()
    labels[:, :visual_tokens + prompt.shape[1]] = -100
    valid = torch.ones_like(ids, dtype=torch.bool)
    optimizer = torch.optim.AdamW(lm.parameters(), lr=0.005, weight_decay=0.0)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = lm(inputs_embeds=lm.get_input_embeddings()(ids), attention_mask=valid)
        loss = causal_answer_loss(logits, labels)
        loss.backward()
        optimizer.step()
    lm.eval()
    return float(loss.detach())


def make_demo_model(tokenizer, connector="mlp", mode="bridge"):
    vision, lm = TinyVisionEncoder(), TinyCausalLM(len(tokenizer))
    if connector in ("linear", "mlp"):
        bridge = TokenProjector(vision.dim, lm.dim, connector)
    elif connector == "query":
        bridge = QueryResampler(vision.dim, lm.dim, queries=4)
    elif connector == "merge":
        bridge = SpatialMergeProjector(vision.dim, lm.dim)
    else:
        raise ValueError("connector는 linear/mlp/query/merge입니다.")
    return VLMBridge(vision, bridge, lm, tokenizer.pad_id, mode)


def train_bridge(model, train_images, prompt_ids, answer_ids, *, steps=160, lr=0.01,
                 validation=None, checkpoint=None, seed=7, batch_size=None, metadata=None):
    """학습 가능한 파라미터만 최적화한다. validation은 (images,prompt,answer) tuple.

    batch_size=None이면 full-batch, 지정하면 무작위 미니배치를 사용한다.
    반환 모델은 검증 loss 최선 상태의 eval 모델이다. 대형 데이터는 DataLoader와
    배치별 validation으로 확장한다. 여기에서는 validation 전체를 한 번에 평가한다.
    """
    if steps < 1:
        raise ValueError("steps는 1 이상이어야 합니다.")
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("학습 가능한 파라미터가 없습니다.")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size는 양수 또는 None이어야 합니다.")
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed)
    history, best_loss, best_state = [], float("inf"), None
    for step in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if batch_size is None:
            selected = (train_images, prompt_ids, answer_ids)
        else:
            indices = torch.randperm(len(prompt_ids), generator=generator)[:batch_size]
            images = train_images[indices.to(train_images.device)] if isinstance(train_images, Tensor) else [train_images[int(i)] for i in indices]
            selected = (images, prompt_ids[indices.to(prompt_ids.device)], answer_ids[indices.to(answer_ids.device)])
        output = model(*selected)
        if not torch.isfinite(output["loss"]):
            raise RuntimeError("학습 loss가 유한하지 않습니다.")
        output["loss"].backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            batch = validation if validation is not None else (train_images, prompt_ids, answer_ids)
            score = float(model(*batch)["loss"])
        history.append({"step": step + 1, "train_loss": float(output["loss"].detach()), "val_loss": score})
        if score < best_loss:
            best_loss = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    if checkpoint:
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best_state, "best_val_loss": best_loss, "history": history,
                    "metadata": {} if metadata is None else metadata}, path)
    return model, history



def demo_metadata(tokenizer, connector="mlp", mode="bridge"):
    """tiny 데모를 자동 재구성하는 데 필요한 구조 및 어휘 순서를 보존한다."""
    return {"format": "tiny_vlm_bridge_v1", "connector": connector, "mode": mode,
            "tokenizer_words": tokenizer.tokens[4:],
            "architecture": {"vision_dim": 24, "patch_size": 8, "lm_dim": 32,
                             "lm_depth": 2, "lm_heads": 4, "max_length": 256}}


def load_demo_checkpoint(path, device="cpu"):
    """CLI 데모 checkpoint 하나로 구조+어휘+가중치를 복원한다."""
    state = torch.load(path, map_location=device, weights_only=True)
    meta = state.get("metadata", {})
    if meta.get("format") != "tiny_vlm_bridge_v1":
        raise ValueError("자동 복원용 tiny demo metadata가 없습니다. load_bridge_checkpoint를 사용하세요.")
    tokenizer = SimpleTokenizer(meta["tokenizer_words"])
    expected = demo_metadata(tokenizer, meta["connector"], meta["mode"])
    if meta.get("architecture") != expected["architecture"]:
        raise ValueError("이 loader의 tiny 구조와 checkpoint 구조가 다릅니다.")
    model = make_demo_model(tokenizer, meta["connector"], meta["mode"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), tokenizer, state

def load_bridge_checkpoint(model, path, device="cpu"):
    """동일한 구조/모드/토크나이저로 생성한 모델에 안전한 tensor checkpoint를 복원한다."""
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--pretrain-steps", type=int, default=150)
    parser.add_argument("--connector", choices=("linear", "mlp", "query", "merge"), default="mlp")
    parser.add_argument("--mode", choices=("bridge", "full", "lora"), default="bridge")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default="outputs/bridge.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    tokenizer = SimpleTokenizer()
    # 사전학습 전에 동결하지 않도록 일단 full 구조로 생성한다.
    model = make_demo_model(tokenizer, args.connector, "full").to(args.device)
    n_prefix = 1 if args.connector == "merge" else 4
    pretrain_loss = pretrain_toy_lm(model.lm, tokenizer, steps=args.pretrain_steps,
                                  visual_tokens=n_prefix, device=args.device)
    model.set_train_mode(args.mode)
    train_x, train_captions = color_batch(32, seed=11, device=args.device)
    val_x, val_captions = color_batch(16, seed=22, device=args.device)
    train_p = tokenizer(["what color ?"] * len(train_x), bos=True).to(args.device)
    val_p = tokenizer(["what color ?"] * len(val_x), bos=True).to(args.device)
    train_a = tokenizer(train_captions, eos=True).to(args.device)
    val_a = tokenizer(val_captions, eos=True).to(args.device)
    model, history = train_bridge(model, train_x, train_p, train_a, steps=args.steps,
                                  validation=(val_x, val_p, val_a), checkpoint=args.checkpoint,
                                  metadata=demo_metadata(tokenizer, args.connector, args.mode))
    generated = model.generate(val_x, val_p, eos_id=tokenizer.eos_id, max_new_tokens=3)
    predictions = [tokenizer.decode(row) for row in generated]
    accuracy = sum(p == y for p, y in zip(predictions, val_captions)) / len(val_captions)
    # 구조와 어휘 순서도 checkpoint에서 읽으므로 다른 세션에서도 동일하게 복원한다.
    reloaded, restored_tokenizer, _ = load_demo_checkpoint(args.checkpoint, args.device)
    assert restored_tokenizer.tokens == tokenizer.tokens
    with torch.no_grad():
        equal = torch.allclose(model(val_x, val_p, val_a)["logits"], reloaded(val_x, val_p, val_a)["logits"])
    print(f"LM toy pretrain loss={pretrain_loss:.4f}")
    print(f"bridge train loss {history[0]['train_loss']:.4f} -> {history[-1]['train_loss']:.4f}")
    print(f"validation exact-match={accuracy:.1%}; reload logits equal={equal}")
    print("sample:", list(zip(val_captions[:4], predictions[:4])))
    print("주의: toy 색상 정답 생성 검증이며 원 Qwen2.5-VL 성능 검증이 아닙니다.")


if __name__ == "__main__":
    main()
