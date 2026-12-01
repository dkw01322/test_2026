"""이미지 인코더와 언어모델을 제공받은 시험에서 연결부만 학습하는 범용 틀.

이 파일은 transformers를 설치하거나 가중치를 다운로드하지 않는다.
LM은 Hugging Face의 일반적인 causal-LM 호출 규약을 따른다. 실제 Qwen2.5-VL /
InternVL 전체 모델의 전용 processor·image-token 교체 경로를 대신하는 코드는 아니다.
제공받은 '비전 인코더 + 텍스트 causal LM'을 연결할 때 사용하는 별도 구성이다.
자체 작은 백본으로 학습까지 실행하려면 src.vlm_bridge를 참고한다.
"""
from __future__ import annotations

from typing import Callable
import torch
from torch import nn, Tensor


def default_features(output) -> Tensor:
    """제공된 백본이 Tensor 또는 last_hidden_state를 반환하는 흔한 경우.

    CNN의 BCHW 출력, CLS 제거, 다중 레이어 선택 등은 feature_extractor를 별도로
    넘겨 처리한다. 잘못된 축을 자동으로 추측하면 조용한 오류가 생기므로 금지한다.
    """
    features = output if isinstance(output, Tensor) else output.last_hidden_state
    if features.ndim != 3:
        raise ValueError("비전 특징은 [N,V,Dv]여야 합니다. CNN이면 축을 명시적으로 변환하세요.")
    return features


class ProvidedBackboneVLM(nn.Module):
    """학습 가능한 projector를 통해 visual prefix를 causal LM 입력에 연결.

    vision_encoder: Tensor 입력 또는 dict를 **kwargs로 입력받는 nn.Module
    language_model: get_input_embeddings() 및 forward(inputs_embeds, attention_mask,
                    position_ids, labels, use_cache, return_dict)를 지원하는 모델
    projector: [N,V,Dv] -> [N,V,Dlm]. 토큰 개수를 바꾸는 resampler는 백본 래퍼에 넣는다.
    feature_extractor: 원래 백본 출력을 [N,V,Dv]로 변환하는 함수

    labels는 text_ids와 같은 크기. prompt/pad 위치는 -100, answer/EOS만 실제 ID.
    LM 내부에서 causal shift를 수행하므로 여기서 labels를 한 칸 밀지 않는다.
    """
    def __init__(self, vision_encoder: nn.Module, language_model: nn.Module,
                 projector: nn.Module, feature_extractor: Callable = default_features,
                 freeze_vision: bool = True, freeze_lm: bool = True):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.language_model = language_model
        self.projector = projector
        self.feature_extractor = feature_extractor
        self.freeze_vision, self.freeze_lm = freeze_vision, freeze_lm
        # requires_grad와 train/eval은 다른 개념. 전자는 파라미터 업데이트, 후자는
        # Dropout/BatchNorm의 실행 동작을 제어하므로 둘 다 맞춘다.
        if freeze_vision:
            self.vision_encoder.requires_grad_(False)
        if freeze_lm:
            self.language_model.requires_grad_(False)
        self.train(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vision:
            self.vision_encoder.eval()
        if self.freeze_lm:
            self.language_model.eval()
        return self

    def encode_visual(self, vision_inputs) -> Tensor:
        # 동결된 비전 인코더 앞에는 학습할 모듈이 없으므로 이 경우 no_grad가 가능.
        # 반면 projector 뒤의 동결 LM에 no_grad를 쓰면 projector의 경사가 끊긴다.
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_vision):
            output = (self.vision_encoder(**vision_inputs) if isinstance(vision_inputs, dict)
                      else self.vision_encoder(vision_inputs))
            features = self.feature_extractor(output)
        param = next(self.projector.parameters(), None)
        if param is not None:
            features = features.to(device=param.device, dtype=param.dtype)
        return self.projector(features)

    def pack(self, visual: Tensor, text_ids: Tensor, text_valid: Tensor,
             labels: Tensor | None = None, visual_valid: Tensor | None = None) -> dict:
        """패딩을 제거한 [이미지 토큰, 텍스트]를 샘플마다 붙인 후 우측 패딩.

        단순 cat으로 이미지 패딩을 문장 중간에 끼워 넣는 실수를 피한다.
        결과의 labels는 prefix와 padding 모두 -100, attention_mask는 유효 위치 1.
        """
        if text_ids.ndim != 2 or text_ids.dtype != torch.long:
            raise ValueError("text_ids는 LongTensor[N,L]이어야 합니다.")
        if text_valid.shape != text_ids.shape or text_valid.dtype != torch.bool:
            raise ValueError("text_valid는 text_ids와 같은 크기의 bool이어야 합니다.")
        if visual.ndim != 3 or visual.shape[0] != text_ids.shape[0]:
            raise ValueError("visual은 [N,V,Dlm], 텍스트와 배치 크기가 같아야 합니다.")
        if visual_valid is None:
            visual_valid = torch.ones(visual.shape[:2], dtype=torch.bool, device=visual.device)
        if visual_valid.shape != visual.shape[:2] or visual_valid.dtype != torch.bool:
            raise ValueError("visual_valid는 bool[N,V]여야 합니다.")
        if labels is not None and (labels.shape != text_ids.shape or labels.dtype != torch.long):
            raise ValueError("labels는 text_ids와 같은 크기의 LongTensor여야 합니다.")
        if not text_valid.any(dim=1).all() or not visual_valid.any(dim=1).all():
            raise ValueError("각 샘플에 이미지 토큰과 텍스트 토큰이 하나 이상 필요합니다.")
        embedding = self.language_model.get_input_embeddings()
        # Embedding의 device를 기준으로 텍스트와 연결부 출력의 device/dtype을 맞춘다.
        weight = embedding.weight
        text_ids = text_ids.to(weight.device)
        text_valid = text_valid.to(weight.device)
        visual_valid = visual_valid.to(weight.device)
        visual = visual.to(device=weight.device, dtype=weight.dtype)
        text = embedding(text_ids)
        if visual.shape[-1] != text.shape[-1]:
            raise ValueError("projector 출력 차원과 LM embedding 차원이 다릅니다.")
        labels = None if labels is None else labels.to(weight.device)
        lengths = visual_valid.sum(1) + text_valid.sum(1)
        batch, max_len, dim = visual.shape[0], int(lengths.max()), text.shape[-1]
        packed = text.new_zeros(batch, max_len, dim)
        mask = torch.zeros(batch, max_len, dtype=torch.long, device=weight.device)
        packed_labels = (torch.full((batch, max_len), -100, dtype=torch.long,
                                    device=weight.device) if labels is not None else None)
        for i in range(batch):
            v = visual[i, visual_valid[i]]
            t = text[i, text_valid[i]]
            sequence = torch.cat((v, t), dim=0)
            packed[i, :len(sequence)] = sequence  # CopySlices를 통해 projector의 경사 유지
            mask[i, :len(sequence)] = 1
            if labels is not None:
                selected = labels[i, text_valid[i]]
                if not (selected != -100).any():
                    raise ValueError("학습 샘플마다 answer/EOS 정답 토큰이 필요합니다.")
                packed_labels[i, len(v):len(sequence)] = selected
        position_ids = (mask.cumsum(-1) - 1).clamp_min(0)
        return {"inputs_embeds": packed, "attention_mask": mask,
                "position_ids": position_ids, "labels": packed_labels}

    def forward(self, vision_inputs, text_ids: Tensor, text_valid: Tensor,
                labels: Tensor | None = None, visual_valid: Tensor | None = None):
        visual = self.encode_visual(vision_inputs)
        arguments = self.pack(visual, text_ids, text_valid, labels, visual_valid)
        # frozen LM도 autograd 그래프에 포함해야 loss -> projector 경사가 흐른다.
        return self.language_model(**arguments, use_cache=False, return_dict=True)

    @torch.no_grad()
    def generate(self, vision_inputs, prompt_ids: Tensor, prompt_valid: Tensor,
                 eos_id: int, max_new_tokens: int = 16,
                 visual_valid: Tensor | None = None) -> list[list[int]]:
        """캐시 없는 greedy decoding. 반환은 새로 생성한 ID만, EOS는 포함.

        시험에서는 단순성과 정확성을 우선한다. 실제 대형 모델은 KV cache를 쓰는
        모델별 generate 경로가 훨씬 빠르다. 생성 시 정답 answer는 절대 입력하지 않는다.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens는 0 이상이어야 합니다.")
        self.eval()
        visual = self.encode_visual(vision_inputs)
        texts = [row[valid].tolist() for row, valid in zip(prompt_ids, prompt_valid)]
        generated = [[] for _ in texts]
        finished = [False for _ in texts]
        for _ in range(max_new_tokens):
            width = max(map(len, texts))
            ids = prompt_ids.new_zeros((len(texts), width))
            mask = torch.zeros_like(ids, dtype=torch.bool)
            for i, tokens in enumerate(texts):
                ids[i, :len(tokens)] = torch.tensor(tokens, device=ids.device)
                mask[i, :len(tokens)] = True
            args = self.pack(visual, ids, mask, None, visual_valid)
            out = self.language_model(**args, use_cache=False, return_dict=True)
            last = args["attention_mask"].sum(1) - 1
            next_ids = out.logits[torch.arange(len(texts), device=last.device), last].argmax(-1)
            for i, value in enumerate(next_ids.tolist()):
                if not finished[i]:
                    texts[i].append(value)
                    generated[i].append(value)
                    finished[i] = value == eos_id
            if all(finished):
                break
        return generated


def train_connector_step(model: ProvidedBackboneVLM, optimizer, batch: dict) -> float:
    """batch 키는 forward 인자와 일치. optimizer는 학습 가능한 파라미터만 받는다."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    outputs = model(**batch)
    if outputs.loss is None or not torch.isfinite(outputs.loss):
        raise RuntimeError("유한한 loss가 필요합니다. labels/정답 토큰/mask를 확인하세요.")
    outputs.loss.backward()
    optimizer.step()
    return float(outputs.loss.detach())
