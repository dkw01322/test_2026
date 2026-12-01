"""InternVL형 토큰 압축 연결부와 고정 causal LM을 실제로 함께 학습하는 예제.

실행: python -m examples.internvl_language --steps 120
외부 가중치는 다운로드하지 않는다. tiny LM을 먼저 색상 문답으로 준비한 뒤 고정한다.
이 예제는 InternVL3.5 원 모델/원 학습 레시피를 재현하지 않는다.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
from torch import nn

from src.internvl_connector import TiledBridge
from src.vlm_bridge import (SimpleTokenizer, TinyCausalLM, VLMBridge, color_batch,
                            pretrain_toy_lm, train_bridge, load_bridge_checkpoint)


class InternLanguageModel(VLMBridge):
    """list[타일T_i,3,H,W]를 받으며 기존 VLMBridge의 packing/loss/generate를 재사용."""
    def __init__(self, lm, pad_id=0):
        bridge = TiledBridge(language_dim=lm.dim)
        super().__init__(nn.Identity(), bridge, lm, pad_id=pad_id, mode="bridge")
        self.connector.backbone.requires_grad_(False).eval()

    def set_train_mode(self, mode):
        if mode != "bridge":
            raise ValueError("이 예제의 Intern 연결부는 bridge 모드만 지원합니다.")
        super().set_train_mode(mode)
        self.connector.backbone.requires_grad_(False).eval()

    def visual_tokens(self, images):
        # TiledBridge 내부에서 backbone만 no_grad. connector는 미분 그래프에 남아 있다.
        return self.connector(images, factor=2)


def run_demo(steps=120, pretrain_steps=150, checkpoint="artifacts/internvl_language.pt"):
    torch.manual_seed(7)
    tokenizer = SimpleTokenizer()
    lm = TinyCausalLM(len(tokenizer), dim=32)
    pretrain_loss = pretrain_toy_lm(lm, tokenizer, steps=pretrain_steps, visual_tokens=4)
    model = InternLanguageModel(lm, tokenizer.pad_id)
    train_x, train_names = color_batch(24, seed=111, size=16)
    val_x, val_names = color_batch(12, seed=222, size=16)
    # 한 이미지당 1~2 타일: 두 번째 타일은 같은 이미지의 작은 변형이라는 toy 설정.
    train_tiles = [x[None].repeat(1 + i % 2, 1, 1, 1) for i, x in enumerate(train_x)]
    val_tiles = [x[None].repeat(1 + i % 2, 1, 1, 1) for i, x in enumerate(val_x)]
    train_prompt = tokenizer(["what color ?"] * len(train_x), bos=True)
    val_prompt = tokenizer(["what color ?"] * len(val_x), bos=True)
    train_answer = tokenizer(train_names, eos=True)
    val_answer = tokenizer(val_names, eos=True)
    model, history = train_bridge(model, train_tiles, train_prompt, train_answer,
                                  steps=steps, checkpoint=checkpoint,
                                  validation=(val_tiles, val_prompt, val_answer))
    reloaded = InternLanguageModel(TinyCausalLM(len(tokenizer), dim=32), tokenizer.pad_id)
    load_bridge_checkpoint(reloaded, checkpoint)
    generated = reloaded.generate(val_tiles, val_prompt, eos_id=tokenizer.eos_id, max_new_tokens=3)
    decoded = [tokenizer.decode(ids) for ids in generated]
    accuracy = sum(x == y for x, y in zip(decoded, val_names)) / len(decoded)
    with torch.no_grad():
        equal = torch.allclose(model(val_tiles, val_prompt, val_answer)["logits"],
                               reloaded(val_tiles, val_prompt, val_answer)["logits"])
    print(f"LM preparation loss={pretrain_loss:.4f}")
    print(f"Intern connector loss {history[0]['train_loss']:.4f} -> {history[-1]['train_loss']:.4f}")
    print(f"reloaded answer accuracy={accuracy:.3f}; reload logits equal={equal}")
    print(list(zip(val_names[:4], decoded[:4])))
    return reloaded, history, accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--pretrain-steps", type=int, default=150)
    parser.add_argument("--checkpoint", default="artifacts/internvl_language.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    run_demo(args.steps, args.pretrain_steps, args.checkpoint)


if __name__ == "__main__":
    main()
