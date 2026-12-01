"""VLM 연결부의 차원뿐 아니라 손실/동결/패딩/학습 동작을 검증한다."""
import tempfile
import json
import unittest
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from src.vlm_bridge import (SimpleTokenizer, LoRALinear, TinyCausalLM, TokenProjector,
    QueryResampler, SpatialMergeProjector, causal_answer_loss, make_demo_model,
    color_batch, pretrain_toy_lm, train_bridge, load_bridge_checkpoint, load_image_text_json, demo_metadata, load_demo_checkpoint)


class TestVLMBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.tok = SimpleTokenizer()

    def test_tokenizer_dtype_padding_and_eos_truncation(self):
        ids = self.tok(["red", "what color red"], bos=True, eos=True, max_length=4)
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(ids.shape, (2, 4))
        self.assertEqual(ids[0, -1].item(), 0)
        self.assertEqual(ids[1, -1].item(), 2)
        self.assertEqual(self.tok.decode(ids[0]), "red")

    def test_answer_only_labels_and_single_shift(self):
        model = make_demo_model(self.tok)
        visual = torch.randn(2, 3, 32)
        mask = torch.tensor([[1,1,0],[1,1,1]], dtype=torch.bool)
        prompt = self.tok(["what", "what color"], bos=True)
        answers = self.tok(["red", "blue"], eos=True)
        packed, valid, labels = model.pack(visual, mask, prompt, answers)
        self.assertEqual(valid.sum(1).tolist(), [6, 8])
        self.assertTrue((labels[0, :4] == -100).all())
        self.assertTrue(torch.equal(labels[0, 4:6], answers[0]))
        self.assertTrue((labels[0, 6:] == -100).all())
        logits = torch.randn(2, 8, len(self.tok), requires_grad=True)
        expected = F.cross_entropy(logits[:, :-1].reshape(-1, len(self.tok)), labels[:, 1:].reshape(-1), ignore_index=-100)
        self.assertTrue(torch.allclose(causal_answer_loss(logits, labels), expected))
        causal_answer_loss(logits, labels).backward()
        # 마지막 위치 logit은 다음 token target이 없으므로 사용하지 않는다.
        self.assertTrue(torch.equal(logits.grad[:, -1], torch.zeros_like(logits.grad[:, -1])))

    def test_frozen_lm_still_passes_gradient_to_connector(self):
        model = make_demo_model(self.tok, mode="bridge").train()
        x, captions = color_batch(4)
        out = model(x, self.tok(["what color ?"] * 4, bos=True), self.tok(captions, eos=True))
        out["loss"].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.connector.parameters()))
        self.assertTrue(all(p.grad is None for p in model.lm.parameters()))
        self.assertTrue(all(p.grad is None for p in model.vision.parameters()))
        self.assertFalse(model.lm.training)
        self.assertFalse(model.vision.training)
        self.assertTrue(model.connector.training)

    def test_padding_invariance_and_causal_attention(self):
        lm = TinyCausalLM(len(self.tok)).eval()
        ids = self.tok(["red what color"], bos=True)
        x = lm.get_input_embeddings()(ids)
        valid = torch.ones(ids.shape, dtype=torch.bool)
        first = lm(inputs_embeds=x, attention_mask=valid)
        padded_x = torch.cat([x, torch.randn(1, 3, 32)], dim=1)
        padded_valid = F.pad(valid, (0,3), value=False)
        second = lm(inputs_embeds=padded_x, attention_mask=padded_valid)
        self.assertTrue(torch.allclose(first, second[:, :len(ids[0])], atol=2e-6))
        changed = x.clone()
        changed[:, -1] += 10
        third = lm(inputs_embeds=changed, attention_mask=valid)
        self.assertTrue(torch.allclose(first[:, :-1], third[:, :-1], atol=2e-6))

    def test_lora_zero_initial_update_and_trainable_gradients(self):
        base = nn.Linear(5, 7)
        x = torch.randn(3, 5)
        expected = base(x).detach()
        layer = LoRALinear(base, rank=2)
        self.assertTrue(torch.equal(layer(x), expected))
        layer(x).square().mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(layer.B.grad.abs().sum().item(), 0)
        # B=0 초기에는 A의 gradient=0이 정상. 둘 다 nonzero를 요구하면 잘못된 검사다.
        self.assertEqual(layer.A.grad.abs().sum().item(), 0)
        model = make_demo_model(self.tok, mode="lora")
        x, captions = color_batch(4)
        model(x, self.tok(["what color ?"]*4, bos=True), self.tok(captions, eos=True))["loss"].backward()
        self.assertTrue(any(".B" in name and p.grad is not None and p.grad.abs().sum() > 0
                            for name,p in model.lm.named_parameters()))
        self.assertFalse(model.lm.embedding.weight.requires_grad)

    def test_spatial_group_order_and_odd_grid(self):
        grid = torch.arange(16.).reshape(4,4,1)
        actual = SpatialMergeProjector.group_2x2(grid)
        expected = torch.tensor([[0.,1.,4.,5.],[2.,3.,6.,7.],[8.,9.,12.,13.],[10.,11.,14.,15.]])
        self.assertTrue(torch.equal(actual, expected))
        odd = SpatialMergeProjector.group_2x2(torch.arange(9.).reshape(3,3,1))
        self.assertTrue(torch.equal(odd[-1], torch.tensor([8.,0.,0.,0.])))

    def test_query_resampler_ignores_invalid_tokens(self):
        layer = QueryResampler(8, 16, queries=3).eval()
        x = torch.randn(2,5,8)
        valid = torch.tensor([[1,1,0,0,0],[1,1,1,1,1]], dtype=torch.bool)
        original, mask = layer(x, valid)
        x[0,2:] = torch.randn_like(x[0,2:]) * 100
        changed, _ = layer(x, valid)
        self.assertTrue(torch.allclose(original, changed, atol=1e-6))
        self.assertEqual(original.shape, (2,3,16))
        self.assertTrue(mask.all())

    def test_dynamic_resolution_and_all_connector_variants(self):
        images = [torch.rand(3,16,16), torch.rand(3,23,17)]
        prompt = self.tok(["what color ?", "what color ?"], bos=True)
        answer = self.tok(["red", "green"], eos=True)
        for kind in ["linear", "mlp", "query", "merge"]:
            model = make_demo_model(self.tok, kind)
            result = model(images,prompt,answer)
            self.assertTrue(torch.isfinite(result["loss"]))
            result["loss"].backward()
            self.assertTrue(any(p.grad is not None for p in model.connector.parameters()))

    def test_real_image_json_loader(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            Image.new("RGB", (17, 13), color=(255, 0, 0)).save(path/"red.png")
            (path/"data.json").write_text(json.dumps([{"image":"red.png", "prompt":"what color ?", "answer":"red"}]))
            images, prompts, answers = load_image_text_json(path/"data.json", self.tok)
            self.assertEqual(images[0].shape, (3, 13, 17))
            self.assertEqual(images[0].dtype, torch.float32)
            self.assertEqual(float(images[0][0].mean()), 1.0)
            self.assertEqual(prompts[0,0].item(), self.tok.bos_id)
            self.assertEqual(answers[0,-1].item(), self.tok.eos_id)

    def test_demo_metadata_reconstructs_lora_and_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            for connector, mode in [("merge", "bridge"), ("query", "lora"), ("linear", "full")]:
                original = make_demo_model(self.tok, connector, mode).eval()
                path = Path(directory)/f"{connector}_{mode}.pt"
                torch.save({"model":original.state_dict(), "metadata":demo_metadata(self.tok,connector,mode)},path)
                restored, tokenizer, _ = load_demo_checkpoint(path)
                self.assertEqual(tokenizer.tokens, self.tok.tokens)
                self.assertEqual(restored.mode, mode)
                self.assertEqual(set(restored.state_dict()),set(original.state_dict()))
                for key, value in original.state_dict().items():
                    self.assertTrue(torch.equal(value,restored.state_dict()[key]))

    def test_toy_training_generation_and_checkpoint(self):
        model = make_demo_model(self.tok, mode="full")
        pretrain_toy_lm(model.lm, self.tok, steps=100)
        model.set_train_mode("bridge")
        train_x, train_y = color_batch(16, seed=17)
        val_x, val_y = color_batch(4, seed=29)
        p = self.tok(["what color ?"]*16, bos=True)
        vp = self.tok(["what color ?"]*4, bos=True)
        a, va = self.tok(train_y,eos=True), self.tok(val_y,eos=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"model.pt"
            model, history = train_bridge(model,train_x,p,a,steps=100,validation=(val_x,vp,va),checkpoint=path,batch_size=8,metadata=demo_metadata(self.tok))
            self.assertLess(history[-1]["train_loss"], history[0]["train_loss"] * .25)
            self.assertFalse(model.training)
            predictions = [self.tok.decode(ids) for ids in model.generate(val_x,vp,max_new_tokens=3)]
            self.assertEqual(predictions, val_y)
            restored, restored_tok, saved = load_demo_checkpoint(path)
            self.assertEqual(restored_tok.tokens, self.tok.tokens)
            self.assertEqual(saved["metadata"]["mode"], "bridge")
            with torch.no_grad():
                self.assertTrue(torch.equal(model(val_x,vp,va)["logits"],restored(val_x,vp,va)["logits"]))


if __name__ == "__main__":
    unittest.main()
