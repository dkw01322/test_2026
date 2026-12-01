"""타일 순서, 마스킹, 동결, 행동 정규화/역변환, 실제 학습/복원을 확인한다."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

from src.internvl_connector import (
    choose_tile_grid, dynamic_tiles, spatial_to_channels, pad_token_sequences, masked_mean,
    InternVLConnector, IllustrativeRouter, TiledBridge, make_alignment_data,
    train_demo, load_bridge, predict_color,
)
from src.vla_head import (
    ActionNormalizer, masked_action_mse, quantize_actions, dequantize_actions,
    masked_action_ce, ActionPolicy, make_action_data, policy_loss, train_policy,
    load_policy, predict_actions,
)


class InternVLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_dynamic_tiles_order_and_thumbnail(self):
        data = np.zeros((32, 64, 3), dtype=np.uint8)
        data[:, :32, 0] = 255
        data[:, 32:, 2] = 255
        tiles, grid = dynamic_tiles(Image.fromarray(data), 32, 2, True)
        self.assertEqual(grid, (2, 1))
        self.assertEqual(tiles.shape, (3, 3, 32, 32))
        torch.testing.assert_close(tiles[0].mean((1, 2)), torch.tensor([1., 0., 0.]))
        torch.testing.assert_close(tiles[1].mean((1, 2)), torch.tensor([0., 0., 1.]))
        self.assertGreater(float(tiles[2, 0].mean()), 0.4)
        self.assertGreater(float(tiles[2, 2].mean()), 0.4)

    def test_grid_bounds_and_portrait(self):
        self.assertEqual(choose_tile_grid(32, 64, 32, 2), (1, 2))
        for w, h in ((100, 100), (400, 100), (31, 97)):
            cols, rows = choose_tile_grid(w, h, 32, 6)
            self.assertLessEqual(cols * rows, 6)
        with self.assertRaises(ValueError):
            choose_tile_grid(0, 32)

    def test_spatial_compression_values(self):
        x = torch.arange(16.).reshape(1, 4, 4, 1)
        y = spatial_to_channels(x, 2)
        torch.testing.assert_close(y[0, 0, 0], torch.tensor([0., 1., 4., 5.]))
        torch.testing.assert_close(y[0, 1, 1], torch.tensor([10., 11., 14., 15.]))
        self.assertEqual(spatial_to_channels(x, 4).shape, (1, 1, 1, 16))
        with self.assertRaises(ValueError):
            spatial_to_channels(torch.zeros(1, 3, 4, 1), 2)

    def test_padding_mean_ignores_nan(self):
        tokens, valid = pad_token_sequences([torch.ones(2, 3), torch.full((4, 3), 2.)])
        tokens = torch.where(valid[..., None], tokens, torch.nan)
        expected = torch.tensor([[1., 1., 1.], [2., 2., 2.]])
        torch.testing.assert_close(masked_mean(tokens, valid), expected)
        self.assertEqual(valid.sum(1).tolist(), [2, 4])

    def test_router_and_variable_routes(self):
        model = TiledBridge()
        tiles = [torch.rand(2, 3, 32, 32), torch.rand(1, 3, 32, 32)]
        tokens, valid = model(tiles, route_labels=[torch.tensor([1, 0]), torch.tensor([0])])
        self.assertEqual(tokens.shape, (2, 20, 16))
        self.assertEqual(valid.sum(1).tolist(), [20, 4])
        router = IllustrativeRouter()
        logits = router(torch.randn(3, 8, 8, 8))
        self.assertEqual(logits.shape, (3, 2))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0])).backward()
        self.assertIsNotNone(router.net[1].weight.grad)

    def test_freeze_and_connector_gradient(self):
        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 8, 4, 4)
                self.drop = nn.Dropout(0.5)
            def forward(self, x):
                return self.drop(self.conv(x)).permute(0, 2, 3, 1)
        model = TiledBridge(Backbone()).train()
        out, valid = model([torch.rand(1, 3, 32, 32)])
        masked_mean(out, valid).square().sum().backward()
        self.assertFalse(model.backbone.training)
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.connector.parameters()))

    def test_alignment_learning_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bridge.pt"
            model, history = train_demo(epochs=5, checkpoint=path, verbose=False)
            loaded, text = load_bridge(path)
            xs, labels = make_alignment_data(8, 44)
            self.assertFalse(model.training)
            self.assertLess(history[-1]["val_loss"], history[0]["val_loss"])
            torch.testing.assert_close(predict_color(model, xs, text), predict_color(loaded, xs, text))
            self.assertGreaterEqual(float(predict_color(loaded, xs, text).eq(labels).float().mean()), 0.75)


class VLATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_normalizer_mask_constant_and_roundtrip(self):
        actions = torch.tensor([[[1., 7.], [3., 7.], [float("nan"), float("nan")]]])
        valid = torch.tensor([[True, True, False]])
        norm = ActionNormalizer(2).fit(actions, valid)
        torch.testing.assert_close(norm.center, torch.tensor([2., 7.]))
        torch.testing.assert_close(norm.normalize(actions)[0, :2], torch.tensor([[-1., 0.], [1., 0.]]))
        decoded = norm.denormalize(norm.normalize(actions))
        torch.testing.assert_close(decoded[0, :2], actions[0, :2])
        self.assertEqual(float(norm.denormalize(torch.tensor([0., 99.]))[1]), 7.)

    def test_normalizer_does_not_refit_on_eval(self):
        norm = ActionNormalizer(1).fit(torch.tensor([[[0.], [2.]]]), torch.ones(1, 2, dtype=torch.bool))
        original_center = norm.center.clone()
        self.assertEqual(float(norm.normalize(torch.tensor([10.]))), 9.)
        torch.testing.assert_close(norm.center, original_center)

    def test_masked_mse_nan_and_empty_gradient(self):
        pred = torch.tensor([[[1., 2.], [3., 4.]]], requires_grad=True)
        target = torch.tensor([[[0., 0.], [float("nan"), float("nan")]]])
        loss = masked_action_mse(pred, target, torch.tensor([[True, False]]))
        self.assertEqual(float(loss), 2.5)
        loss.backward()
        torch.testing.assert_close(pred.grad[0, 1], torch.zeros(2))
        pred2 = torch.randn(1, 2, 3, requires_grad=True)
        zero = masked_action_mse(pred2, torch.full_like(pred2, torch.nan), torch.zeros(1, 2, dtype=torch.bool))
        zero.backward()
        self.assertEqual(float(zero), 0.)
        self.assertTrue(torch.isfinite(pred2.grad).all())

    def test_quantization_endpoints_and_error_bound(self):
        values = torch.linspace(-1, 1, 101)
        ids = quantize_actions(values, 8)
        self.assertEqual(ids[0].item(), 0)
        self.assertEqual(ids[-1].item(), 7)
        self.assertLessEqual(float((values - dequantize_actions(ids, 8)).abs().max()), 1 / 8 + 1e-6)

    def test_discrete_mask_and_empty(self):
        logits = torch.randn(2, 3, 2, 8, requires_grad=True)
        targets = torch.zeros(2, 3, 2, dtype=torch.long)
        targets[:, 2] = -100
        valid = torch.tensor([[True, True, False], [True, True, False]])
        loss = masked_action_ce(logits, targets, valid)
        loss.backward()
        self.assertEqual(float(logits.grad[:, 2].abs().sum()), 0.)
        zero = masked_action_ce(logits, targets, torch.zeros_like(valid))
        self.assertEqual(float(zero), 0.)

    def test_policy_shapes_freeze_and_gradient(self):
        batch = make_action_data(5)
        norm = ActionNormalizer(3).fit(batch[2], batch[3])
        for mode in ("continuous", "discrete"):
            policy = ActionPolicy(mode=mode, bins=8).train()
            result = policy(batch[0], batch[1])
            self.assertEqual(result.shape, (5, 4, 3, 8) if mode == "discrete" else (5, 4, 3))
            policy_loss(policy, norm, batch).backward()
            self.assertIsNotNone(policy.head[0].weight.grad)
            self.assertTrue(all(p.grad is None for p in policy.language.parameters()))
            self.assertFalse(policy.language.training)

    def test_train_and_checkpoint_both_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = make_action_data(4, 313)
            for mode in ("continuous", "discrete"):
                path = Path(tmp) / f"{mode}.pt"
                model, norm, history = train_policy(epochs=3, mode=mode, checkpoint=path, verbose=False)
                loaded, loaded_norm = load_policy(path)
                self.assertFalse(model.training)
                self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
                torch.testing.assert_close(predict_actions(model, norm, batch[0], batch[1]),
                                           predict_actions(loaded, loaded_norm, batch[0], batch[1]))


class InternLanguageIntegrationTests(unittest.TestCase):
    def test_intern_tokens_train_through_frozen_lm(self):
        from examples.internvl_language import InternLanguageModel
        from src.vlm_bridge import SimpleTokenizer, TinyCausalLM
        tokenizer = SimpleTokenizer()
        model = InternLanguageModel(TinyCausalLM(len(tokenizer), dim=32), tokenizer.pad_id)
        tiles = [torch.rand(1, 3, 16, 16), torch.rand(2, 3, 16, 16)]
        prompt = tokenizer(["what color ?", "what color ?"], bos=True)
        answer = tokenizer(["red", "blue"], eos=True)
        output = model(tiles, prompt, answer)
        output["loss"].backward()
        self.assertTrue(torch.isfinite(output["loss"]))
        self.assertTrue(all(p.grad is None for p in model.lm.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in model.connector.connector.parameters()))
        # prefix/prompt/padding은 무시하고 색상/EOS 두 토큰씩만 loss에 사용한다.
        self.assertEqual(int((output["labels"] != -100).sum()), 4)


if __name__ == "__main__":
    unittest.main()
