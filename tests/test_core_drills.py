"""정답 함수의 동작과 의도적으로 심은 오류의 검출을 각각 확인한다."""
import tempfile
import unittest
from pathlib import Path
import torch
from src.vit import TinyViT
from practice import core_drills as d


class CoreDrillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_fixed_cases(self):
        for name in d.CASES:
            with self.subTest(name=name):
                self.assertEqual(d.run_case(name, "fixed")["status"], "PASS")

    def test_every_broken_case_is_detected(self):
        for name in d.CASES:
            with self.subTest(name=name):
                with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                    d.run_case(name, "broken")

    def test_iou_empty_degenerate_and_partial(self):
        a = torch.tensor([[0., 0., 2., 2.], [1., 1., 1., 1.]])
        b = torch.tensor([[1., 1., 3., 3.], [4., 4., 5., 5.]])
        torch.testing.assert_close(d.pairwise_iou(a, b), torch.tensor([[1/7, 0.], [0., 0.]]))
        self.assertEqual(d.pairwise_iou(torch.empty(0, 4), b).shape, (0, 2))

    def test_paired_flip_twice(self):
        x = torch.arange(2*3*4*6).reshape(2, 3, 4, 6).float()
        boxes = [torch.tensor([[.2, .6, .1, .2]]), torch.empty(0, 4)]
        first_x, first_b = d.paired_horizontal_flip(x, boxes)
        self.assertAlmostEqual(float(first_b[0][0, 0]), .8, places=6)
        second_x, second_b = d.paired_horizontal_flip(first_x, first_b)
        torch.testing.assert_close(second_x, x)
        torch.testing.assert_close(second_b[0], boxes[0])
        self.assertAlmostEqual(float(boxes[0][0, 0]), .2, places=6)  # 원본을 변조하지 않음

    def test_patch_order_noncontiguous(self):
        x = torch.randn(2, 3, 6, 4).transpose(-1, -2)
        expected = torch.nn.functional.unfold(x, 2, stride=2).transpose(1, 2)
        torch.testing.assert_close(d.fix_vit_patch_order(x, 2), expected)

    def test_retrieval_rectangular_candidates(self):
        values, indices = d.clip_retrieval(torch.eye(3)[:2], torch.cat([torch.eye(3), -torch.eye(3)]), k=2)
        torch.testing.assert_close(indices[:, 0], torch.tensor([0, 1]))
        torch.testing.assert_close(values[:, 0], torch.ones(2))
        with self.assertRaises(ValueError):
            d.clip_retrieval(torch.eye(2), torch.eye(2), k=3)

    def test_vit_pooling_and_frozen_backbone(self):
        torch.manual_seed(3)
        model = TinyViT(dim=12, heads=3, depth=1)
        x = torch.rand(2, 3, 32, 32)
        torch.testing.assert_close(d.vit_pool_forward(model, x, "cls"), model(x))
        self.assertEqual(d.vit_pool_forward(model, x, "mean").shape, (2, 4))
        trainable = d.configure_vit_head_only(model)
        self.assertEqual(sum(p.numel() for p in trainable), sum(p.numel() for p in model.head.parameters()))
        d.vit_pool_forward(model, x, "mean").square().mean().backward()
        self.assertIsNotNone(model.head.weight.grad)
        self.assertIsNone(model.patch_embed.weight.grad)
        self.assertFalse(model.blocks.training)

    def test_multiclass_ignore_and_gradient(self):
        logits = torch.randn(1, 3, 2, 3, requires_grad=True)
        target = torch.tensor([[[0, 1, 255], [2, 1, 255]]])
        loss = d.multiclass_segmentation_loss(logits, target)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(logits.grad[:, :, :, 2], torch.zeros(1, 3, 2))
        empty_logits = torch.randn(1, 3, 2, 2, requires_grad=True)
        empty_loss = d.multiclass_segmentation_loss(empty_logits, torch.full((1, 2, 2), 255))
        empty_loss.backward()
        self.assertEqual(float(empty_loss), 0)
        torch.testing.assert_close(empty_logits.grad, torch.zeros_like(empty_logits))

    def test_multiclass_train_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            model, history = d.run_multiclass_demo(steps=2, checkpoint=Path(directory)/"best.pt")
            self.assertFalse(model.training)
            self.assertEqual(model(torch.rand(1, 3, 29, 35)).shape, (1, 3, 29, 35))
            saved = torch.load(Path(directory)/"best.pt", weights_only=True)
            self.assertEqual(saved["val_loss"], min(r["val_loss"] for r in history))


if __name__ == "__main__":
    unittest.main()
