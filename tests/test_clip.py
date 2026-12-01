"""CLIP의 데이터 계약, 대조 목적함수, 저장/복원 경로를 검증한다."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.clip_scratch import (
    Tokenizer, ContrastiveModel, prepare_images, contrastive_loss, caption_group_ids,
    build_classifier, predict, train_model, load_checkpoint, make_shape_data,
)


class ClipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_tokenizer_padding_unknown_and_truncation(self):
        tok = Tokenizer(["a red circle", "a blue square"], max_length=5)
        ids = tok(["a red circle extra words", "unknown", ""])
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(tuple(ids.shape), (3, 5))
        self.assertEqual(ids[0, -1], tok.EOS)
        self.assertEqual(ids[1, 1], tok.UNK)
        self.assertEqual(ids[2].tolist(), [tok.BOS, tok.EOS, tok.PAD, tok.PAD, tok.PAD])
        self.assertEqual(tuple(tok([]).shape), (0, 5))
        self.assertTrue(torch.equal(Tokenizer.from_state_dict(tok.state_dict())(["a red circle"]), tok(["a red circle"])))
        with self.assertRaises(TypeError):
            tok("a red circle")

    def test_image_layout_range_contract(self):
        arr = np.zeros((2, 16, 20, 3), dtype=np.uint8)
        arr[..., 0] = 255
        x = prepare_images(arr)
        self.assertEqual(tuple(x.shape), (2, 3, 16, 20))
        self.assertEqual(x[:, 0].mean(), 1)
        self.assertTrue(torch.equal(x, prepare_images(x)))
        self.assertTrue(torch.equal(x, prepare_images(torch.as_tensor(arr).float() / 255, layout="NHWC")))
        with self.assertRaises(ValueError):
            prepare_images(torch.full((2, 3, 16, 16), 255.0))
        with self.assertRaises(ValueError):
            prepare_images(torch.zeros(2, 16, 16, 3))

    def test_padding_invariance_normalization_and_gradients(self):
        torch.manual_seed(7)
        tok = Tokenizer(["a red circle", "a blue square"])
        model = ContrastiveModel(len(tok), embed_dim=12)
        ids = tok(["a red circle", "a blue square"])
        extra_pad = F.pad(ids, (0, 4), value=tok.PAD)
        torch.testing.assert_close(model.encode_text(ids), model.encode_text(extra_pad))
        images = torch.rand(2, 3, 16, 16)
        image_features, text_features = model.encode_image(images), model.encode_text(ids)
        torch.testing.assert_close(image_features.norm(dim=1), torch.ones(2))
        torch.testing.assert_close(text_features.norm(dim=1), torch.ones(2))
        logits = model(images, ids)
        torch.testing.assert_close(logits, model.logit_scale.exp() * image_features @ text_features.T)
        contrastive_loss(logits).backward()
        self.assertGreater(model.image_encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.token_embedding.weight.grad.abs().sum().item(), 0)
        self.assertEqual(model.token_embedding.weight.grad[tok.PAD].abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(model.logit_scale.grad))

    def test_symmetric_loss_joint_permutation_and_positive_groups(self):
        logits = torch.tensor([[4., 3., -2.], [3., 4., -2.], [-2., -2., 4.]], requires_grad=True)
        groups = torch.tensor([0, 0, 1])
        perm = torch.tensor([2, 0, 1])
        torch.testing.assert_close(contrastive_loss(logits), contrastive_loss(logits[perm][:, perm]))
        torch.testing.assert_close(contrastive_loss(logits, groups), contrastive_loss(logits[perm][:, perm], groups[perm]))
        positive = groups[:, None].eq(groups[None, :]).float()
        targets = positive / positive.sum(1, keepdim=True)
        expected = -(targets * logits.log_softmax(1)).sum(1).mean()
        torch.testing.assert_close(contrastive_loss(logits, groups), expected)  # 대칭 logits
        unique = torch.arange(3)
        torch.testing.assert_close(contrastive_loss(logits, unique), contrastive_loss(logits))
        contrastive_loss(logits, groups).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(caption_group_ids(["A red circle", "a RED circle", "blue square"]).tolist(), [0, 0, 1])

    def test_classifier_shape_templates_and_mode_restore(self):
        tok = Tokenizer(["a red circle", "a blue square"])
        model = ContrastiveModel(len(tok), embed_dim=12)
        model.train()
        classifier = build_classifier(model, tok, ["red circle", "blue square"])
        self.assertTrue(model.training)
        self.assertEqual(tuple(classifier.shape), (12, 2))
        torch.testing.assert_close(classifier.norm(dim=0), torch.ones(2))
        repeated = build_classifier(model, tok, ["red circle", "blue square"], templates=("a {}", "a {}"))
        torch.testing.assert_close(repeated, classifier)
        x, _, _ = make_shape_data(1, size=16, categories=["red circle", "blue square"])
        pred, scores = predict(model, x, classifier)
        self.assertEqual(tuple(scores.shape), (2, 2))
        self.assertEqual(tuple(pred.shape), (2,))
        self.assertTrue(model.training)

    def test_train_return_eval_best_reload_and_data_split(self):
        categories = ["red circle", "blue square"]
        x, captions, _ = make_shape_data(4, seed=1, size=16, categories=categories)
        val_x, val_caps, _ = make_shape_data(2, seed=2, size=16, categories=categories)
        tok = Tokenizer(captions)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.pt"
            model = train_model(x, captions, tok, validation_data=(val_x, val_caps), epochs=3,
                                batch_size=4, checkpoint=path, embed_dim=8, verbose=False)
            self.assertFalse(model.training)
            self.assertEqual(len(model.history), 3)
            self.assertTrue(path.is_file())
            restored, restored_tok = load_checkpoint(path)
            self.assertFalse(restored.training)
            torch.testing.assert_close(model(prepare_images(val_x), tok(val_caps)),
                                       restored(prepare_images(val_x), restored_tok(val_caps)))
            # 필수 세 인자만으로도 호출할 수 있다. 저장 여부/시간만 변경한다.
            auto = train_model(x, captions, tok, epochs=1, checkpoint=None, verbose=False)
            self.assertFalse(auto.training)

    def test_synthetic_split_is_different_and_all_shapes_exist(self):
        a, caps, labels = make_shape_data(1, seed=1, size=16)
        b, _, _ = make_shape_data(1, seed=2, size=16)
        self.assertEqual(a.shape, (16, 16, 16, 3))
        self.assertEqual(len(set(caps)), 16)
        self.assertEqual(len(set(labels.tolist())), 16)
        self.assertFalse(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
