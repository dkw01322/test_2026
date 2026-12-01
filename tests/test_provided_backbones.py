"""실제 거대 체크포인트 대신 HF 호출 규약을 가진 작은 모델로 연결 계약 검증."""
import unittest
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from src.provided_backbones import ProvidedBackboneVLM, train_connector_step


class MockCausalLM(nn.Module):
    def __init__(self, vocab=12, dim=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.rnn = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, vocab)
        self.last_arguments = None

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, attention_mask, position_ids, labels=None,
                use_cache=False, return_dict=True):
        self.last_arguments = (attention_mask.detach(), position_ids.detach(),
                               None if labels is None else labels.detach())
        hidden, _ = self.rnn(inputs_embeds)
        logits = self.head(hidden)
        # HF causal LM과 동일하게 모델 내부에서 딱 한 번 shift한다.
        loss = None if labels is None else F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
            ignore_index=-100)
        return SimpleNamespace(logits=logits, loss=loss)


class ProvidedBackboneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.model = ProvidedBackboneVLM(nn.Linear(3, 4), MockCausalLM(), nn.Linear(4, 8))
        self.batch = dict(
            vision_inputs=torch.randn(2, 3, 3),
            visual_valid=torch.tensor([[1, 0, 1], [1, 1, 1]], dtype=torch.bool),
            text_ids=torch.tensor([[1, 3, 5, 2], [1, 4, 2, 0]]),
            text_valid=torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool),
            labels=torch.tensor([[-100, -100, 5, 2], [-100, 4, 2, -100]]),
        )

    def test_frozen_lm_keeps_projector_gradient(self):
        before = self.model.projector.weight.detach().clone()
        opt = torch.optim.Adam((p for p in self.model.parameters() if p.requires_grad), lr=.01)
        loss = train_connector_step(self.model, opt, self.batch)
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(before, self.model.projector.weight))
        self.assertTrue(all(p.grad is None for p in self.model.language_model.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.vision_encoder.parameters()))
        self.assertFalse(self.model.language_model.training)
        self.assertFalse(self.model.vision_encoder.training)
        self.assertTrue(self.model.projector.training)

    def test_prefix_padding_and_one_shift(self):
        output = self.model(**self.batch)
        mask, positions, labels = self.model.language_model.last_arguments
        self.assertEqual(labels.tolist(), [[-100, -100, -100, -100, 5, 2],
                                          [-100, -100, -100, -100, 4, 2]])
        self.assertEqual(mask.sum(1).tolist(), [6, 6])
        self.assertEqual(positions[0].tolist(), list(range(6)))
        expected = F.cross_entropy(output.logits[:, :-1].reshape(-1, 12),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        torch.testing.assert_close(output.loss, expected)

    def test_ignored_visual_padding_does_not_change_predictions(self):
        self.model.eval()
        first = self.model(**self.batch).logits
        changed = {**self.batch, "vision_inputs": self.batch["vision_inputs"].clone()}
        changed["vision_inputs"][0, 1] = 1234
        torch.testing.assert_close(first, self.model(**changed).logits)

    def test_all_masked_answers_rejected(self):
        invalid = {**self.batch, "labels": torch.full((2, 4), -100)}
        with self.assertRaises(ValueError):
            self.model(**invalid)

    def test_generation_stops_at_eos(self):
        with torch.no_grad():
            self.model.language_model.head.weight.zero_()
            self.model.language_model.head.bias.zero_()
            self.model.language_model.head.bias[2] = 10
        outputs = self.model.generate(
            self.batch["vision_inputs"], self.batch["text_ids"][:, :2],
            self.batch["text_valid"][:, :2], eos_id=2, max_new_tokens=5,
            visual_valid=self.batch["visual_valid"])
        self.assertEqual(outputs, [[2], [2]])

    def test_full_finetuning_receives_backbone_gradient(self):
        model = ProvidedBackboneVLM(nn.Linear(3, 4), MockCausalLM(), nn.Linear(4, 8),
                                    freeze_vision=False, freeze_lm=False)
        model(**self.batch).loss.backward()
        self.assertGreater(float(model.vision_encoder.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.language_model.rnn.weight_ih_l0.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
