import math
import unittest
from types import SimpleNamespace

import torch

from ..mathnet_6_6m.config import ModelConfig
from ..mathnet_6_6m.model import MathNetGPT
from .objectives import (
    dpo_loss, group_advantages, grpo_loss, response_logps, sample_rollouts, sft_loss,
)


class ScriptedPolicy(torch.nn.Module):
    """A bigram policy for staggered EOS and capped generation tests."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(block_size=16)
        self.transitions = torch.nn.Parameter(torch.zeros(10, 10))
        with torch.no_grad():
            for before, after in [(3, 9), (2, 1), (1, 9), (4, 4)]:
                self.transitions[before, after] = 5.0

    def forward(self, tokens):
        return self.transitions[tokens], None


class ObjectiveTests(unittest.TestCase):
    def test_scores_exclude_prompt_and_padding_and_include_eos(self):
        torch.manual_seed(1337)
        cfg = ModelConfig(vocab_size=16, block_size=16, n_embd=16, n_layer=1,
                          n_head=2, intermediate_size=32, dropout=0.0)
        model = MathNetGPT(cfg).eval()
        prompts, responses = [[6, 8], [7, 5, 3, 2]], [[0, 1, 9], [9]]
        logps, mask = response_logps(model, prompts, responses, pad_id=0)
        self.assertEqual(mask.tolist(), [[True, True, True], [True, False, False]])
        self.assertEqual(logps[1, 1:].tolist(), [0.0, 0.0])
        expected = []
        for row, (prompt, response) in enumerate(zip(prompts, responses)):
            for i, action in enumerate(response):
                # Independently score each action using only its real causal prefix.
                logits, _ = model(torch.tensor([prompt + response[:i]]))
                value = logits[0, -1].log_softmax(dim=-1)[action]
                torch.testing.assert_close(logps[row, i], value)
                expected.append(value)
        loss = sft_loss(logps, mask)
        torch.testing.assert_close(loss, -torch.stack(expected).mean())
        loss.backward()
        self.assertGreater(model.wte.weight.grad.abs().sum().item(), 0.0)

    def test_rollouts_end_per_row_and_capped_rows_have_no_artificial_eos(self):
        model = ScriptedPolicy()
        prompts = [[3], [7, 2], [4]]
        responses, old = sample_rollouts(
            model, prompts, eos_id=9, pad_id=0, max_new_tokens=3, greedy=True
        )
        self.assertEqual(responses, [[9], [1, 9], [4, 4, 4]])
        self.assertTrue(model.training)
        rescored, _ = response_logps(model, prompts, responses, 0)
        torch.testing.assert_close(old, rescored)
        self.assertFalse(old.requires_grad)

    def test_seeded_rollouts_match_full_softmax_rescoring(self):
        model = ScriptedPolicy().eval()
        prompts = [[6], [7, 6], [8, 6]]
        def generate():
            return sample_rollouts(
                model, prompts, eos_id=9, pad_id=0, max_new_tokens=4,
                generator=torch.Generator().manual_seed(5),
            )
        first, old = generate()
        second, _ = generate()
        self.assertEqual(first, second)
        rescored, _ = response_logps(model, prompts, first, 0)
        torch.testing.assert_close(old, rescored)

    def test_dpo_reference_margin_and_gradient_direction(self):
        chosen = torch.tensor([-2.0, -3.0], requires_grad=True)
        rejected = torch.tensor([-5.0, -4.0], requires_grad=True)
        ref_chosen = chosen.detach().clone().requires_grad_()
        ref_rejected = rejected.detach().clone().requires_grad_()
        loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertTrue((chosen.grad < 0).all() and (rejected.grad > 0).all())
        self.assertIsNone(ref_chosen.grad)
        self.assertIsNone(ref_rejected.grad)

    def test_group_advantages_and_flat_group(self):
        rewards = torch.tensor([1, 0, 0, 1, 0, 0, 0, 0])
        torch.testing.assert_close(group_advantages(rewards, 4),
                                   torch.tensor([1., -1., -1., 1., 0., 0., 0., 0.]))
        with self.assertRaises(ValueError):
            group_advantages(rewards, 3)

    def test_grpo_clips_both_directions_and_weights_responses_equally(self):
        old = torch.full((2, 2), -2.0, requires_grad=True)
        logps = (old.detach() + torch.tensor([[1.6, 1.6], [0.5, 1e-3]]).log()).requires_grad_()
        mask = torch.tensor([[True, True], [True, False]])
        ref = logps.detach().clone().requires_grad_()
        loss = grpo_loss(logps, old, ref, mask, torch.tensor([1., -1.]))
        self.assertAlmostEqual(loss.item(), -0.2, places=6)
        loss.backward()
        torch.testing.assert_close(logps.grad, torch.zeros_like(logps))
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)

    def test_grpo_kl_pull_toward_frozen_reference(self):
        logps = torch.tensor([[-2.0]], requires_grad=True)
        reference = torch.tensor([[-1.0]], requires_grad=True)
        loss = grpo_loss(logps, logps.detach(), reference, torch.tensor([[True]]),
                         torch.tensor([0.0]), kl_beta=0.1)
        self.assertAlmostEqual(loss.item(), 0.1 * (math.exp(1.0) - 2.0), places=6)
        loss.backward()
        self.assertLess(logps.grad.item(), 0.0)
        self.assertIsNone(reference.grad)


if __name__ == "__main__":
    unittest.main()
