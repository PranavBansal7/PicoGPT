"""Check the follow-up GRPO trainer's reward filtering and budget accounting."""

import copy
import unittest

import torch

from .data import encode_tasks
from .quality_grpo import train_quality_grpo
from .tasks import TaskExample
from . import test_data


class QualityGRPOTests(unittest.TestCase):
    def setUp(self):
        fixture = test_data.DataTests()
        fixture.setUp()
        self.policy = fixture.model
        self.reference = copy.deepcopy(self.policy).requires_grad_(False)
        self.tokenizer = fixture.tokenizer
        self.data = fixture.data
        self.settings = dict(steps=3, batch_size=8, group_size=4, lr=1e-3, seed=13,
                             eos_id=fixture.eos, pad_id=fixture.eos, max_new_tokens=3)

    def test_mixed_responses_update_policy_and_preserve_reference(self):
        before = self.reference.transitions.clone()
        callbacks = []
        stats = train_quality_grpo(self.policy, self.reference, self.data, self.tokenizer,
                                   **self.settings, on_step=lambda step, _: callbacks.append(step))
        self.assertEqual(callbacks, [1, 2, 3])
        self.assertTrue(torch.equal(before, self.reference.transitions))
        self.assertFalse(torch.equal(before, self.policy.transitions))
        self.assertLessEqual(stats["retained_groups"], stats["mixed_groups"])
        self.assertLessEqual(stats["groups"], stats["group_budget"])
        self.assertEqual(stats["sampled_responses"] * 2, stats["sampled_tokens"])
        self.assertGreater(stats["optimized_tokens"], 0)

    def test_uniform_rewards_stop_at_budget_without_updates(self):
        data = encode_tasks(self.tokenizer, [TaskExample("2 or 4", "8", "copy", "k", "g")],
                            self.settings["eos_id"])
        before = self.policy.transitions.detach().clone()
        stats = train_quality_grpo(self.policy, self.reference, data, self.tokenizer, **self.settings)
        self.assertEqual(stats["groups"], stats["group_budget"])
        self.assertEqual(stats["retained_groups"], 0)
        self.assertEqual(stats["steps"], 0)
        self.assertEqual(stats["mean_reward"], 0)
        self.assertTrue(torch.equal(before, self.policy.transitions))
