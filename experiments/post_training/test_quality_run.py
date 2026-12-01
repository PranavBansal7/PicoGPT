"""Guard checkpoint selection, including short runs that exhaust rollout budgets."""

import unittest
from unittest.mock import patch

import torch

from .quality_run import ValidationSelector


class ValidationSelectionTests(unittest.TestCase):
    def test_selects_an_updated_checkpoint_and_restores_earliest_balanced_tie(self):
        model = torch.nn.Linear(1, 1, bias=False)
        validation = {"standard": "standard", "validation_reworded": "reworded"}
        selector = ValidationSelector(validation, None, {}, every=2)
        counts = {2: (4, 0), 4: (2, 2), 6: (2, 2), 7: (1, 1)}

        def scored(policy, wording, tokenizer):
            step = int(policy.weight.item())
            return [{"correct": True}] * counts[step][int(wording == "reworded")]

        with patch("experiments.post_training.quality_run.evaluate_model", side_effect=scored):
            for step in range(1, 8):
                with torch.no_grad():
                    model.weight.fill_(step)
                selector(step, model)
            selection = selector.restore(model, steps=7)

        self.assertEqual([entry["step"] for entry in selection["validation"]], [2, 4, 6, 7])
        self.assertEqual(selection["selected_step"], 4)
        self.assertEqual(model.weight.item(), 4)

    def test_zero_updates_cannot_be_reported_as_trained(self):
        selector = ValidationSelector({}, None, {}, 12)
        with self.assertRaisesRegex(RuntimeError, "No updated checkpoint"):
            selector.restore(torch.nn.Linear(1, 1), steps=0)
