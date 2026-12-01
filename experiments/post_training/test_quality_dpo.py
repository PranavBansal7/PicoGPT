"""Check verifiable preference coverage and the DPO validation callback."""

import copy
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from .data import decode_response, encode_tasks
from .quality_dpo import _quality_pairs, train_quality_dpo
from .tasks import TaskExample, check_answer
from .test_data import DigitPolicy


class QualityDPOTests(unittest.TestCase):
    def test_verified_pair_types_and_updates(self):
        specials = ["<|unk|>", "<|eos|>", "<|bos|>", "<|problem|>", "<|solution|>"]
        vocab = {s: i for i, s in enumerate(specials + [str(i) for i in range(18)])}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<|unk|>"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.add_special_tokens(specials)
        eos_id = vocab["<|eos|>"]
        examples = [
            TaskExample("Pick 2", "2", "copy", "a", "2-4"),
            TaskExample("Pick 4", "4", "compare", "b", "2-4"),
            TaskExample("Add 2 and 4", "6", "add", "c", "2-4"),
        ]
        data = encode_tasks(tokenizer, examples, eos_id)
        ref = DigitPolicy(vocab)
        kwargs = dict(batch_size=3, seed=10, eos_id=eos_id, pad_id=eos_id, max_new_tokens=3)
        pairs, diagnostics = _quality_pairs(ref, data, tokenizer, **kwargs)
        self.assertEqual(diagnostics["pairs"], len(data) * 2)
        self.assertEqual(diagnostics["sampled_responses"], len(data))
        for i, row in enumerate(data):
            numeric, repeated = pairs[2*i:2*i+2]
            self.assertEqual(numeric.record, row)
            self.assertEqual(numeric.chosen_ids, row.answer_ids)
            self.assertEqual(repeated.rejected_ids, row.answer_ids[:-1] + row.answer_ids)
            text = decode_response(tokenizer, numeric.rejected_ids, eos_id)
            self.assertEqual(check_answer(text, row.example.answer), (False, True))
        observed = []
        policy = copy.deepcopy(ref)
        stats = train_quality_dpo(
            policy, ref, data, tokenizer, steps=2, lr=1e-3, beta=0.2,
            on_step=lambda step, model: observed.append((step, model is policy)), **kwargs,
        )
        self.assertEqual(observed, [(1, True), (2, True)])
        self.assertEqual(stats["steps"], 2)
        self.assertFalse(torch.equal(policy.transitions, ref.transitions))
