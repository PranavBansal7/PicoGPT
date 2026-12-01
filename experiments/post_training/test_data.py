import unittest
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from ..mathnet_6_6m.chat import make_prompt
from .data import decode_response, encode_tasks, evaluate_model, pilot_groups
from .tasks import TaskExample, check_answer


class DigitPolicy(torch.nn.Module):
    """Emit a digit with a known probability, then EOS; record true batch sizes."""

    def __init__(self, vocab):
        super().__init__()
        self.config = SimpleNamespace(block_size=64)
        self.transitions = torch.nn.Parameter(torch.full((len(vocab), len(vocab)), -100.0))
        self.batch_sizes = []
        with torch.no_grad():
            self.transitions[:, vocab["<|eos|>"]] = 0.0
            prompt_end = vocab["<|solution|>"]
            self.transitions[prompt_end, vocab["<|eos|>"]] = -100.0
            self.transitions[prompt_end, vocab["2"]] = 0.5
            self.transitions[prompt_end, vocab["4"]] = 0.0

    def forward(self, ids):
        self.batch_sizes.append(len(ids))
        return self.transitions[ids], None


class DataTests(unittest.TestCase):
    def setUp(self):
        specials = ["<|unk|>", "<|eos|>", "<|bos|>", "<|problem|>", "<|solution|>"]
        vocab = {token: i for i, token in enumerate([*specials, "2", "4"])}
        self.eos = vocab["<|eos|>"]
        self.tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<|unk|>"))
        self.tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        self.tokenizer.add_special_tokens(specials)
        self.model = DigitPolicy(vocab)
        self.examples = [
            TaskExample("Copy 2", "2", "copy", "a", "2-4"),
            TaskExample("Please copy 4", "4", "copy", "b", "2-4"),
        ]
        self.data = encode_tasks(self.tokenizer, self.examples, self.eos)
        self.kwargs = dict(eos_id=self.eos, pad_id=0, max_new_tokens=3, batch_size=2)

    def test_encoding_and_decode_preserve_markers(self):
        row = self.data[0]
        self.assertEqual(row.prompt_ids, self.tokenizer.encode(make_prompt(row.example.prompt)).ids)
        digit = self.tokenizer.token_to_id("2")
        problem = self.tokenizer.token_to_id("<|problem|>")
        self.assertEqual(row.answer_ids, [digit, self.eos])
        self.assertEqual(decode_response(self.tokenizer, row.answer_ids, self.eos), "2")
        self.assertEqual(decode_response(self.tokenizer, [digit], self.eos), "2")
        for embedded in (self.eos, problem):
            text = decode_response(self.tokenizer, [digit, embedded, self.eos], self.eos)
            self.assertEqual(check_answer(text, "2"), (False, False))

    def test_greedy_rows_and_transfer_namespace(self):
        base = evaluate_model(self.model, self.data, self.tokenizer, **self.kwargs)
        transfer = evaluate_model(self.model, self.data, self.tokenizer, transfer=True, **self.kwargs)
        self.assertEqual([row["correct"] for row in base], [True, False])
        self.assertEqual([row["response"] for row in base], ["2", "2"])
        self.assertTrue(all(row["format_valid"] for row in base))
        for row, changed, example in zip(base, transfer, self.examples, strict=True):
            self.assertEqual(row["id"], example.key)
            self.assertEqual(row["group"], example.group)
            self.assertEqual(row["expected"], example.answer)
            self.assertEqual(changed, {**row, "id": "transfer/" + row["id"], "task": "transfer/copy"})

    def test_seeded_pilot_with_groups_larger_than_batch(self):
        def run():
            return pilot_groups(self.model, self.data, self.tokenizer, group_size=5, seed=1337, **self.kwargs)

        groups, tokens = run()
        self.assertEqual((groups, tokens), run())
        self.assertEqual(tokens, 20)  # ten digit + EOS completions
        self.assertLessEqual(max(self.model.batch_sizes), self.kwargs["batch_size"])
        self.assertEqual([g["key"] for g in groups], ["a", "b"])
        self.assertTrue(all(len(g["rewards"]) == 5 for g in groups))
        self.assertEqual({r for g in groups for r in g["rewards"]}, {0, 1})


if __name__ == "__main__":
    unittest.main()
