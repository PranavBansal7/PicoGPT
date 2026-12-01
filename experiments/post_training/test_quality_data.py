import re
import unittest
from collections import Counter

from .quality_data import quality_examples
from .tasks import make_tasks


class QualityDataTests(unittest.TestCase):
    def test_training_wordings_all_obey_the_original_group_split(self):
        for seed in (1337, 7301):
            train = quality_examples("train", seed, "train")
            validation = quality_examples("validation", seed, "validation_reworded")
            test = quality_examples("test", seed, "fresh")
            self.assertEqual(len(train), 1000)
            self.assertEqual(len(set(x.key for x in train)), len(train))
            self.assertEqual(len(set(x.prompt for x in train)), len(train))
            self.assertEqual(Counter(x.task for x in train), {"copy": 400, "compare": 400, "add": 200})
            groups = [{x.group for x in rows} for rows in (train, validation, test)]
            self.assertEqual([len(values) for values in groups], [25, 10, 10])
            self.assertEqual(len(set.union(*groups)), 45)
            original = {row.key: row for row in make_tasks("train", seed)}
            for row in train:
                canonical = re.sub(r"/v[1-3]$", "", row.key)
                self.assertEqual((row.answer, row.group), (original[canonical].answer, original[canonical].group))

    def test_eval_wordings_are_reserved_and_paired(self):
        def templates(rows):
            return {re.sub(r"[0-9]", "n", row.prompt) for row in rows}

        pool = templates(quality_examples("train", wording="train"))
        for split, family in (("validation", "validation_reworded"), ("test", "heldout"), ("test", "fresh")):
            rows = quality_examples(split, wording=family)
            self.assertEqual(len(rows), 100)
            self.assertTrue(pool.isdisjoint(templates(rows)))
            pool.update(templates(rows))
            for row, original in zip(rows, make_tasks(split), strict=True):
                self.assertEqual((row.key, row.answer, row.group), (original.key, original.answer, original.group))
        self.assertEqual(quality_examples("test", wording="standard"), make_tasks("test"))
        self.assertEqual(quality_examples("test", wording="heldout"), make_tasks("test", wording="heldout"))
        for split, wording in (("train", "validation_reworded"), ("validation", "heldout"), ("test", "train")):
            with self.assertRaises(ValueError):
                quality_examples(split, wording=wording)
