import unittest
from collections import Counter
from itertools import combinations

from .tasks import check_answer, make_tasks


class TaskTests(unittest.TestCase):
    def test_split_sizes_balance_and_leakage(self):
        for seed in (0, 1337, 2026):
            all_groups = set()
            for split, groups in (("train", 25), ("validation", 10), ("test", 10)):
                rows = make_tasks(split, seed=seed)
                operands = {row.group for row in rows}
                with self.subTest(seed=seed, split=split):
                    self.assertEqual(len(operands), groups)
                    self.assertTrue(all_groups.isdisjoint(operands))
                    self.assertEqual(len({row.key for row in rows}), len(rows))
                    self.assertEqual(len({row.prompt for row in rows}), len(rows))
                    self.assertEqual(
                        Counter(row.task for row in rows),
                        {"copy": groups * 4, "compare": groups * 4, "add": groups * 2},
                    )
                    for task in ("copy", "compare"):
                        counts = Counter(row.answer for row in rows if row.task == task)
                        self.assertEqual(counts, {str(d): groups * 4 // 10 for d in range(10)})
                all_groups.update(operands)
            self.assertEqual(all_groups, {f"{a}-{b}" for a, b in combinations(range(10), 2)})

    def test_answers_and_rewordings(self):
        original = make_tasks("test")
        self.assertEqual(original, make_tasks("test"))
        self.assertNotEqual(original, make_tasks("test", seed=19))
        alternate = make_tasks("test", wording="heldout")
        for row, reworded in zip(original, alternate, strict=True):
            task, a, b, *operation = row.key.split("/")
            left, right = int(a), int(b)
            if task == "copy":
                expected = left if operation == ["first"] else right
            elif task == "compare":
                expected = max(left, right) if operation == ["larger"] else min(left, right)
            else:
                expected = left + right
            self.assertEqual(row.answer, str(expected))
            self.assertNotEqual(row.prompt, reworded.prompt)
            self.assertEqual((row.key, row.answer, row.group), (reworded.key, reworded.answer, reworded.group))

    def test_split_validation(self):
        self.assertEqual(make_tasks("val"), make_tasks("validation"))
        with self.assertRaises(ValueError):
            make_tasks("eval")
        with self.assertRaises(ValueError):
            make_tasks("train", wording="unrecognized")

    def test_reward_and_format_are_independent(self):
        self.assertEqual(check_answer(" \n2\t", "2"), (True, True))
        self.assertEqual(check_answer("-12", "-12"), (True, True))
        self.assertEqual(check_answer("0", "0"), (True, True))
        self.assertEqual(check_answer("3", "2"), (False, True))
        for answer in ("", "٢", "０", "\u00a02", "2 and 3", "2\n2", "2.", "2e0", "02", "+2", "-0"):
            with self.subTest(answer=answer):
                self.assertEqual(check_answer(answer, "2"), (False, False))


if __name__ == "__main__":
    unittest.main()
