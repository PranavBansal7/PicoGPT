"""Regression checks for reported denominators, comparisons, and rollout signal."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .report import summarize_evaluation, summarize_pilot, write_report


def answer(identifier, task, correct, valid=True):
    return {"id": identifier, "task": task, "prompt": f"Question {identifier}",
            "expected": "2", "response": "2" if correct else "<answer>|3",
            "correct": correct, "format_valid": valid}


class ReportTests(unittest.TestCase):
    def test_transfer_is_reported_separately_and_headline_is_micro_averaged(self):
        summary = summarize_evaluation([
            answer("a", "addition", True), answer("b", "addition", True),
            answer("c", "linear", False, False), answer("d", "transfer/linear", False),
        ])
        self.assertEqual(summary["overall"]["accuracy"], 2 / 3)
        self.assertEqual(summary["overall"]["format_validity"], 2 / 3)
        self.assertEqual(summary["transfer"]["accuracy"], 0)
        self.assertEqual(summary["by_task"]["transfer/linear"]["n_format_valid"], 1)
        self.assertIsNone(summarize_evaluation([])["overall"]["accuracy"])

    def test_group_denominators_and_no_mixed_signal(self):
        pilot = summarize_pilot([
            {"task": "add", "rewards": [1, 1]}, {"task": "add", "rewards": [0, 0]},
            {"task": "linear", "rewards": [0, 1, 1, 1]},
        ])
        self.assertEqual(pilot["overall"]["mixed_fraction"], 1 / 3)
        self.assertEqual(pilot["overall"]["n"], 3)
        self.assertEqual(pilot["by_task"]["add"]["mixed_fraction"], 0)
        self.assertEqual(pilot["by_task"]["add"]["all_wrong_fraction"], 0.5)
        with self.assertRaises(ValueError):
            summarize_pilot([{"task": "add", "rewards": []}])
        with self.assertRaises(ValueError):
            summarize_pilot([{"task": "add", "rewards": [0.5, 1]}])

    def test_render_and_reject_mismatched_comparisons(self):
        base = [answer("1", "add", True), answer("2", "linear", False)]
        tuned = [answer("2", "linear", True), answer("1", "add", True)]
        stages = {
            "Base": {"evaluation": summarize_evaluation(base), "cumulative_seconds": 0, "device": "cpu"},
            "SFT": {"evaluation": summarize_evaluation(tuned), "cumulative_seconds": 3.2, "device": "cpu"},
        }
        with TemporaryDirectory() as directory:
            output = Path(directory)
            files = write_report(output, stages, seed=13)
            markdown = files["markdown"].read_text(encoding="utf-8")
            self.assertIn("Failure example from Base", markdown)
            self.assertIn("&lt;answer&gt;&#124;3", markdown)
            self.assertIn("50.0%", markdown)
            self.assertTrue(files["plot"].read_bytes().startswith(b"\x89PNG"))
            fixed = markdown.split("## Fixed held-out examples")[1].split("**Failure example")[0]
            stages["Base"]["evaluation"] = summarize_evaluation(list(reversed(base)))
            write_report(output, stages, seed=13)
            self.assertIn(fixed, files["markdown"].read_text(encoding="utf-8"))
            stages["SFT"]["evaluation"] = summarize_evaluation([answer("2", "linear", True)])
            with self.assertRaisesRegex(ValueError, "different held-out set"):
                write_report(output, stages)


if __name__ == "__main__":
    unittest.main()
