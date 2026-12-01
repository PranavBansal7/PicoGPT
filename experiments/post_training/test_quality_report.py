from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .quality_report import export, STAGES, WORDINGS
from .report import summarize_evaluation


class QualityReportTests(unittest.TestCase):
    def write_run(self, directory):
        run = directory / "input"
        run.mkdir()
        config = dict(seed=42, split_seed=1337, checkpoint_sha256="abc", tokenizer_sha256="def", max_new_tokens=4)
        training = {stage: {"selected_step": 1, "training": {"steps": 2}} for stage in STAGES}
        training["dpo"]["training"]["pair_collection"] = {"prompts": 3, "pairs": 6, "rejected_sources": {}}
        training["grpo"]["training"].update(groups=8, mixed_groups=3, retained_groups=2)
        rows = [{"id": t, "key": t, "group": "1-2", "task": t, "expected": "2", "prompt": f"{t}?",
                 "response": "2", "correct": True, "format_valid": True} for t in ("copy", "compare", "add")]
        ev = {s: {w: summarize_evaluation(deepcopy(rows)) for w in WORDINGS} for s in STAGES}
        for name, value in (("evaluations", ev), ("config", config), ("training", training)):
            (run / (name + ".json")).write_text(json.dumps(value), encoding="utf-8")
        return run, ev

    def test_outputs_and_misaligned_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, ev = self.write_run(root)
            output = root / "published"
            export(output, [run])
            self.assertIn("100.0%", (output / "results.md").read_text(encoding="utf-8"))
            self.assertFalse((output / "README.md").exists())
            predictions = (output / "seed42" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(predictions), 9)
            self.assertEqual(set(json.loads(predictions[0])["responses"]), set(STAGES))
            with self.assertRaises(FileExistsError):
                export(output, [run])
            ev["dpo"]["standard"]["rows"][0]["prompt"] = "Different question"
            (run / "evaluations.json").write_text(json.dumps(ev), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unpaired prompt"):
                export(root / "other", [run])
