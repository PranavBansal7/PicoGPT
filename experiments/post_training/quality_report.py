"""Publish a compact, paired report from completed quality-study runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from fractions import Fraction

from .tasks import check_answer


STAGES = {"sft": "SFT", "continued_sft": "Continued SFT", "dpo": "DPO", "grpo": "GRPO"}
WORDINGS = ("standard", "heldout", "fresh")


def load_run(directory: Path):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    config, training, evaluations = read("config.json"), read("training.json"), read("evaluations.json")
    config.pop("base_run", None)  # The checkpoint hash identifies the source across machines.
    if set(training) != set(STAGES) or set(evaluations) != set(STAGES):
        raise ValueError(f"Missing or unexpected stages in {directory}")
    predictions = {}
    signatures = {}
    for stage in STAGES:
        if set(evaluations[stage]) != set(WORDINGS):
            raise ValueError(f"Incomplete wording evaluation for {stage} in {directory}")
        for wording in WORDINGS:
            evaluation = evaluations[stage][wording]
            ids = set()
            correct = valid = 0
            for row in evaluation["rows"]:
                key = row["key"]
                if key != row["id"] or key in ids:
                    raise ValueError(f"Invalid or duplicate question ID {key}")
                ids.add(key)
                meta = {k: row[k] for k in ("key", "group", "task", "expected")}
                if signatures.setdefault(key, meta) != meta:
                    raise ValueError(f"Inconsistent gold answer or task for {key}")
                item = predictions.setdefault((wording, key), {
                    **meta, "wording": wording, "prompt": row["prompt"], "responses": {},
                })
                if item["prompt"] != row["prompt"]:
                    raise ValueError(f"Unpaired prompt for {wording}/{key}")
                outcome = check_answer(row["response"], row["expected"])
                if outcome != (row["correct"], row["format_valid"]):
                    raise ValueError(f"Inconsistent verifier result for {stage}/{wording}/{key}")
                correct += outcome[0]
                valid += outcome[1]
                item["responses"][stage] = row["response"]
            counts = evaluation["overall"]
            if (len(ids), correct, valid) != (counts["n"], counts["n_correct"], counts["n_format_valid"]):
                raise ValueError(f"Incorrect aggregate for {stage}/{wording}")

    if not predictions or len(predictions) != len(signatures) * len(WORDINGS):
        raise ValueError(f"Different test IDs between wordings in {directory}")
    if any(set(row["responses"]) != set(STAGES) for row in predictions.values()):
        raise ValueError(f"Different test IDs between stages in {directory}")
    return {"config": config, "training": training, "rows": predictions}


def counts(run, stage, wording, task=None):
    rows = [r for r in run["rows"].values() if r["wording"] == wording and (task is None or r["task"] == task)]
    return sum(check_answer(r["responses"][stage], r["expected"])[0] for r in rows), len(rows)


def _table(headers, rows):
    return ["| " + " | ".join(map(str, row)) + " |" for row in (headers, ["---"] * len(headers), *rows)]


def make_report(runs):
    def average(stage, wording, task=None):
        return mean(Fraction(*counts(run, stage, wording, task)) for run in runs)

    def means(stage, task=None):
        return [f"{float(average(stage, wording, task)):.1%}" for wording in WORDINGS]

    seeds = [run["config"]["seed"] for run in runs]
    first = runs[0]
    groups = {r["group"] for r in first["rows"].values()}
    n = counts(first, "sft", "standard")[1]
    lines = [
        "# Validation-selected post-training results", "",
        f"The table gives mean greedy exact-answer accuracy over training seeds {', '.join(map(str, seeds))}. "
        f"Each wording uses the same {n} questions drawn from {len(groups)} held-out digit pairs "
        f"(split seed {first['config']['split_seed']}). The original study used the held-out phrasing. "
        "The fresh wording was reserved for this follow-up.", "",
    ]
    labels = ["Standard", "Original held-out wording", "Fresh wording"]
    lines += _table(["Method", *labels], [[label, *means(stage)] for stage, label in STAGES.items()])
    if len(runs) == 3:
        lines += ["", "## Comparison with continued SFT", "",
                  "The preselected target allows a deficit of at most three percentage points on "
                  "both standard and fresh wording. The differences below use unrounded means.", ""]
        comparisons = []
        for stage in ("dpo", "grpo"):
            deltas = [100 * (average(stage, word) - average("continued_sft", word))
                      for word in ("standard", "fresh")]
            comparisons.append([STAGES[stage], *[f"{float(delta):+.1f}" for delta in deltas],
                                "Yes" if min(deltas) >= -3 else "No"])
        lines += _table(["Method", "Standard difference (pp)", "Fresh difference (pp)", "Met target"],
                        comparisons)
    lines += ["", "## Correct answers per seed", "", f"Each count is out of {n}.", ""]
    per_seed = [[r["config"]["seed"], label, *[counts(r, stage, word)[0] for word in WORDINGS]]
                for r in runs for stage, label in STAGES.items()]
    lines += _table(["Training seed", "Method", *labels], per_seed)
    lines += ["", "## Mean accuracy by task", ""]
    per_task = [[task, counts(first, stage, "standard", task)[1], label, *means(stage, task)]
                for task in ("copy", "compare", "add") for stage, label in STAGES.items()]
    lines += _table(["Task", "Questions per wording", "Method", *labels], per_task)
    lines += ["", "## Validation-selected checkpoints", "",
              "Entries show the selected optimizer update divided by the total updates completed for that stage. "
              "Branch update counts start at the shared SFT checkpoint.", ""]
    steps, feedback = [], []
    for seed, run in zip(seeds, runs, strict=True):
        stages = run["training"]
        steps.append([seed, *[f"{stages[k]['selected_step']}/{stages[k]['training']['steps']}" for k in STAGES]])
        dpo = stages["dpo"]["training"]["pair_collection"]
        grpo = stages["grpo"]["training"]
        feedback.append([seed, dpo["prompts"], dpo["pairs"], dpo["rejected_sources"].get("sampled_numeric", 0),
                         grpo["groups"], grpo["mixed_groups"], grpo["retained_groups"]])
    lines += _table(["Seed", *STAGES.values()], steps)
    lines += ["", "## Preference data and online reward signal", "",
              "DPO pairs use the generator's verified answer as the preferred completion. "
              "Rejected completions combine sampled errors, constructed wrong integers, and repeated answers. "
              "A mixed GRPO group contains both correct and incorrect answers. Retained groups contributed to updates.", ""]
    lines += _table(["Seed", "DPO prompts", "DPO pairs", "Sampled numeric negatives",
                     "GRPO groups sampled", "Mixed groups", "Mixed groups retained"], feedback)
    lines += ["", "## Run evidence", "",
              "Each prediction record contains the wording, task, operand pair, prompt, gold answer and raw output "
              "from each selected stage. The integer verifier reproduces the verdict from the raw output. "
              "Each run record includes model and tokenizer hashes, training settings, feedback counts, "
              "stage timings and every checkpoint's validation scores.", ""]
    for seed in seeds:
        lines.append(f"- Seed {seed} · [Predictions](seed{seed}/predictions.jsonl) · [Run record](seed{seed}/run.json)")
    return "\n".join(lines) + "\n"


def export(output, directories):
    runs = sorted((load_run(path) for path in directories), key=lambda r: r["config"]["seed"])
    if not runs or len({r["config"]["seed"] for r in runs}) != len(runs):
        raise ValueError("Provide at least one run and use distinct training seeds")
    shared = ("split_seed", "checkpoint_sha256", "tokenizer_sha256", "max_new_tokens")
    first = runs[0]
    for run in runs[1:]:
        if any(run["config"][k] != first["config"][k] for k in shared) or run["rows"].keys() != first["rows"].keys():
            raise ValueError("The runs use different evaluation data, token budgets or starting models")
        for key, item in run["rows"].items():
            if any(item[k] != first["rows"][key][k] for k in ("group", "task", "expected", "prompt")):
                raise ValueError(f"Different evaluation item between seeds for {key}")
    markdown = make_report(runs)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    for run in runs:
        directory = output / f"seed{run['config']['seed']}"
        directory.mkdir()
        metadata = {"config": run["config"], "training": run["training"]}
        (directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        rows = (run["rows"][k] for k in sorted(run["rows"]))
        with (directory / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "results.md").write_text(markdown, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    export(args.output, args.runs)


if __name__ == "__main__":
    main()
