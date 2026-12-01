"""Summarize verified completions and render a comparison from measured stages."""

from __future__ import annotations

import hashlib
import html
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _scores(rows: list[dict]) -> dict:
    n = len(rows)
    n_correct = sum(row["correct"] for row in rows)
    n_valid = sum(row["format_valid"] for row in rows)
    return {
        "n": n,
        "n_correct": n_correct,
        "n_format_valid": n_valid,
        "accuracy": _rate(n_correct, n),
        "format_validity": _rate(n_valid, n),
    }


def summarize_evaluation(rows: Iterable[dict]) -> dict:
    """Aggregate one generation per ID. Transfer wordings have a 'transfer/' task."""
    rows = list(rows)
    by_task = defaultdict(list)
    seen = set()
    headline, transfer = [], []
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"Duplicate evaluation ID {row['id']!r}")
        seen.add(row["id"])
        for field in ("correct", "format_valid"):
            if row[field] not in (True, False):
                raise ValueError(f"Expected a binary {field} for {row['id']!r}")
        by_task[row["task"]].append(row)
        split = transfer if row["task"].startswith("transfer/") else headline
        split.append(row)
    return {
        "overall": _scores(headline),
        "transfer": _scores(transfer),
        "by_task": {task: _scores(values) for task, values in sorted(by_task.items())},
        "rows": rows,
    }


def _pilot_counts(outcomes: list[str]) -> dict:
    counts = {key: outcomes.count(key) for key in ("mixed", "all_right", "all_wrong")}
    n = len(outcomes)
    return {"n": n, **counts, **{f"{key}_fraction": _rate(v, n) for key, v in counts.items()}}


def summarize_pilot(groups: Iterable[dict]) -> dict:
    """Count equal-reward and mixed-reward rollout groups, giving each prompt one vote."""
    by_task = defaultdict(list)
    outcomes = []
    for group in groups:
        rewards = list(group["rewards"])
        if not rewards or any(reward not in (0, 1) for reward in rewards):
            raise ValueError("A pilot group must contain one or more binary rewards")
        if all(rewards):
            outcome = "all_right"
        elif any(rewards):
            outcome = "mixed"
        else:
            outcome = "all_wrong"
        by_task[group["task"]].append(outcome)
        outcomes.append(outcome)
    return {
        "overall": _pilot_counts(outcomes),
        "by_task": {task: _pilot_counts(values) for task, values in sorted(by_task.items())},
    }


def _cell(value: Any) -> str:
    # Keep model-generated Markdown, HTML and line breaks inside a single table cell.
    escaped = html.escape(str(value), quote=False)
    for char in ("\\", "|", "*", "_", "[", "]", "~", chr(96)):
        escaped = escaped.replace(char, f"&#{ord(char)};")
    return "<br>".join(escaped.splitlines())


def _percentage(rate: float | None) -> str:
    return "—" if rate is None else f"{rate:.1%}"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    values = [headers, ["---"] * len(headers), *rows]
    return ["| " + " | ".join(row) + " |" for row in values]


def _matched_rows(stages: dict) -> dict:
    """Ensure every comparison uses exactly the same held-out problems and wordings."""
    by_stage = {}
    reference = None
    for stage, record in stages.items():
        rows = {row["id"]: row for row in record["evaluation"]["rows"]}
        prompts = {
            key: (row["task"], row["prompt"], row["expected"], row.get("key"))
            for key, row in rows.items()
        }
        if reference is not None and prompts != reference:
            raise ValueError(f"Stage {stage!r} uses a different held-out set")
        reference = prompts
        by_stage[stage] = rows
    return by_stage


def _examples(rows_by_stage: dict, seed: int) -> list[str]:
    first = next(iter(rows_by_stage.values()))
    ordered = sorted(first, key=lambda key: hashlib.sha256(f"{seed}|{key}".encode()).digest())
    if not ordered:
        return []
    # The sample positions depend only on the seed, task, and IDs, never on scores.
    selected = []
    tasks_seen = set()
    for key in ordered:
        task = first[key]["task"]
        if task not in tasks_seen:
            tasks_seen.add(task)
            selected.append(key)
        if len(selected) == 4:
            break

    rows = []
    for key in selected:
        rows.append(_example_row(key, rows_by_stage))
    headers = ["Task", "Prompt", "Expected", *[_cell(stage) for stage in rows_by_stage]]
    lines = ["## Fixed held-out examples", "", f"Seed {seed}. Each stage answers the same prompt.", ""]
    lines.extend(_table(headers, rows))
    # Look for the latest stage with errors. Show one even if the fixed sample is all correct.
    for stage in reversed(rows_by_stage):
        miss = next((key for key in ordered if not rows_by_stage[stage][key]["correct"]), None)
        if miss is not None:
            lines.extend(["", f"**Failure example from {_cell(stage)}**", ""])
            lines.extend(_table(headers, [_example_row(miss, rows_by_stage)]))
            break
    return lines


def _example_row(key: str, rows_by_stage: dict) -> list[str]:
    first = next(iter(rows_by_stage.values()))[key]
    row = [_cell(first["task"]), _cell(first["prompt"]), _cell(first["expected"])]
    for stage_rows in rows_by_stage.values():
        item = stage_rows[key]
        status = "correct" if item["correct"] else "incorrect"
        row.append(f"{_cell(item['response']) or '(empty)'} ({status})")
    return row


def _make_plot(stages: dict, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(8, 4.2), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    markers = ("o", "s", "^", "D", "P", "X")
    largest_time = max(record["cumulative_seconds"] for record in stages.values())
    unit, divisor = ("minutes", 60) if largest_time >= 120 else ("seconds", 1)
    for i, (name, record) in enumerate(stages.items()):
        accuracy = record["evaluation"]["overall"]["accuracy"]
        if accuracy is not None:
            ax.scatter(record["cumulative_seconds"] / divisor, accuracy, s=70, edgecolor="white",
                       marker=markers[i % len(markers)], label=f"{name} ({record['device']})")
    ax.set(xlabel=f"Cumulative post-training time ({unit})", ylabel="Held-out exact accuracy")
    span = largest_time / divisor or 1
    ax.set_xlim(-span * .03, span * 1.07)
    ax.set_ylim(-.04, 1.04)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    if ax.collections:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), frameon=False)
    fig.savefig(path)


def write_report(output_dir: Path, stages: dict, *, pilot: dict | None = None, seed: int = 0) -> dict:
    """Render ordered stages, each with evaluation, cumulative_seconds and device fields."""
    if not stages:
        raise ValueError("Supply at least one evaluated stage")
    for name, record in stages.items():
        seconds = record["cumulative_seconds"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid cumulative training time for {name!r}")
    rows_by_stage = _matched_rows(stages)
    lines = ["# PicoGPT post-training results", "", "## Held-out answers", "",
             "Exact accuracy and format validity use one generation per problem. "
             "The transfer column uses held-out prompt wordings. Times include each stage’s "
             "preceding post-training work.", ""]
    headline = []
    tasks = []
    for name, record in stages.items():
        label = _cell(name)
        evaluation = record["evaluation"]
        metrics = evaluation["overall"]
        transfer = evaluation["transfer"]
        headline.append([label, str(metrics["n"]), _percentage(metrics["accuracy"]),
                         _percentage(metrics["format_validity"]), str(transfer["n"]),
                         _percentage(transfer["accuracy"]), _cell(record["device"]),
                         f"{record['cumulative_seconds']:.2f}"])
        for task, group in evaluation["by_task"].items():
            tasks.append([label, _cell(task), str(group["n"]), str(group["n_correct"]),
                          _percentage(group["accuracy"]), _percentage(group["format_validity"])])
    lines.extend(_table(["Stage", "Problems", "Exact accuracy", "Valid format", "Transfer problems",
                         "Transfer accuracy", "Device", "Cumulative seconds"], headline))
    lines.extend(["", "![Held-out exact accuracy versus cumulative post-training time](accuracy_vs_time.png)",
                  "", "## By task", ""])
    lines.extend(_table(["Stage", "Task", "Problems", "Correct", "Exact accuracy", "Valid format"], tasks))
    if pilot is not None:
        lines.extend(["", "## Rollout pilot", "",
                      "A mixed group contains both a correct and an incorrect completion.", ""])
        pilot_rows = []
        for task, metrics in [("Overall", pilot["overall"]), *pilot["by_task"].items()]:
            cells = [_cell(task), str(metrics["n"])]
            for key in ("mixed", "all_right", "all_wrong"):
                cells.append(f"{metrics[key]} ({_percentage(metrics[key + '_fraction'])})")
            pilot_rows.append(cells)
        lines.extend(_table(["Task", "Groups", "Mixed", "All correct", "All incorrect"], pilot_rows))
    lines.extend(["", *_examples(rows_by_stage, seed)])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown = output_dir / "results.md"
    plot = output_dir / "accuracy_vs_time.png"
    _make_plot(stages, plot)
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"markdown": markdown, "plot": plot}
