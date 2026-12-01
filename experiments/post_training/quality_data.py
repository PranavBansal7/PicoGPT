"""Wording variants for the post-training study, grouped by the original digit pairs."""

from __future__ import annotations

from dataclasses import replace

from .tasks import TaskExample, make_tasks


# Each row provides the copy, comparison and addition wording for one family.
# Gold answers and operand order come from the original task generator.
_TEMPLATES = {
    "v1": {
        "copy": "In ({a}, {b}), which digit comes {op}?",
        "compare": "Of {a} and {b}, which is the {op} digit?",
        "add": "The numbers are {a} and {b}. Add them.",
    },
    "v2": {
        "copy": "Write the {op} entry in the list [{a}, {b}].",
        "compare": "Find the {extreme} of {a} and {b}.",
        "add": "Find the sum of {a} and {b}.",
    },
    "v3": {
        "copy": "Read {a} then {b}. Return the {op} digit.",
        "compare": "Look at {a} and {b}. Return the {extreme}.",
        "add": "Calculate {a} + {b}.",
    },
    "validation_reworded": {
        "copy": "Which digit comes {op} when you read {a} followed by {b}?",
        "compare": "For the pair ({a}, {b}), which value is {op}?",
        "add": "What do you get when you add {a} to {b}?",
    },
    "fresh": {
        "copy": "Given the list ({a}, {b}), what is its {op} entry?",
        "compare": "Choose the {op} value from the pair ({a}, {b}).",
        "add": "What is the total of {a} and {b}?",
    },
}


def _reword(row: TaskExample, family: str, key: str) -> TaskExample:
    task, left, right, *operations = row.key.split("/")
    operation = operations[0] if operations else ""
    extreme = {"larger": "maximum", "smaller": "minimum"}.get(operation, "")
    prompt = _TEMPLATES[family][task].format(a=left, b=right, op=operation, extreme=extreme)
    return replace(row, prompt=prompt, key=key)


def quality_examples(split: str, split_seed: int = 1337, wording: str = "standard") -> list[TaskExample]:
    """Return four wordings per training example or one wording per evaluation example."""
    split = "validation" if split == "val" else split
    if wording == "standard":
        return make_tasks(split, seed=split_seed)
    allowed = {"train": "train", "validation_reworded": "validation", "heldout": "test", "fresh": "test"}
    if wording not in allowed or split != allowed[wording]:
        raise ValueError(f"Unsupported split {split!r} for wording {wording!r}")
    if wording == "heldout":
        return make_tasks("test", seed=split_seed, wording="heldout")
    standard = make_tasks(split, seed=split_seed)
    if wording == "train":
        result = list(standard)
        for family in ("v1", "v2", "v3"):
            result.extend(_reword(row, family, f"{row.key}/{family}") for row in standard)
        return result
    return [_reword(row, wording, row.key) for row in standard]
