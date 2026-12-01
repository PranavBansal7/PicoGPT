"""Small, exactly verifiable tasks for PicoGPT's 256-token context.

All three tasks share a split of the 45 unordered pairs of distinct digits.
For a fixed seed, the 25/10/10 train/validation/test pairs produce 250/100/100
prompts per wording. Each validation or test split has 10 distinct operand
pairs, even though it has 100 prompts. Rewordings are paired diagnostics.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskExample:
    prompt: str
    answer: str
    task: str
    key: str
    group: str


def _pair_rounds(seed: int) -> list[list[tuple[int, int]]]:
    """Construct nine rounds, each using every digit in exactly one pair."""
    digits = list(range(10))
    rng = random.Random(seed)
    rng.shuffle(digits)
    rounds = []
    for _ in range(9):
        rounds.append([tuple(sorted((digits[i], digits[-i - 1]))) for i in range(5)])
        # Keep one digit fixed and rotate the other nine (round-robin pairing).
        digits = [digits[0], digits[-1], *digits[1:-1]]
    rng.shuffle(rounds)
    return rounds


def make_tasks(split: str, seed: int = 1337, wording: str = "standard") -> list[TaskExample]:
    """Generate plain question text, gold answers, and stable keys for one split.

    Use the same seed for all splits. Standard and heldout wording give the
    same keys, answers and ordering, allowing direct prompt-level comparisons.
    """
    ranges = {"train": (0, 5), "validation": (5, 7), "val": (5, 7), "test": (7, 9)}
    if split not in ranges:
        raise ValueError(f"Unknown split {split!r}; choose train, validation or test")
    if wording not in ("standard", "heldout", "alternate"):
        raise ValueError(f"Unknown wording {wording!r}; choose standard or heldout")
    standard = wording == "standard"
    start, end = ranges[split]
    examples = []
    for pairs in _pair_rounds(seed)[start:end]:
        for low, high in pairs:
            group = f"{low}-{high}"
            for left, right in ((low, high), (high, low)):
                # Asking for both positions and both extrema balances answer
                # digits; returning the first or last operand wins only half.
                for position, answer in (("first", left), ("second", right)):
                    if standard:
                        question = f"Copy the {position} digit from the pair {left}, {right}."
                    else:
                        question = f"The digits are {left} and {right}, in that order. Which is {position}?"
                    key = f"copy/{left}/{right}/{position}"
                    examples.append(TaskExample(question, str(answer), "copy", key, group))
                for adjective, answer in (("larger", high), ("smaller", low)):
                    if standard:
                        question = f"Which digit is {adjective}, {left} or {right}?"
                    else:
                        operation = "maximum" if adjective == "larger" else "minimum"
                        question = f"Give the {operation} of these digits: {left}, {right}."
                    key = f"compare/{left}/{right}/{adjective}"
                    examples.append(TaskExample(question, str(answer), "compare", key, group))
                if standard:
                    question = f"What is {left} + {right}?"
                else:
                    question = f"Add {left} and {right}. What is the sum?"
                key = f"add/{left}/{right}"
                examples.append(TaskExample(question, str(left + right), "add", key, group))
    random.Random(seed).shuffle(examples)
    return examples


_INTEGER = re.compile(r"(?:0|-?[1-9][0-9]*)")


def check_answer(text: str, answer: str) -> tuple[bool, bool]:
    """Return (correct, valid format) for one canonical ASCII integer answer.

    Ignore surrounding ASCII whitespace. Leading zeroes, plus signs, negative
    zero, explanations, and multiple answers all fail the format check.
    """
    candidate = text.strip(" \t\n\r\v\f")
    valid = _INTEGER.fullmatch(candidate) is not None
    return valid and candidate == answer, valid
