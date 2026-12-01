"""Encode post-training tasks and score continuations from the MathNet policy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from tokenizers import Tokenizer

from ..mathnet_6_6m.chat import make_prompt
from ..mathnet_6_6m.model import MathNetGPT
from .objectives import sample_rollouts
from .tasks import TaskExample, check_answer


@dataclass(frozen=True)
class Encoded:
    prompt_ids: list[int]
    answer_ids: list[int]
    example: TaskExample


def encode_tasks(tokenizer: Tokenizer, examples: Sequence[TaskExample], eos_id: int) -> list[Encoded]:
    return [
        Encoded(
            prompt_ids=tokenizer.encode(make_prompt(example.prompt), add_special_tokens=False).ids,
            answer_ids=[*tokenizer.encode(example.answer, add_special_tokens=False).ids, eos_id],
            example=example,
        )
        for example in examples
    ]


def decode_response(tokenizer: Tokenizer, token_ids: Sequence[int], eos_id: int) -> str:
    """Preserve all content for strict verification, including unexpected special tokens."""
    ids = list(token_ids)
    if ids and ids[-1] == eos_id:
        ids.pop()
    return tokenizer.decode(ids, skip_special_tokens=False)


def evaluate_model(
    model: MathNetGPT,
    data: Sequence[Encoded],
    tokenizer: Tokenizer,
    *,
    eos_id: int,
    pad_id: int,
    max_new_tokens: int,
    batch_size: int,
    transfer: bool = False,
) -> list[dict]:
    """Greedily generate once per prompt, retaining the raw response and format verdict."""
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    prefix = "transfer/" if transfer else ""
    rows = []
    for start in range(0, len(data), batch_size):
        batch = data[start : start + batch_size]
        responses, _ = sample_rollouts(
            model, [row.prompt_ids for row in batch],
            eos_id=eos_id, pad_id=pad_id, max_new_tokens=max_new_tokens, greedy=True,
        )
        for row, sampled in zip(batch, responses, strict=True):
            example = row.example
            response = decode_response(tokenizer, sampled, eos_id)
            correct, valid = check_answer(response, example.answer)
            rows.append({
                "id": prefix + example.key,
                "key": example.key,
                "group": example.group,
                "task": prefix + example.task,
                "prompt": example.prompt,
                "expected": example.answer,
                "response": response,
                "correct": correct,
                "format_valid": valid,
            })
    return rows


def pilot_groups(
    model: MathNetGPT,
    data: Sequence[Encoded],
    tokenizer: Tokenizer,
    *,
    eos_id: int,
    pad_id: int,
    max_new_tokens: int,
    batch_size: int,
    group_size: int,
    seed: int,
) -> tuple[list[dict], int]:
    """Sample group_size continuations per prompt under a sequence-level batch limit."""
    if batch_size < 1 or group_size < 2:
        raise ValueError("Require a positive batch size and at least two samples per prompt")
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    groups = [{"task": row.example.task, "key": row.example.key, "rewards": []} for row in data]
    sampled_tokens = 0
    n_sequences = len(data) * group_size
    for start in range(0, n_sequences, batch_size):
        # Batches may end inside a group, including when group_size > batch_size.
        indices = [i // group_size for i in range(start, min(start + batch_size, n_sequences))]
        responses, _ = sample_rollouts(
            model, [data[i].prompt_ids for i in indices],
            eos_id=eos_id, pad_id=pad_id, max_new_tokens=max_new_tokens, generator=generator,
        )
        for i, sampled in zip(indices, responses, strict=True):
            response = decode_response(tokenizer, sampled, eos_id)
            correct, _ = check_answer(response, data[i].example.answer)
            groups[i]["rewards"].append(int(correct))
            sampled_tokens += len(sampled)
    return groups, sampled_tokens
