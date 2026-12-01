"""Offline DPO on verifier-labelled preferences covering every training prompt."""

from __future__ import annotations

import random
from collections import Counter

import torch

from .data import decode_response
from .objectives import sample_rollouts
from .tasks import check_answer
from .train import PreferencePair, train_dpo


def _alternative_integer(record, rng):
    answer = int(record.example.answer)
    if record.example.task == "add":
        # Plausible off-by-one answers within the range of sums of distinct digits.
        return str(rng.choice([n for n in (answer - 1, answer + 1) if 1 <= n <= 17]))
    # For a copy or comparison question, the other given operand is a hard negative.
    low, high = map(int, record.example.group.split("-"))
    if answer not in (low, high) or low == high:
        raise ValueError(f"Expected a digit-selection task for group {record.example.group}")
    return str(high if low == answer else low)


def _quality_pairs(ref, training, tokenizer, *, batch_size, seed, eos_id, pad_id, max_new_tokens):
    """Use explicit gold answers so preference coverage does not depend on sampling a success."""
    if not training or batch_size < 1:
        raise ValueError("Preference collection requires a non-empty training set and a positive batch")
    rng = random.Random(seed)
    generator = torch.Generator(device=next(ref.parameters()).device).manual_seed(seed)
    sampled_indices = rng.sample(range(len(training)), k=min(250, len(training)))
    sampled_wrongs = {}
    sampled_tokens = 0
    for start in range(0, len(sampled_indices), batch_size):
        indices = sampled_indices[start : start + batch_size]
        responses, _ = sample_rollouts(
            ref, [training[i].prompt_ids for i in indices], eos_id=eos_id, pad_id=pad_id,
            max_new_tokens=max_new_tokens, generator=generator,
        )
        for index, response in zip(indices, responses, strict=True):
            sampled_tokens += len(response)
            example = training[index].example
            text = decode_response(tokenizer, response, eos_id).strip(" \t\r\n\v\f")
            correct, valid = check_answer(text, example.answer)
            upper_bound = 17 if example.task == "add" else 9
            if valid and not correct and len(text) <= 2 and 0 <= int(text) <= upper_bound:
                sampled_wrongs[index] = text

    pairs = []
    source_counts = Counter()
    for index, record in enumerate(training):
        if index in sampled_wrongs:
            negative = sampled_wrongs[index]
            source_counts["sampled_numeric"] += 1
        else:
            negative = _alternative_integer(record, rng)
            source_counts["constructed_numeric"] += 1
        numeric = tokenizer.encode(negative, add_special_tokens=False).ids + [eos_id]
        chosen = record.answer_ids
        # Preserve the exact chosen prefix in the longer completion, even when
        # encoding the printed repetition as a string would merge BPE tokens.
        repetition = chosen[:-1] + chosen
        if not check_answer(decode_response(tokenizer, chosen, eos_id), record.example.answer)[0]:
            raise ValueError(f"Tokenizer did not preserve gold answer for {record.example.key}")
        for rejected in (numeric, repetition):
            if check_answer(decode_response(tokenizer, rejected, eos_id), record.example.answer)[0]:
                raise ValueError(f"Verifier accepted a negative for {record.example.key}")
            pairs.append(PreferencePair(record, chosen, rejected))
        source_counts["constructed_repetition"] += 1
    return pairs, {
        "prompts": len(training),
        "pairs": len(pairs),
        "pairs_by_task": dict(Counter(p.record.example.task for p in pairs)),
        "chosen_source": "task generator's verified canonical answer",
        "rejected_sources": dict(source_counts),
        "sampled_responses": len(sampled_indices),
        "sampled_tokens": sampled_tokens,
    }


def train_quality_dpo(
    model, ref, training, tokenizer, *, steps, batch_size, lr, beta, seed,
    eos_id, pad_id, max_new_tokens, on_step=None,
):
    """Optimize the DPO loss against a frozen SFT reference with offline pairs."""
    pairs, collection = _quality_pairs(
        ref, training, tokenizer, batch_size=batch_size, seed=seed, eos_id=eos_id,
        pad_id=pad_id, max_new_tokens=max_new_tokens,
    )
    optimization = train_dpo(
        model, ref, pairs, steps=steps, batch_size=batch_size, lr=lr, seed=seed + 1,
        pad_id=pad_id, beta=beta, on_step=on_step,
    )
    return {
        **optimization, "pair_collection": collection, "sampled_responses": collection["sampled_responses"],
        "sampled_tokens": collection["sampled_tokens"],
    }
