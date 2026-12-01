"""Supervised, offline DPO and online GRPO updates for the small-task study."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from .data import Encoded, decode_response
from .objectives import (
    dpo_loss, group_advantages, grpo_loss, response_logps, sample_rollouts, sft_loss,
)
from .tasks import check_answer


def _optimizer(model, data, steps, batch_size, lr):
    if not data or steps < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Training requires data and positive steps, batch size and learning rate")
    # Disable dropout across branches, so rescoring an action uses the same
    # policy that sampled it. Evaluation mode leaves autograd enabled.
    model.eval()
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)


def _update(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().item()


def _loss_stats(losses, optimized_tokens):
    return {
        "steps": len(losses),
        "mean_loss": sum(losses) / len(losses),
        "final_loss": losses[-1],
        "optimized_tokens": optimized_tokens,
    }


def train_sft(model, data, *, steps, batch_size, lr, seed, pad_id, on_step=None):
    optimizer = _optimizer(model, data, steps, batch_size, lr)
    rng = random.Random(seed)
    losses = []
    optimized_tokens = 0
    for _ in range(steps):
        batch = rng.choices(data, k=batch_size)
        prompts = [item.prompt_ids for item in batch]
        answers = [item.answer_ids for item in batch]
        logps, mask = response_logps(model, prompts, answers, pad_id)
        losses.append(_update(model, optimizer, sft_loss(logps, mask)))
        optimized_tokens += sum(map(len, answers))
        if on_step is not None:
            on_step(len(losses), model)
    return {**_loss_stats(losses, optimized_tokens), "sampled_tokens": 0, "sampled_responses": 0}


def _group_batch_size(batch_size, group_size):
    if group_size < 2 or batch_size < group_size:
        raise ValueError("A rollout batch must fit a full group of at least two responses")
    return batch_size // group_size


def _sample_batch(model, records, tokenizer, group_size, max_new_tokens, generator, eos_id, pad_id):
    repeated = [item for item in records for _ in range(group_size)]
    prompts = [item.prompt_ids for item in repeated]
    responses, old_logps = sample_rollouts(
        model, prompts, eos_id=eos_id, pad_id=pad_id,
        max_new_tokens=max_new_tokens, generator=generator,
    )
    scores = [
        check_answer(decode_response(tokenizer, ids, eos_id), item.example.answer)
        for item, ids in zip(repeated, responses)
    ]
    return prompts, responses, old_logps, scores


@dataclass
class PreferencePair:
    record: Encoded
    chosen_ids: list[int]
    rejected_ids: list[int]


def collect_pairs(
    model, data, tokenizer, *, group_size, max_new_tokens, seed, eos_id, pad_id, batch_size,
):
    """Sample exactly one group per prompt and keep one preference pair per mixed group."""
    per_batch = _group_batch_size(batch_size, group_size)
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    rng = random.Random(seed)
    pairs = []
    sampled_tokens = 0
    valid_negative_pairs = 0
    all_right = 0
    for start in range(0, len(data), per_batch):
        batch = data[start : start + per_batch]
        _, responses, _, scores = _sample_batch(
            model, batch, tokenizer, group_size, max_new_tokens, generator, eos_id, pad_id
        )
        sampled_tokens += sum(map(len, responses))
        for index, item in enumerate(batch):
            indices = range(index * group_size, (index + 1) * group_size)
            positives = [i for i in indices if scores[i][0]]
            if len(positives) == group_size:
                all_right += 1
            if not 0 < len(positives) < group_size:
                continue
            negatives = [i for i in indices if not scores[i][0]]
            numeric_negatives = [i for i in negatives if scores[i][1]]
            valid_negative_pairs += bool(numeric_negatives)
            chosen = responses[rng.choice(positives)]
            rejected = responses[rng.choice(numeric_negatives or negatives)]
            pairs.append(PreferencePair(item, chosen, rejected))
    return pairs, {
        "groups": len(data),
        "mixed_groups": len(pairs),
        "mixed_group_rate": len(pairs) / len(data) if data else None,
        "all_correct_groups": all_right,
        "all_wrong_groups": len(data) - len(pairs) - all_right,
        "pairs": len(pairs),
        "valid_negative_pairs": valid_negative_pairs,
        "sampled_tokens": sampled_tokens,
        "sampled_responses": len(data) * group_size,
    }


def _pair_logps(model, batch, pad_id):
    prompts = [pair.record.prompt_ids for pair in batch]
    responses = [pair.chosen_ids for pair in batch] + [pair.rejected_ids for pair in batch]
    logps, _ = response_logps(model, prompts + prompts, responses, pad_id)
    return logps.sum(dim=1).chunk(2)


def train_dpo(model, ref, pairs, *, steps, batch_size, lr, seed, pad_id, beta, on_step=None):
    if ref is model:
        raise ValueError("The frozen reference and trainable policy must be separate models")
    optimizer = _optimizer(model, pairs, steps, batch_size, lr)
    ref.eval()
    # The preference set is fixed, so each reference response is scored once.
    references = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            references.append(torch.stack(_pair_logps(ref, batch, pad_id), dim=1))
    references = torch.cat(references, dim=0)
    rng = random.Random(seed)
    losses = []
    optimized_tokens = 0
    for _ in range(steps):
        indices = rng.choices(range(len(pairs)), k=batch_size)
        batch = [pairs[index] for index in indices]
        chosen, rejected = _pair_logps(model, batch, pad_id)
        ref_chosen, ref_rejected = references[indices].unbind(dim=1)
        loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta)
        losses.append(_update(model, optimizer, loss))
        optimized_tokens += sum(len(pair.chosen_ids) + len(pair.rejected_ids) for pair in batch)
        if on_step is not None:
            on_step(len(losses), model)
    return {**_loss_stats(losses, optimized_tokens), "sampled_tokens": 0, "sampled_responses": 0}


def train_grpo(
    model, ref, data, tokenizer, *, steps, batch_size, group_size, max_new_tokens,
    seed, eos_id, pad_id, lr, kl_beta, clip_epsilon,
):
    """Take up to two optimizer steps per rollout batch, then refresh the behavior policy."""
    if ref is model:
        raise ValueError("The frozen reference and trainable policy must be separate models")
    per_batch = _group_batch_size(batch_size, group_size)
    optimizer = _optimizer(model, data, steps, batch_size, lr)
    ref.eval()
    rng = random.Random(seed)
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    losses = []
    sampled_tokens = optimized_tokens = 0
    groups = mixed_groups = n_correct = n_valid = 0
    while len(losses) < steps:
        batch = rng.choices(data, k=per_batch)
        prompts, responses, old_logps, scores = _sample_batch(
            model, batch, tokenizer, group_size, max_new_tokens, generator, eos_id, pad_id
        )
        rewards = [int(correct) for correct, _ in scores]
        with torch.no_grad():
            advantages = group_advantages(torch.tensor(rewards, device=device), group_size)
            reference, _ = response_logps(ref, prompts, responses, pad_id)
        tokens_this_batch = sum(map(len, responses))
        sampled_tokens += tokens_this_batch
        groups += len(batch)
        n_correct += sum(rewards)
        n_valid += sum(valid for _, valid in scores)
        for start in range(0, len(rewards), group_size):
            mixed_groups += 0 < sum(rewards[start : start + group_size]) < group_size
        for _ in range(min(2, steps - len(losses))):
            logps, mask = response_logps(model, prompts, responses, pad_id)
            loss = grpo_loss(logps, old_logps, reference, mask, advantages, clip_epsilon, kl_beta)
            losses.append(_update(model, optimizer, loss))
            optimized_tokens += tokens_this_batch
    n_responses = groups * group_size
    return {
        **_loss_stats(losses, optimized_tokens),
        "sampled_tokens": sampled_tokens,
        "sampled_responses": n_responses,
        "groups": groups,
        "mixed_groups": mixed_groups,
        "mixed_group_rate": mixed_groups / groups,
        "mean_reward": n_correct / n_responses,
        "format_validity": n_valid / n_responses,
    }
