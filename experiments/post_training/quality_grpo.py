"""Online GRPO with bounded sampling of mixed-reward groups."""

from __future__ import annotations

import random
from collections import Counter
from itertools import islice

import torch
from torch.nn.utils.rnn import pad_sequence

from .objectives import group_advantages, grpo_loss, response_logps
from .train import _group_batch_size, _optimizer, _sample_batch, _update


def _shuffled_passes(rows, rng):
    """Visit every training example before starting the next shuffled pass."""
    indices = list(range(len(rows)))
    while True:
        rng.shuffle(indices)
        for i in indices:
            yield rows[i]


def train_quality_grpo(
    model, ref, training, tokenizer, *, steps, batch_size, lr, seed, eos_id,
    pad_id, max_new_tokens, group_size, on_step=None,
):
    """Train on fresh, verifier-scored rollouts. Call on_step after each update.

    Each optimizer batch retains up to two complete mixed-reward prompt groups.
    A round samples at most four rollout minibatches at fixed policy weights.
    The entire run has a fixed group budget, including failed collections.
    """
    if ref is model:
        raise ValueError("Use a frozen reference separate from the policy")
    groups_per_batch = _group_batch_size(batch_size, group_size)
    target_mixed = min(2, groups_per_batch)
    groups_per_round = 4 * groups_per_batch
    group_budget = ((steps + 1) // 2) * groups_per_round
    clip_epsilon, kl_beta = 0.15, 0.08
    optimizer = _optimizer(model, training, steps, batch_size, lr)
    ref.eval()
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    prompts_stream = _shuffled_passes(training, random.Random(seed))
    by_task = {}
    proposed = mixed = kept = total_correct = total_valid = 0
    sampled_tokens = optimized_tokens = empty_rounds = 0
    losses = []
    clipped_tokens = 0

    while len(losses) < steps and proposed < group_budget:
        prompts, responses, sampled_logps, rewards = [], [], [], []
        end = min(proposed + groups_per_round, group_budget)
        while proposed < end and len(rewards) < target_mixed * group_size:
            records = list(islice(prompts_stream, min(groups_per_batch, end - proposed)))
            inputs, outputs, old_logps, scores = _sample_batch(
                model, records, tokenizer, group_size, max_new_tokens, generator, eos_id, pad_id,
            )
            sampled_tokens += sum(map(len, outputs))
            total_valid += sum(valid for _, valid in scores)
            proposed += len(records)
            for i, record in enumerate(records):
                begin = i * group_size
                stop = begin + group_size
                group_rewards = [int(correct) for correct, _ in scores[begin:stop]]
                n_correct = sum(group_rewards)
                total_correct += n_correct
                counts = by_task.setdefault(record.example.task, Counter())
                counts["groups"] += 1
                if n_correct == 0 or n_correct == group_size:
                    counts["all_correct" if n_correct else "all_wrong"] += 1
                    continue
                mixed += 1
                counts["mixed"] += 1
                if len(rewards) == target_mixed * group_size:
                    continue
                kept += 1
                counts["retained"] += 1
                prompts.extend(inputs[begin:stop])
                responses.extend(outputs[begin:stop])
                sampled_logps.extend(old_logps[j, :len(outputs[j])] for j in range(begin, stop))
                rewards.extend(group_rewards)
        if not rewards:
            empty_rounds += 1
            continue

        behavior = pad_sequence(sampled_logps, batch_first=True)
        with torch.no_grad():
            reference, _ = response_logps(ref, prompts, responses, pad_id)
            advantages = group_advantages(torch.tensor(rewards, device=device), group_size)
        tokens = sum(map(len, responses))
        for _ in range(min(2, steps - len(losses))):
            logps, mask = response_logps(model, prompts, responses, pad_id)
            loss = grpo_loss(logps, behavior, reference, mask, advantages, clip_epsilon, kl_beta)
            with torch.no_grad():
                ratios = (logps - behavior).exp()
                clipped_tokens += int(((ratios.sub(1).abs() > clip_epsilon) & mask).sum())
            losses.append(_update(model, optimizer, loss))
            optimized_tokens += tokens
            if on_step is not None:
                on_step(len(losses), model)

    return {
        "steps": len(losses), "requested_steps": steps, "group_budget": group_budget,
        "completion": "finished" if len(losses) == steps else "rollout budget exhausted",
        "groups": proposed, "mixed_groups": mixed, "retained_groups": kept,
        "empty_rounds": empty_rounds, "groups_by_task": {k: dict(v) for k, v in by_task.items()},
        "mixed_group_rate": mixed / proposed, "sampled_responses": proposed * group_size,
        "mean_reward": total_correct / (proposed * group_size),
        "format_validity": total_valid / (proposed * group_size),
        "sampled_tokens": sampled_tokens, "optimized_tokens": optimized_tokens,
        "mean_loss": sum(losses) / len(losses) if losses else None,
        "final_loss": losses[-1] if losses else None,
        "clip_fraction": clipped_tokens / optimized_tokens if optimized_tokens else None,
        "clip_epsilon": clip_epsilon, "kl_beta": kl_beta, "learning_rate": lr,
        "group_size": group_size, "mixed_groups_per_update_target": target_mixed,
    }
