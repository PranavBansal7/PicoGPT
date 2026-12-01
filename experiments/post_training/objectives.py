"""Completion-only objectives for the from-scratch MathNet language model."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F

from ..mathnet_6_6m.model import MathNetGPT


def _right_pad(
    rows: Sequence[Sequence[int]], pad_id: int, device: torch.device
) -> torch.Tensor:
    width = max(map(len, rows))
    values = [list(row) + [pad_id] * (width - len(row)) for row in rows]
    return torch.tensor(values, dtype=torch.long, device=device)


def response_logps(
    model: MathNetGPT,
    prompts: Sequence[Sequence[int]],
    responses: Sequence[Sequence[int]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-response-token log probabilities and a left-aligned boolean mask.

    Each response must contain its actual sampled tokens, through its first EOS
    if any. Padding is positional, so even a sampled pad token is scored.
    """
    if not prompts or len(prompts) != len(responses):
        raise ValueError("Expected one response per prompt in a non-empty batch")
    if any(len(row) == 0 for row in (*prompts, *responses)):
        raise ValueError("Prompts and responses must each contain at least one token")
    device = next(model.parameters()).device
    sequences = [list(p) + list(r) for p, r in zip(prompts, responses)]
    if max(map(len, sequences)) > model.config.block_size:
        raise ValueError("Prompt and response exceed the model's context window")
    input_ids = _right_pad(sequences, pad_id, device)
    logits, _ = model(input_ids[:, :-1])
    targets = _right_pad(responses, pad_id, device)
    offsets = torch.arange(targets.size(1), device=device)
    prompt_lengths = torch.tensor([len(p) for p in prompts], device=device)
    lengths = torch.tensor([len(r) for r in responses], device=device)
    mask = offsets[None, :] < lengths[:, None]
    # Logits at the last prompt position predict the first response token.
    positions = (prompt_lengths[:, None] - 1 + offsets).masked_fill(~mask, 0)
    rows = torch.arange(len(prompts), device=device)[:, None]
    distributions = logits[rows, positions].float().log_softmax(dim=-1)
    token_logps = distributions.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_logps.masked_fill(~mask, 0.0), mask


@torch.no_grad()
def sample_rollouts(
    model: MathNetGPT,
    prompts: Sequence[Sequence[int]],
    *,
    eos_id: int,
    pad_id: int,
    max_new_tokens: int,
    generator: torch.Generator | None = None,
    greedy: bool = False,
) -> tuple[list[list[int]], torch.Tensor]:
    """Sample from the full unit-temperature policy, returning tokens and old logps.

    Responses include the first EOS when emitted. A capped response is returned
    as generated. The old logps have the same alignment and shape as rescoring
    with response_logps. Greedy decoding is for reporting accuracy.
    """
    if not prompts or any(len(row) == 0 for row in prompts):
        raise ValueError("Rollouts need non-empty prompts")
    width = max(map(len, prompts))
    if max_new_tokens < 1 or width + max_new_tokens > model.config.block_size:
        raise ValueError("Generation budget must be positive and fit the model's context window")
    device = next(model.parameters()).device
    tokens = F.pad(_right_pad(prompts, pad_id, device), (0, max_new_tokens), value=pad_id)
    prompt_lengths = torch.tensor([len(row) for row in prompts], device=device)
    rows = torch.arange(len(prompts), device=device)
    active = torch.ones(len(prompts), dtype=torch.bool, device=device)
    lengths = torch.zeros_like(prompt_lengths)
    actions = torch.empty((len(prompts), max_new_tokens), dtype=torch.long, device=device)
    logps = torch.zeros(actions.shape, dtype=torch.float32, device=device)
    was_training = model.training
    model.eval()
    try:
        for step in range(max_new_tokens):
            # A causal decoder cannot attend to right padding after its last real token.
            logits, _ = model(tokens[:, : width + step])
            positions = prompt_lengths + step
            distribution = logits[rows, positions - 1].float().log_softmax(dim=-1)
            if greedy:
                next_ids = distribution.argmax(dim=-1)
            else:
                next_ids = torch.multinomial(
                    distribution.exp(), 1, generator=generator
                ).squeeze(1)
            actions[:, step] = next_ids
            logps[:, step] = distribution[rows, next_ids].masked_fill(~active, 0.0)
            tokens[rows, positions] = next_ids.masked_fill(~active, pad_id)
            lengths += active.long()
            active = active & next_ids.ne(eos_id)
            if not active.any():
                break
    finally:
        model.train(was_training)
    sampled = actions[:, : step + 1].tolist()
    responses = [row[:length] for row, length in zip(sampled, lengths.tolist())]
    return responses, logps[:, : step + 1]


def sft_loss(logps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Causal cross-entropy averaged over demonstrated response tokens."""
    return -logps.masked_fill(~mask, 0.0).sum() / mask.sum()


def dpo_loss(
    chosen_sums: torch.Tensor,
    rejected_sums: torch.Tensor,
    ref_chosen_sums: torch.Tensor,
    ref_rejected_sums: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """DPO on sequence log probabilities summed over each completion."""
    if beta <= 0:
        raise ValueError("DPO beta must be positive")
    policy_margin = chosen_sums - rejected_sums
    reference_margin = (ref_chosen_sums - ref_rejected_sums).detach()
    return -F.logsigmoid(beta * (policy_margin - reference_margin)).mean()


def group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Standardize within contiguous groups of responses to the same prompt."""
    if rewards.ndim != 1 or not rewards.numel() or group_size < 2 or rewards.numel() % group_size:
        raise ValueError("Expected complete groups of at least two scalar rewards")
    grouped = rewards.detach().float().reshape(-1, group_size)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    scale = grouped.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-8)
    return (centered / scale).flatten()


def grpo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.02,
) -> torch.Tensor:
    """Token-level clipped GRPO objective, averaged within each sampled response."""
    if not 0 < clip_epsilon < 1 or kl_beta < 0:
        raise ValueError("Expected 0 < clip_epsilon < 1 and non-negative kl_beta")
    if logps.shape != mask.shape or old_logps.shape != mask.shape or ref_logps.shape != mask.shape:
        raise ValueError("Policy, old and reference logps must align with the completion mask")
    if advantages.shape != (logps.size(0),):
        raise ValueError("Expected one group-relative advantage per response")
    ratio = (logps - old_logps.detach()).masked_fill(~mask, 0.0).exp()
    clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    advantages = advantages.detach()[:, None]
    surrogate = torch.minimum(ratio * advantages, clipped * advantages)
    # Sample-based KL(policy || reference). expm1 is accurate near equality.
    ref_over_policy = (ref_logps.detach() - logps).masked_fill(~mask, 0.0)
    kl = torch.expm1(ref_over_policy) - ref_over_policy
    token_loss = (kl_beta * kl - surrogate).masked_fill(~mask, 0.0)
    return (token_loss.sum(dim=1) / mask.sum(dim=1)).mean()
