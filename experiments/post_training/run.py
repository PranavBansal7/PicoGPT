"""Run a paired post-training study from one pretrained MathNet checkpoint."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

import torch

from experiments.mathnet_6_6m.chat import load_chat_model
from .data import encode_tasks, evaluate_model, pilot_groups
from .report import summarize_evaluation, summarize_pilot, write_report
from .tasks import make_tasks
from .train import collect_pairs, train_dpo, train_grpo, train_sft


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def save_stage(output, name, model, tokenizer_path):
    folder = output / name
    (folder / "checkpoints").mkdir(parents=True)
    torch.save({"model_state_dict": model.state_dict(), "run_config": {"model": model.export_config()}},
               folder / "checkpoints" / "best.pt")
    shutil.copyfile(tokenizer_path, folder / "tokenizer.json")


def run(args):
    if min(args.batch_size, args.group_size, args.sft_steps, args.branch_steps,
           args.max_new_tokens, args.threads) < 1:
        raise ValueError("Batch size, steps, thread count and generation length must be positive")
    if not 2 <= args.group_size <= args.batch_size:
        raise ValueError("Group size must be between 2 and batch size")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {args.output}")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model, tokenizer, eos_id, device = load_chat_model(args.base_run, None, args.device)
    # Right padding falls outside every scored response. This tokenizer has no pad token.
    pad_id = eos_id
    checkpoint = args.base_run / "checkpoints" / "best.pt"
    tokenizer_path = args.base_run / "tokenizer.json"
    if tokenizer.get_vocab_size() != model.config.vocab_size:
        raise ValueError("Tokenizer vocabulary size differs from the checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    base = copy.deepcopy(model).eval().requires_grad_(False)
    stages = {}
    diagnostics = {}
    skipped = {}
    generators = dict(eos_id=eos_id, pad_id=pad_id, batch_size=args.batch_size,
                      max_new_tokens=args.max_new_tokens)
    branch_opts = dict(steps=args.branch_steps, batch_size=args.batch_size, pad_id=pad_id)
    hyper = {"sft_lr": 3e-4, "continued_sft_lr": 5e-5, "dpo_lr": 5e-5, "grpo_lr": 5e-5,
             "dpo_beta": 0.1, "grpo_kl_beta": 0.02, "grpo_clip_epsilon": 0.2,
             "minimum_mixed_fraction": 0.1}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(hyper, checkpoint_sha256=sha256(checkpoint), tokenizer_sha256=sha256(tokenizer_path),
                  model=model.export_config(), n_parameters=model.parameter_count,
                  torch_version=str(torch.__version__), python=platform.python_version(),
                  device=str(device), hardware=(torch.cuda.get_device_name(device) if device.type == "cuda"
                                                else os.environ.get("PROCESSOR_IDENTIFIER") or platform.machine()))
    write_json(args.output / "config.json", config)

    def encoded(split, wording="standard"):
        return encode_tasks(tokenizer, make_tasks(split, args.split_seed, wording), eos_id)

    training, validation = encoded("train"), encoded("validation")
    if any(len(r.prompt_ids) + max(args.max_new_tokens, len(r.answer_ids)) > model.config.block_size
           for r in training + validation):
        raise ValueError("Prompt and completion exceed the model context")
    costs = {"base": 0.0}
    print(f"SFT: {len(training)} prompts, {args.sft_steps} updates on {device}", flush=True)
    start = timestamp(device)
    diagnostics["sft"] = train_sft(model, training, steps=args.sft_steps, batch_size=args.batch_size,
                                   lr=hyper["sft_lr"], seed=args.seed, pad_id=pad_id)
    costs["sft"] = timestamp(device) - start
    save_stage(args.output, "sft", model, tokenizer_path)
    # The reference stays fixed for pair collection and all subsequent branches.
    ref = model.eval().requires_grad_(False)

    start = timestamp(device)
    groups, pilot_tokens = pilot_groups(ref, validation, tokenizer, group_size=args.group_size,
                                        seed=args.seed + 1, **generators)
    pilot = summarize_pilot(groups)
    eligible = [task for task, metrics in pilot["by_task"].items()
                if metrics["mixed_fraction"] >= hyper["minimum_mixed_fraction"]]
    pilot_seconds = timestamp(device) - start
    common_seconds = costs["sft"] + pilot_seconds
    diagnostics["pilot"] = dict(**pilot, eligible=eligible, sampled_tokens=pilot_tokens, seconds=pilot_seconds)
    write_json(args.output / "pilot_groups.json", groups)
    print(f"Validation pilot: {pilot['by_task']}. Eligible tasks: {eligible}", flush=True)
    pool = [item for item in training if item.example.task in eligible]

    def new_policy():
        return copy.deepcopy(ref).requires_grad_(True).eval()

    if pool:
        print("Training continued SFT", flush=True)
        policy = new_policy()
        start = timestamp(device)
        diagnostics["continued_sft"] = train_sft(policy, pool, lr=hyper["continued_sft_lr"],
                                                 seed=args.seed + 2, **branch_opts)
        costs["continued_sft"] = common_seconds + timestamp(device) - start
        save_stage(args.output, "continued_sft", policy, tokenizer_path)

        print("Collecting DPO pairs", flush=True)
        policy = new_policy()
        start = timestamp(device)
        pairs, collection = collect_pairs(ref, pool, tokenizer, group_size=args.group_size,
                                          seed=args.seed + 3, **generators)
        collection_seconds = timestamp(device) - start
        diagnostics["pair_collection"] = dict(**collection, seconds=collection_seconds)
        write_json(args.output / "pairs.json", [
            dict(key=p.record.example.key, chosen=p.chosen_ids, rejected=p.rejected_ids) for p in pairs])
        if pairs:
            print(f"Training DPO on {len(pairs)} pairs", flush=True)
            start = timestamp(device)
            diagnostics["dpo"] = train_dpo(policy, ref, pairs, lr=hyper["dpo_lr"],
                                            beta=hyper["dpo_beta"], seed=args.seed + 4, **branch_opts)
            costs["dpo"] = common_seconds + collection_seconds + timestamp(device) - start
            save_stage(args.output, "dpo", policy, tokenizer_path)
        else:
            skipped["dpo"] = "No mixed-reward training groups in the fixed collection."

        print("Training GRPO", flush=True)
        policy = new_policy()
        start = timestamp(device)
        diagnostics["grpo"] = train_grpo(
            policy, ref, pool, tokenizer, steps=args.branch_steps, group_size=args.group_size,
            seed=args.seed + 5, lr=hyper["grpo_lr"], kl_beta=hyper["grpo_kl_beta"],
            clip_epsilon=hyper["grpo_clip_epsilon"], **generators)
        costs["grpo"] = common_seconds + timestamp(device) - start
        save_stage(args.output, "grpo", policy, tokenizer_path)
    else:
        skipped.update({k: "No task met the validation pilot threshold."
                        for k in ("continued_sft", "dpo", "grpo")})

    write_json(args.output / "training.json", {"stages": diagnostics, "skipped": skipped})
    print("Evaluating frozen checkpoints on standard and held-out wording", flush=True)
    standard, transfer = encoded("test"), encoded("test", "heldout")
    for stage, cumulative_seconds in costs.items():
        if stage == "base":
            policy = base
        else:
            policy, _, _, _ = load_chat_model(args.output / stage, None, str(device))
        rows = evaluate_model(policy, standard, tokenizer, **generators)
        rows += evaluate_model(policy, transfer, tokenizer, transfer=True, **generators)
        summary = summarize_evaluation(rows)
        stages[stage] = dict(evaluation=summary, cumulative_seconds=cumulative_seconds, device=str(device))
        print(f"  {stage}: {summary['overall']['n_correct']}/{summary['overall']['n']} standard,"
              f" {summary['transfer']['n_correct']}/{summary['transfer']['n']} reworded", flush=True)
    write_json(args.output / "evaluations.json", stages)
    write_report(args.output, stages, pilot=pilot, seed=args.seed)
    print(f"Report: {args.output / 'results.md'}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-run", required=True, type=Path, help="Directory with checkpoints/best.pt and tokenizer.json")
    p.add_argument("--output", required=True, type=Path, help="New or empty run directory")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--threads", type=int, default=4, help="CPU intra-op threads")
    p.add_argument("--seed", type=int, default=1337, help="Post-training and sampling seed")
    p.add_argument("--split-seed", type=int, default=1337, help="Keep fixed to compare training seeds on the same pairs")
    p.add_argument("--sft-steps", type=int, default=160)
    p.add_argument("--branch-steps", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
