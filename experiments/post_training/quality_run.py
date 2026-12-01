"""Fit validation-selected post-training branches, then evaluate frozen checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import platform
from pathlib import Path

import torch

from ..mathnet_6_6m.chat import load_chat_model
from .data import encode_tasks, evaluate_model
from .quality_data import quality_examples
from .report import summarize_evaluation
from .run import save_stage, sha256, timestamp, write_json
from .train import train_sft


BRANCHES = ("sft", "continued_sft", "dpo", "grpo")
RECIPE = dict(
    batch_size=24, group_size=8, max_new_tokens=4,
    warm_steps=240, warm_eval_every=60, branch_steps=48, branch_eval_every=12,
    warm_lr=3e-4, continued_lr=5e-5, dpo_lr=1e-5, dpo_beta=0.3, grpo_lr=1e-5,
)


def evaluation_sets(tokenizer, split, split_seed, wordings, eos):
    return {word: encode_tasks(tokenizer, quality_examples(split, split_seed, word), eos)
            for word in wordings}


class ValidationSelector:
    """Compare only genuine updates using identical decoding and validation examples."""

    def __init__(self, validation, tokenizer, decode, every):
        self.validation = validation
        self.tokenizer = tokenizer
        self.decode = decode
        self.every = every
        self.history = []
        self.best_score = None
        self.best_step = None
        self.weights = None

    def __call__(self, step, model):
        if step % self.every:
            return
        counts = {}
        for wording, data in self.validation.items():
            rows = evaluate_model(model, data, self.tokenizer, **self.decode)
            counts[wording] = sum(row["correct"] for row in rows)
        self.history.append(dict(step=step, correct=counts))
        score = (sum(counts.values()), min(counts.values()))
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.best_step = step
            self.weights = {name: t.detach().cpu().clone() for name, t in model.state_dict().items()}

    def restore(self, model, steps):
        if steps > 0 and (not self.history or self.history[-1]["step"] != steps):
            # A bounded rollout budget can finish before the next scheduled evaluation.
            self.every = 1
            self(steps, model)
        if self.weights is None:
            raise RuntimeError("No updated checkpoint qualified for validation selection")
        model.load_state_dict(self.weights)
        return {"selected_step": self.best_step, "validation": self.history}


def fit(base_run, out, seed, split_seed, device_name, threads):
    from .quality_dpo import train_quality_dpo
    from .quality_grpo import train_quality_grpo

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new or empty run directory: {out}")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model, tokenizer, eos, device = load_chat_model(base_run, None, device_name)
    tokenizer_path = base_run / "tokenizer.json"
    out.mkdir(parents=True, exist_ok=True)
    config = dict(RECIPE, seed=seed, split_seed=split_seed, threads=threads, device=str(device),
                  torch_version=str(torch.__version__), python=platform.python_version(),
                  checkpoint_sha256=sha256(base_run / "checkpoints" / "best.pt"),
                  tokenizer_sha256=sha256(tokenizer_path), base_run=str(base_run),
                  n_parameters=model.parameter_count)
    write_json(out / "config.json", config)
    train = evaluation_sets(tokenizer, "train", split_seed, ["train"], eos)["train"]
    validation = evaluation_sets(tokenizer, "validation", split_seed, ["standard", "validation_reworded"], eos)
    decode = dict(eos_id=eos, pad_id=eos, max_new_tokens=config["max_new_tokens"],
                  batch_size=config["batch_size"])
    results = {}
    ref = None
    for name in BRANCHES:
        print(f"Seed {seed}: fitting {name}", flush=True)
        warm = name == "sft"
        cadence = config["warm_eval_every"] if warm else config["branch_eval_every"]
        selector = ValidationSelector(validation, tokenizer, decode, cadence)
        if not warm:
            model = copy.deepcopy(ref).requires_grad_(True)
        start = timestamp(device)
        if name in ("sft", "continued_sft"):
            stats = train_sft(model, train, steps=config["warm_steps"] if warm else config["branch_steps"],
                              batch_size=config["batch_size"], lr=config["warm_lr"] if warm else config["continued_lr"],
                              seed=seed if warm else seed + 1, pad_id=eos, on_step=selector)
        elif name == "dpo":
            stats = train_quality_dpo(model, ref, train, tokenizer, steps=config["branch_steps"],
                                      lr=config["dpo_lr"], beta=config["dpo_beta"], seed=seed + 2,
                                      on_step=selector, **decode)
        else:
            stats = train_quality_grpo(model, ref, train, tokenizer, steps=config["branch_steps"],
                                       lr=config["grpo_lr"], seed=seed + 3, group_size=config["group_size"],
                                       on_step=selector, **decode)
        selection = selector.restore(model, stats["steps"])
        results[name] = dict(**selection, training=stats, seconds=timestamp(device) - start)
        save_stage(out, name, model, tokenizer_path)
        if warm:
            ref = model.eval().requires_grad_(False)
        write_json(out / "training.json", results)
        print(f"  selected update {selector.best_step} of {stats['steps']}; "
              f"validation counts {next(r['correct'] for r in selector.history if r['step'] == selector.best_step)}",
              flush=True)


def evaluate(out, device_name):
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    stats = json.loads((out / "training.json").read_text(encoding="utf-8"))
    if set(stats) != set(BRANCHES) or any(stats[k]["selected_step"] < 1 for k in BRANCHES):
        raise ValueError("Fit and select all four checkpoints before test evaluation")
    torch.set_num_threads(config["threads"])
    wordings = ["standard", "heldout", "fresh"]
    results = {}
    for name in BRANCHES:
        model, tokenizer, eos, _ = load_chat_model(out / name, None, device_name)
        data = evaluation_sets(tokenizer, "test", config["split_seed"], wordings, eos)
        results[name] = {}
        for word, records in data.items():
            rows = evaluate_model(model, records, tokenizer, eos_id=eos, pad_id=eos,
                                  max_new_tokens=config["max_new_tokens"], batch_size=config["batch_size"])
            results[name][word] = summarize_evaluation(rows)
        print(name, {word: results[name][word]["overall"]["n_correct"] for word in wordings}, flush=True)
    write_json(out / "evaluations.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    trainer = sub.add_parser("fit")
    trainer.add_argument("--base-run", type=Path, required=True)
    trainer.add_argument("--seed", type=int, default=1337)
    trainer.add_argument("--split-seed", type=int, default=1337)
    trainer.add_argument("--threads", type=int, default=4)
    evaluator = sub.add_parser("evaluate")
    for cmd in [trainer, evaluator]:
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.base_run, args.output, args.seed, args.split_seed, args.device, args.threads)
    else:
        evaluate(args.output, args.device)


if __name__ == "__main__":
    main()
