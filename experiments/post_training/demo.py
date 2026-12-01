"""Compare greedy continuations from PicoGPT's base and saved post-training stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..mathnet_6_6m.chat import load_chat_model, make_prompt
from .data import decode_response
from .objectives import sample_rollouts
from .run import sha256


def compare(base_run: Path, study: Path, question: str, device: str) -> None:
    if not question.strip():
        raise ValueError("Supply a non-empty --question.")
    config_path = study / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Study configuration missing at {config_path}.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    budget = config["max_new_tokens"]
    torch.set_num_threads(config["threads"])
    base_weights = base_run / "checkpoints" / "best.pt"
    if not base_weights.is_file():
        raise FileNotFoundError(f"Base checkpoint missing at {base_weights}.")
    if sha256(base_weights) != config["checkpoint_sha256"]:
        raise ValueError("The base checkpoint differs from the one recorded in the study.")

    print(f"Question   {json.dumps(question, ensure_ascii=True)}")
    print(f"\n{'Stage':15} Raw continuation ({budget}-token cap)")
    stages = [("base", base_run)]
    for name in ("sft", "continued_sft", "dpo", "grpo"):
        folder = study / name
        if (folder / "checkpoints" / "best.pt").is_file():
            stages.append((name, folder))
    for stage, folder in stages:
        tokenizer_path = folder / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer missing at {tokenizer_path}.")
        if sha256(tokenizer_path) != config["tokenizer_sha256"]:
            raise ValueError(f"The {stage} tokenizer differs from the study tokenizer.")
        model, tokenizer, eos_id, _ = load_chat_model(folder, None, device)
        prompt_ids = tokenizer.encode(make_prompt(question), add_special_tokens=False).ids
        if len(prompt_ids) + budget > model.config.block_size:
            raise ValueError(f"Prompt and completion need {len(prompt_ids) + budget} tokens "
                             f"and the model context holds {model.config.block_size}.")
        responses, _ = sample_rollouts(
            model, [prompt_ids], eos_id=eos_id, pad_id=eos_id, max_new_tokens=budget, greedy=True,
        )
        response = decode_response(tokenizer, responses[0], eos_id)
        display = json.dumps(response, ensure_ascii=True) if response else "<empty>"
        print(f"{stage:15} {display}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True, help="Original MathNet run with checkpoint and tokenizer")
    parser.add_argument("--study", type=Path, required=True, help="Study output with config.json and saved stage directories")
    parser.add_argument("--question", required=True, help="One question to use for all stages")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        compare(args.base_run, args.study, args.question, args.device)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
