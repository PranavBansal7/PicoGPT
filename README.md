# PicoGPT

PicoGPT is a 6.62M-parameter decoder-only language model built in PyTorch. The project follows one model from transformer fundamentals through MathNet pretraining, attention and KV-cache benchmarks, and a three-seed comparison of supervised fine-tuning (SFT), direct preference optimization (DPO), and group relative policy optimization (GRPO).

The pretrained model reached **6.495 held-out perplexity** on MathNet problems and solutions. On a separate digit benchmark, **DPO and GRPO each averaged 80.7% exact-answer accuracy** on standard prompts, alongside **81.3% for continued SFT**. On fresh wording the scores were 75.7%, 75.0%, and 76.0%, respectively. The shared SFT starting point already solved 80.3% of the standard prompts.

[Quickstart](#quickstart) · [MathNet pretraining](#mathnet-pretraining) · [Post-training experiments](#post-training-with-verifiable-rewards) · [Detailed run results](#detailed-run-results) · [Repository map and tests](#repository-map-and-tests)

## Quickstart

Use Python 3.10 or newer. The published checkpoint runs on CPU. From a fresh virtual environment, install the packages for the local demos and post-training study.

```sh
git clone https://github.com/PranavBansal7/PicoGPT.git
cd PicoGPT
python -m pip install torch numpy tokenizers matplotlib
```

Download the matching `checkpoints/best.pt` and `tokenizer.json` from the 16,100-step run folder. Place them at `runs/reference/checkpoints/best.pt` and `runs/reference/tokenizer.json` under the repository root. These paths work with the MathNet demo and post-training commands. The separate 1.39 GB `pico_session_export.tar.gz` contains the two 4,100-step ablation runs and their decode benchmarks. Its SHA-256 is `a94cf611e4bee7f3ab33a68a34444f74f8d78e99a1fbdae83d002cf70cefb25d`. [16,100-step weights and tokenizer](https://drive.google.com/drive/folders/1gIJkvkLA9CMM9Kkx26SWCHGMLq2xdNle) · [Ablation and data archive](https://drive.google.com/drive/folders/1p3RGG7HFzLCC6nLq5nVs9rKWHvk538Tf?usp=sharing)

Run these from the repository root, using a Python environment with PyTorch, NumPy and `tokenizers`. Use `--top-k 1` for greedy decoding. The terminal demo accepts `:help`, `:settings`, `:new`, and `:quit`. Each question starts a fresh problem-to-solution prompt. Generation stops on EOS or at the requested length, and a fluent continuation can still give a wrong answer.

```sh
python -m experiments.mathnet_6_6m.chat --run-dir runs/reference --question "Solve for x: 3x - 5 = 16." --top-k 1 --max-new-tokens 96
python -m experiments.mathnet_6_6m.demo_chat --run-dir runs/reference --device cpu --max-new-tokens 96
```

## MathNet pretraining

PicoGPT's MathNet model learns to continue a text problem with a solution. The checkpoint used for post-training has six decoder blocks, width 256, eight query heads, a 256-token context and **6,622,464 trainable parameters**. It uses rotary position embeddings on queries and keys, causal scaled-dot-product attention, pre-layer RMS normalization, a 960-channel feed-forward layer and tied input/output embeddings. The architecture study also implements LayerNorm and grouped-query attention. [Model](experiments/mathnet_6_6m/model.py) · [Variant definitions](experiments/mathnet_6_6m/variants.py)

```mermaid
flowchart LR
    ids["8,192-token BPE"] --> embed["Token embeddings"]
    embed --> attn["Causal attention with RoPE"]
    attn --> mlp["GELU feed-forward"]
    mlp -->|next residual block| attn
    mlp --> norm["Final normalization"]
    norm --> head["Tied vocabulary projection"]
```

Each of the six blocks has a residual connection around attention and around the feed-forward layer. The reference model uses multi-head attention (MHA). The grouped-query attention (GQA) variant shares each key/value head across four query heads. During decoding the prompt fills the cache, then each generated token contributes one new key and value per layer.

### Data and splits

The preparer reads 27,817 source rows from the pinned `all` configuration of MathNet. It retains solved problems with nonempty text, replaces attached-image references with an image token, and joins the available solutions into one document. It hashes each provenance group with seed 13337 into an 80/10/10 partition. The grouping key uses the source booklet when available, then country and competition, then record ID. The byte-level BPE tokenizer learns its 8,192 tokens exclusively from the training partition. The split manifest records the source IDs, and the metadata records the tokenizer hash and source revision. Check the dataset card and source competition rights before redistributing text. [Pinned MathNet release](https://huggingface.co/datasets/ShadenA/MathNet/tree/33e6b3bc254e6f0f0c1479b4252f5e9dd551d56c) · [Preparation code](experiments/mathnet_6_6m/prepare_data.py)

| Internal split | Usable documents | Tokens |
| --- | ---: | ---: |
| Train | 19,934 | 12,851,747 |
| Validation | 2,662 | 1,906,401 |
| Test | 1,686 | 1,213,495 |

### Reference checkpoint and architecture comparison

The reference run reached **16,100 updates**. Its saved metadata records a Tesla T4 and a bfloat16 autocast configuration. Best validation loss was **1.84157** (perplexity **6.30644**). Internal test loss was **1.87108** (perplexity **6.49528**). The test samples 500 batches of 16 windows of 256 tokens (2,048,000 target positions), so positions in the smaller test buffer can recur. These metrics describe next-token prediction on an internal MathNet split. Answer accuracy is measured separately in the digit experiments.

In the architecture comparison, each variant has 6,622,464 parameters. GQA reduces the number of key/value heads from eight to two and saves 98,304 attention weights per block. Increasing MLP width from 960 to 1,152 channels restores the parameter budget. The two completed runs below have the same training data, optimizer schedule, sequence length, 4,100 updates and seed (1337). The change covers both normalization and attention.

| Variant | Best validation loss | Test loss | Test perplexity | Top-1 token accuracy |
| --- | ---: | ---: | ---: | ---: |
| Post-LN LayerNorm + MHA (`post_ln_mha`) | 2.34068 | 2.34940 | 10.47929 | 47.37% |
| Pre-LN RMSNorm + GQA (`pre_rms_gqa`) | 2.22066 | 2.23694 | 9.36461 | 49.61% |

The implemented `pre_ln_mha` and `pre_rms_mha` configurations complete the design, with no recorded 4,100-update test result for either. The 16,100-update checkpoint predates the explicit variant labels. Its separate training budget is why its metrics appear above the comparison table.

### KV-cache benchmark

The decoder caches keys and values per layer and reprocesses the latest context window once the cache fills. On the seed-1337 GQA checkpoint, greedy cache-on and cache-off decoding emitted identical sequences for all three prompt lengths. The table shows median latency for 128 generated tokens on a Tesla T4 over ten trials and additional peak GPU memory. Caching reduced short-prompt peak memory. Median latency was similar or higher with caching in these runs. The maximum absolute logit differences in the cache checks were 1.91e−5 for the reference checkpoint and at most 1.24e−5 for the compared variants (tolerance 2e−4). [Decode benchmark](experiments/mathnet_6_6m/benchmark_decode.py)

| Prompt tokens | Cache off | Cache on | Peak MB off | Peak MB on |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.8314 s | 0.9372 s | 11.30 | 1.35 |
| 128 | 0.8427 s | 0.9315 s | 17.21 | 5.26 |
| 256 | 0.7970 s | 0.7989 s | 17.31 | 18.88 |

### Reproduce a pretraining run

For Colab, select a GPU runtime in the notebook, mount Drive, and run its cells in order. Prepared data and run artifacts go under `MyDrive/PicoGPT_MathNet/`. For the command-line path, install a suitable PyTorch build and the experiment dependencies, then use a fresh run directory for each variant and seed. [Colab notebook](experiments/mathnet_6_6m/mathnet_6_6m_colab.ipynb) · [GPU experiment dependencies](experiments/mathnet_6_6m/requirements-colab.txt)

```sh
python -m pip install -r experiments/mathnet_6_6m/requirements-colab.txt
python -m experiments.mathnet_6_6m.prepare_data --output-dir runs/mathnet-data
python -m experiments.mathnet_6_6m.train --data-dir runs/mathnet-data --run-dir runs/pre_rms_gqa_seed1337 --variant pre_rms_gqa --seed 1337 --epochs 41 --steps-per-epoch 100
python -m experiments.mathnet_6_6m.evaluate --data-dir runs/mathnet-data --run-dir runs/pre_rms_gqa_seed1337
python -m experiments.mathnet_6_6m.benchmark_decode --run-dir runs/pre_rms_gqa_seed1337 --prompt-tokens 128 --new-tokens 128 --trials 10
python -m experiments.mathnet_6_6m.generate --run-dir runs/pre_rms_gqa_seed1337
python -m experiments.mathnet_6_6m.report --run-dir runs/pre_rms_gqa_seed1337
```

Each logical epoch contains 100 optimizer updates. The standard run uses 16 sequences × 4 gradient-accumulation steps, or 64 sequences per update and 67,174,400 target tokens over 4,100 updates. AdamW uses β=(0.9, 0.95), weight decay 0.1, 200 warmup steps to 3e−4 and cosine decay to 3e−5. The preparer writes `train.bin`, `validation.bin`, `test.bin`, the manifest, metadata and tokenizer. The trainer saves configuration, metrics, summaries, best/last/periodic checkpoints and a half-precision export. The trainer selects `checkpoints/best.pt` by validation loss. The evaluator scores it and writes `test_results.json` once. The report command writes the loss/perplexity plot and a local `RESULTS.md`. The decode command writes `decode_benchmark.json`. Give that file a prompt-length-specific name before running the next length to preserve all three measurements.

For interrupted training, supply `--resume runs/pre_rms_gqa_seed1337/checkpoints/last.pt` with the same data, model variant, seed, schedule and training options. The current checkpoint format stores optimizer, scaler, model, Torch CPU/CUDA RNG and batch-sampler RNG state. To extend a 4,100-update run to 8,200 total updates, use `--epochs 82 --steps-per-epoch 100 --schedule-total-steps 8200` with `--resume`. The extension changes the remaining learning-rate schedule. [Trainer](experiments/mathnet_6_6m/train.py) · [Held-out evaluator](experiments/mathnet_6_6m/evaluate.py)

## Post-training with verifiable rewards

Can direct preference optimization (DPO) or group relative policy optimization (GRPO) match continued supervised fine-tuning (SFT) on a model this small? Both studies start with the 16,100-step MathNet checkpoint and its original tokenizer. They compare full-model updates in PyTorch. SFT trains on the gold answer and EOS. DPO learns from verified pairs of preferred and rejected completions. GRPO samples the current policy and uses a binary correctness reward, making it an instance of reinforcement learning with verifiable rewards (RLVR). All trainers disable dropout. [Training objectives](experiments/post_training/objectives.py)

### Tasks and scoring

The benchmark has 45 unordered pairs of distinct digits. A seeded partition assigns 25 pairs to training, 10 to validation and 10 to testing. Both orders, all tasks and every wording of a given pair stay in the same partition. Per wording, the test contains 40 prompts to copy the first or second digit, 40 to select the larger or smaller digit and 20 to add them. The verifier trims surrounding ASCII whitespace and accepts one canonical ASCII integer. Exact correctness earns one reward point. An integer with the wrong value earns zero and counts as a valid format. Every checkpoint gets one greedy generation of up to four tokens per test prompt. [Task generator and verifier](experiments/post_training/tasks.py)

### Validation-selected comparison

The follow-up trains on 1,000 prompts from 250 training questions in four wordings. Each seed's branches start from the same SFT checkpoint. The warm-start trainer evaluates every 60 updates through step 240, and each branch evaluates every 12 updates through a maximum of 48. Checkpoint selection counts correct answers on 100 standard and 100 validation-only reworded prompts. Ties favor the higher score on the weaker wording, then the earlier update.

| Branch | Learning signal |
| --- | --- |
| Continued SFT | Additional supervised updates on the training prompts and gold responses. |
| DPO | Two offline pairs per training prompt, both with the verified gold answer as the preferred response. One rejection is a plausible wrong integer sampled from SFT when available, or the other operand or a neighboring sum. The second repeats the gold answer to teach stopping. Both must fail the verifier. DPO learns a sequence-level preference margin relative to frozen SFT. |
| GRPO | Groups of eight fresh completions sampled at unit temperature. Groups with both reward values provide relative advantages. Each collected batch retains up to two such groups for up to two clipped updates with a KL penalty to frozen SFT. The finite rollout budget caps sampling cost. |

The table gives mean exact-answer accuracy over training seeds 1337, 2026 and 4242, with split seed 1337 held fixed. The original held-out wording had already been examined in the first study. The fresh wording was reserved for this follow-up.

| Checkpoint | Standard | Original held-out wording | Fresh wording | Standard copy | Standard comparison | Standard addition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT starting checkpoint | 80.3% | 64.7% | 74.7% | 100.0% | 93.3% | 15.0% |
| Continued SFT | 81.3% | 68.7% | 76.0% | 100.0% | 95.0% | 16.7% |
| DPO | 80.7% | 66.0% | 75.7% | 100.0% | 94.2% | 15.0% |
| GRPO | 80.7% | 66.0% | 75.0% | 100.0% | 93.3% | 16.7% |

Both preference methods met the target set before test evaluation, coming within three percentage points of continued SFT on both standard and fresh wording. Copying and comparison account for 80 of the 100 questions. The same ten test pairs recur across seeds, so seed-to-seed variation measures training and sampling sensitivity on this split.

| Seed | Continued SFT, standard / fresh | DPO, standard / fresh | GRPO, standard / fresh | GRPO groups retained / sampled | Training record and raw answers |
| --- | ---: | ---: | ---: | ---: | --- |
| 1337 | 80 / 75 | 80 / 76 | 80 / 76 | 42 / 258 | [Run](experiments/post_training/quality_results/seed1337/run.json) · [Predictions](experiments/post_training/quality_results/seed1337/predictions.jsonl) |
| 2026 | 82 / 83 | 84 / 84 | 83 / 83 | 16 / 288 | [Run](experiments/post_training/quality_results/seed2026/run.json) · [Predictions](experiments/post_training/quality_results/seed2026/predictions.jsonl) |
| 4242 | 82 / 70 | 78 / 67 | 79 / 66 | 47 / 165 | [Run](experiments/post_training/quality_results/seed4242/run.json) · [Predictions](experiments/post_training/quality_results/seed4242/predictions.jsonl) |

Each seed has 100 test questions per wording. Each run record includes validation history, selected updates, model and tokenizer hashes, hyperparameters, timings and token counts. GRPO seed 2026 exhausted its rollout budget after 24 optimizer updates. Its validation-selected checkpoint came from update 12.

### First study with sampled preference pairs

The first experiment used one training wording, 160 SFT updates and 48 updates per branch. A validation pilot sampled eight completions per prompt. A task qualified for all branches when at least 10% of its validation groups contained both correct and incorrect answers. Continued SFT reused demonstrations for the qualifying tasks. Offline DPO drew one pair from each mixed training group, favoring a wrong integer as the rejection. Online GRPO scored fresh groups with the same verifier. All branches were tested on the full task set. With zero collected pairs, the runner skips DPO. With zero eligible tasks, it retains the base and initial SFT evaluations.

| Checkpoint | Standard | Reworded | Valid integer on standard | Mean cumulative CPU time |
| --- | ---: | ---: | ---: | ---: |
| Pretrained MathNet | 0.0% | 0.0% | 0.0% | 0 s |
| SFT | 79.7% | 31.7% | 100.0% | 34.4 s |
| Continued SFT | 80.7% | 37.0% | 100.0% | 45.7 s |
| DPO | 69.3% | 34.0% | 95.0% | 56.5 s |
| GRPO | 78.0% | 33.0% | 100.0% | 48.3 s |

The base score measures whether the pretrained model produced a bare integer within four tokens. It often began explaining the answer. For seeds 1337, 2026 and 4242, DPO obtained 25, 34 and 19 pairs, and scored 58, 78 and 72 correct on standard wording, respectively. Of 72 online GRPO groups per seed, 11, 13 and 10 contained both rewards. At seed 1337, DPO answered “Which digit is larger, 4 or 9?” with `9999`. The follow-up changed the wording mix, preference coverage, optimization settings and checkpoint selection together, so the measured improvement cannot be attributed to any one change.

Each branch's cumulative CPU time includes its shared SFT and pilot, its own updates and any rollout collection. Checkpoint writes, test evaluation and pretraining are outside these timers. Each seed directory contains configurations, raw evaluations, sampled preference pairs, pilot rewards, training diagnostics and a cost plot. [Seed 1337](experiments/post_training/results/seed1337/) · [Seed 2026](experiments/post_training/results/seed2026/) · [Seed 4242](experiments/post_training/results/seed4242/)

### Run post-training and compare answers

Run from the repository root with PyTorch, NumPy, `tokenizers` and Matplotlib. Place the matching reference files at `runs/reference/checkpoints/best.pt` and `runs/reference/tokenizer.json`. Choose a new or empty output directory for each fit. The recorded runs used CPU, four intra-op threads and batch size 24.

```sh
python -m experiments.post_training.quality_run fit --base-run runs/reference --output runs/quality-1337 --seed 1337 --split-seed 1337 --device cpu
python -m experiments.post_training.quality_run evaluate --output runs/quality-1337 --device cpu
python -m experiments.post_training.demo --base-run runs/reference --study runs/quality-1337 --question "Which digit is larger, 2 or 7?"
```

Repeat fit and evaluation with training seeds 2026 and 4242 and their corresponding output paths. Keep the split seed fixed to reproduce the comparison. After evaluating all three seeds, export their predictions, JSON run records and a local `results.md`. The second command runs the first study for one seed. Repeat it with the two other seeds and distinct output directories for the original three-seed comparison.

```sh
python -m experiments.post_training.quality_report --output runs/quality-report runs/quality-1337 runs/quality-2026 runs/quality-4242
python -m experiments.post_training.run --base-run runs/reference --output runs/digit-study-1337 --seed 1337 --split-seed 1337 --device cpu
```

The first-study runner exposes `--sft-steps`, `--branch-steps`, `--batch-size`, `--group-size`, `--max-new-tokens` and `--threads`. Batch size counts demonstrations for SFT, pairs for DPO and sequences for rollouts. The demo accepts either study's output directory and checks the base checkpoint and tokenizer hashes before decoding the same question with every available model.

## Detailed run results

<details>
<summary>Validation-selected study: all wordings, tasks, and selected updates</summary>

Each per-seed score is out of 100. Task percentages are means across the three training seeds.

| Training seed | Method | Standard | Original held-out wording | Fresh wording |
| --- | --- | --- | --- | --- |
| 1337 | SFT | 80 | 63 | 76 |
| 1337 | Continued SFT | 80 | 67 | 75 |
| 1337 | DPO | 80 | 66 | 76 |
| 1337 | GRPO | 80 | 67 | 76 |
| 2026 | SFT | 83 | 69 | 83 |
| 2026 | Continued SFT | 82 | 72 | 83 |
| 2026 | DPO | 84 | 70 | 84 |
| 2026 | GRPO | 83 | 70 | 83 |
| 4242 | SFT | 78 | 62 | 65 |
| 4242 | Continued SFT | 82 | 67 | 70 |
| 4242 | DPO | 78 | 62 | 67 |
| 4242 | GRPO | 79 | 61 | 66 |

| Task | Questions per wording | Method | Standard | Original held-out wording | Fresh wording |
| --- | --- | --- | --- | --- | --- |
| copy | 40 | SFT | 100.0% | 61.7% | 100.0% |
| copy | 40 | Continued SFT | 100.0% | 70.8% | 100.0% |
| copy | 40 | DPO | 100.0% | 65.0% | 100.0% |
| copy | 40 | GRPO | 100.0% | 65.8% | 99.2% |
| compare | 40 | SFT | 93.3% | 91.7% | 80.0% |
| compare | 40 | Continued SFT | 95.0% | 92.5% | 82.5% |
| compare | 40 | DPO | 94.2% | 91.7% | 82.5% |
| compare | 40 | GRPO | 93.3% | 90.8% | 81.7% |
| add | 20 | SFT | 15.0% | 16.7% | 13.3% |
| add | 20 | Continued SFT | 16.7% | 16.7% | 15.0% |
| add | 20 | DPO | 15.0% | 16.7% | 13.3% |
| add | 20 | GRPO | 16.7% | 16.7% | 13.3% |

Selected update / updates completed. The warm start is shared within each seed.

| Seed | SFT | Continued SFT | DPO | GRPO |
| --- | --- | --- | --- | --- |
| 1337 | 180/240 | 36/48 | 12/48 | 36/48 |
| 2026 | 240/240 | 12/48 | 12/48 | 12/24 |
| 4242 | 120/240 | 36/48 | 12/48 | 12/48 |

| Seed | DPO prompts | DPO pairs | Sampled numeric negatives | GRPO groups sampled | Mixed groups | Mixed groups retained |
| --- | --- | --- | --- | --- | --- | --- |
| 1337 | 1000 | 2000 | 16 | 258 | 46 | 42 |
| 2026 | 1000 | 2000 | 10 | 288 | 16 | 16 |
| 4242 | 1000 | 2000 | 48 | 165 | 53 | 47 |

</details>

<details>
<summary>First study: scores, task breakdowns, and rollout pilots for every seed</summary>

Copy, comparison and addition have 40, 40 and 20 questions respectively for each wording. The task columns below give correct counts in that order. Each pair of aggregate columns gives standard / reworded scores.

| Seed | Stage | Correct out of 100 | Valid integers out of 100 | Standard tasks | Reworded tasks | Cumulative CPU s |
| ---: | --- | ---: | ---: | --- | --- | ---: |
| 1337 | Pretrained | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0.00 |
| 1337 | SFT | 83 / 29 | 100 / 100 | 40 / 40 / 3 | 10 / 15 / 4 | 36.10 |
| 1337 | Continued SFT | 83 / 33 | 100 / 100 | 40 / 40 / 3 | 11 / 18 / 4 | 47.55 |
| 1337 | DPO | 58 / 27 | 94 / 90 | 33 / 23 / 2 | 10 / 15 / 2 | 60.06 |
| 1337 | GRPO | 80 / 26 | 100 / 100 | 40 / 40 / 0 | 7 / 15 / 4 | 49.13 |
| 2026 | Pretrained | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0.00 |
| 2026 | SFT | 78 / 31 | 100 / 100 | 40 / 38 / 0 | 9 / 19 / 3 | 39.81 |
| 2026 | Continued SFT | 78 / 38 | 100 / 100 | 40 / 38 / 0 | 14 / 22 / 2 | 51.26 |
| 2026 | DPO | 78 / 39 | 97 / 94 | 40 / 38 / 0 | 15 / 21 / 3 | 62.04 |
| 2026 | GRPO | 76 / 32 | 100 / 100 | 40 / 36 / 0 | 11 / 20 / 1 | 53.51 |
| 4242 | Pretrained | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0.00 |
| 4242 | SFT | 78 / 35 | 100 / 100 | 40 / 37 / 1 | 14 / 20 / 1 | 27.29 |
| 4242 | Continued SFT | 81 / 40 | 100 / 100 | 40 / 40 / 1 | 18 / 21 / 1 | 38.16 |
| 4242 | DPO | 72 / 36 | 94 / 100 | 39 / 33 / 0 | 17 / 19 / 0 | 47.41 |
| 4242 | GRPO | 78 / 41 | 100 / 100 | 40 / 37 / 1 | 20 / 20 / 1 | 42.23 |

Eight completions per validation prompt. A mixed group contains both a correct and an incorrect response.

| Seed | Task | Mixed groups | All correct | All incorrect |
| ---: | --- | ---: | ---: | ---: |
| 1337 | add | 3 | 1 | 16 |
| 1337 | compare | 6 | 26 | 8 |
| 1337 | copy | 1 | 39 | 0 |
| 2026 | add | 2 | 0 | 18 |
| 2026 | compare | 10 | 20 | 10 |
| 2026 | copy | 0 | 40 | 0 |
| 4242 | add | 1 | 0 | 19 |
| 4242 | compare | 7 | 24 | 9 |
| 4242 | copy | 0 | 40 | 0 |

</details>

## Repository map and tests

| Location | What to explore |
| --- | --- |
| [foundations](foundations/) | Gradient descent, hand-derived backpropagation, weight initialization, activations and training diagnostics. |
| [data](data/) | Teaching implementations of BPE merges, vocabulary building and shifted next-token batches. The scaled experiment fits its own byte-level BPE tokenizer. |
| [model](model/) | Standalone PyTorch exercises for embeddings, attention, normalization, transformer blocks and caching. |
| [train.py](train.py) and [generate.py](generate.py) | Teaching interfaces for AdamW training and character-level sampling. Their dependencies are listed in [the original requirements file](requirements%20%281%29.txt). |
| [MathNet experiment](experiments/mathnet_6_6m/) | Scaled model, data preparation, training, evaluation, decoding benchmark and Colab notebook. |
| [Post-training experiment](experiments/post_training/) | Task generation, completion-only objectives, online sampling, training branches and checkpoint comparison. |

Run the experimental test suites from the repository root. They check parameter matching, cached versus full logits, EOS termination, operand-pair splits, reward verification, loss masking, DPO preferences, GRPO rollouts and validation checkpoint selection.

```sh
python -m unittest discover -s experiments -t .
```

The original project declares its code MIT-licensed. The repository does not include a separate license file. MathNet data is subject to the dataset and source competition terms.
