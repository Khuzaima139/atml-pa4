# ATML PA4: Efficient Language Models

Code for Programming Assignment 4 of EE-5102/CS-6304 Advanced Topics in Machine Learning (Fall 2026).

| Task | Topic |
| --- | --- |
| Task 1 | Model compression: pruning and quantization of Qwen2.5-1.5B |
| Task 2 | Exact and efficient attention, associative recall, and KV-cache compression |
| Task 3 | Draft-model distillation for speculative decoding |

## Setup (Mac)

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/env_check.py
.venv/bin/python -m pytest -q
```

## Data

```bash
.venv/bin/python scripts/prepare_data.py
```

It clones the course data repository at a pinned commit, runs its public preparation with the source revisions in `data_lock/local_source_revisions.json`, and checks content hashes against `data_lock/public_assets.json`.

## Dependency pins

| File | Use |
| --- | --- |
| `requirements.txt` | Mac environment (Python 3.11): direct requirements, including `lm_eval==0.4.13` and the packages its installation added |
| `requirements-kaggle.txt` | Kaggle: installed with `pip install -r requirements-kaggle.txt -c constraints.txt`, where `constraints.txt` pins the preinstalled torch, which stays unchanged |
| `requirements-lock.txt` | Full `pip freeze` of the Mac environment |

Hugging Face downloads use `HF_HUB_DISABLE_XET=1`.

## Task 1: pruning and quantization of Qwen2.5-1.5B

Model: `Qwen/Qwen2.5-1.5B` at the revision locked in `task1/config.py`, FP16. Conditions (`task1/config.py`): FP16; P1 magnitude and P2 Wanda pruning at 25/50/75%; P3 Wanda with a block-level OWL-style allocation at 50/75%; 2:4 Wanda at 50%; Q1 round-to-nearest and Q2 AWQ-style group-wise asymmetric quantization (group 128) at 8/4/3 bits; Q3 mixed precision at the Q2 INT4 and INT3 packed-byte budgets.

### Data

`scripts/prepare_data.py` (above) produces the locked files used by Task 1: 128 C4 calibration sequences and 32 C4 development sequences of 512 tokens, WikiText-2 test and C4 validation windows (50,000 scored tokens each) and 2,000 HellaSwag validation IDs. Calibration, probes and allocation selection read only the calibration and development files; the held-out files are refused inside these steps (`task1.data.forbid_held_out`).

| Source | Pin | sha256 |
| --- | --- | --- |
| Course data repository | commit `6a0a9ec9da7ef3d313ee3036cfec493886723644` (`data_lock/public_assets.json`) | |
| C4 calibration `data/public_locked/c4_calibration_locked.jsonl.gz` (128 sequences, `en` train split) | `allenai/c4` revision `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`; data repository commit above | decompressed `eaa0452a7b6830b665debecc5df6960876bc7d3ad89ced339bcfc85fa4db6fe3` |
| C4 development `data/public_locked/c4_development_locked.jsonl.gz` (32 sequences, `en` train split) | `allenai/c4` revision `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`; data repository commit above | decompressed `85b71a7beeaaf06ea84d99510b4414f50d3a9fc3ddee6c15c1f52c2be3d5f7e2` |
| WikiText-2 test windows `data/public_locked/wikitext2_test_windows_locked.jsonl.gz` (437 windows, 50,000 scored tokens, `wikitext-2-raw-v1` test split) | `Salesforce/wikitext` revision `b08601e04326c79dfdd32d625aee71d232d685c3`; data repository commit above | decompressed `879b5c741918fa58f5ce929e61a0ac83e4acf97d368d3a4f1b456e711fc560b3` |
| C4 validation windows `data/public_locked/c4_validation_windows_locked.jsonl.gz` (177 windows, 50,000 scored tokens, `en` validation split) | `allenai/c4` revision `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`; data repository commit above | decompressed `dd36c6eefb4a4f06b9606e28e5135556389ce98d9f86598a6b61fec3f292e8b5` |
| HellaSwag validation `data/public_locked/hellaswag_val_locked.jsonl.gz` (2,000 items) | `Rowan/hellaswag` revision `218ec52e09a7e7462a5400043bb9a69a41d06b76`; data repository commit above | decompressed `8686d379fe103478679199c744fa6779e4014d70f2af3941f64a3215dc677feb` |
| `Qwen/Qwen2.5-1.5B` | revision `8faed761d45a263340a0528343f099c05c9a4323` (`data_lock/local_source_revisions.json`), FP16 | |

Dataset revisions are those in `data_lock/local_source_revisions.json`; the content hashes are those in `data_lock/public_assets.json` and are checked before every use.

### Runs, in order

Kaggle runs use two T4 GPUs. Each Kaggle notebook clones this repository at a pushed commit into `/kaggle/working/atml-pa4`, records the preinstalled torch and installs `requirements-kaggle.txt` with it pinned, runs `python scripts/prepare_data.py` and `python scripts/env_check.py`, runs a GPU preflight and a timing smoke of the real code paths, writes the job lists with `python -m task1.kaggle_runN jobs`, runs one `python -m common.kaggle_queue` process per GPU, then `summary`, `check` and `zip` of the same module. The zip is imported on the Mac into `results/task1/` (sha256-checked, `IMPORT_MANIFEST.json` per run).

1. **Kaggle, run 1** (`python -m task1.kaggle_run1 jobs --stage run1 --jobs-dir <dir>`): calibration statistics and AWQ scale search, block sensitivity probes, development-set selection of the P3 and block-level Q3 allocations, and every condition built and measured on calibration and development data:

   ```bash
   python -m task1.calib_stats --out results/task1/calib_stats
   python -m task1.probe --kind prune --calib-stats results/task1/calib_stats --out results/task1/probe_prune
   python -m task1.probe --kind quant --calib-stats results/task1/calib_stats --out results/task1/probe_quant
   python -m task1.select --kind p3 --target s50 --probe results/task1/probe_prune --calib-stats results/task1/calib_stats --out results/task1/select_p3_s50
   python -m task1.select --kind q3 --target int4 --probe results/task1/probe_quant --calib-stats results/task1/calib_stats --out results/task1/select_q3_int4
   python -m task1.compress --condition p2_s50 --artifacts /kaggle/working/artifacts/p2_s50 --out results/task1/run1/p2_s50
   python -m task1.compress --condition q2_b4 --artifacts /kaggle/working/artifacts/q2_b4 --calib-stats results/task1/calib_stats --out results/task1/run1/q2_b4
   python -m task1.compress --condition p3_s50 --artifacts /kaggle/working/artifacts/p3_s50 --allocation results/task1/select_p3_s50/selected_allocation.json --out results/task1/run1/p3_s50
   ```

   (likewise for every target and condition; the full lists are written by the `jobs` command). The block-level Q3 selections collapsed to the uniform allocation and are kept as an unsuccessful design.
2. **Kaggle, run 1b** (`python -m task1.kaggle_run1b jobs --stage run1b --jobs-dir <dir>`): Q3 with fold-group units (`task1.probe --kind quant_v2 --blocks 0-13` and `14-27` into `results/task1/probe_quant_v2/`, `task1.select --kind q3v2` into `results/task1/select_q3v2_int4` and `select_q3v2_int3`, `task1.compress` of `q3_int4` and `q3_int3` into `results/task1/run1b/`). The artifacts of runs 1 and 1b are kept as notebook outputs.
3. **Mac, freeze**: the selected P3 and Q3 allocations are committed as `task1/frozen/*.json` before any held-out evaluation; the evaluation refuses a frozen file that is uncommitted or modified.
4. **Kaggle, run 2** (`python -m task1.kaggle_run2 locate`, then `jobs --stage run2`), with the run-1 and run-1b notebook outputs attached: artifacts verified against their committed manifests, then held-out evaluation and, after all evaluations, resource measurement on one GPU:

   ```bash
   python -m task1.baseline --no-resources --out results/task1/run2/fp16
   python -m task1.evaluate_condition --condition p3_s50 --artifacts <run-1 artifacts>/p3_s50 --run1 results/task1/run1/p3_s50 --no-resources --out results/task1/run2/p3_s50
   python -m task1.baseline --resources-only --out results/task1/run2_resources/fp16
   python -m task1.evaluate_condition --condition p3_s50 --artifacts <run-1 artifacts>/p3_s50 --run1 results/task1/run1/p3_s50 --resources-only --out results/task1/run2_resources/p3_s50
   ```

   (`--run1 results/task1/run1b/<ID>` for `q3_int4` and `q3_int3`).
5. **Mac, analysis**: rebuilds every Task 1 table, figure and qualitative case from the committed results; the output directory must not exist:

   ```bash
   .venv/bin/python -m task1.analysis --out results/task1/analysis
   ```

On the Mac, `.venv/bin/python -m pytest -q` runs every pipeline piece end to end with tiny random models and tiny data.

### Results

| Path | Content |
| --- | --- |
| `results/task1/calib_stats/` | Dense calibration statistics, AWQ scales and search record |
| `results/task1/probe_prune/`, `probe_quant/`, `probe_quant_v2/` | Block and fold-group sensitivities with probe effort |
| `results/task1/select_*/` | Candidate allocations with development and calibration NLL, selected allocation |
| `results/task1/run1/`, `run1b/` | Per condition: build record, per-projection output error and score distributions, calibration and development NLL per sequence, artifact manifest |
| `results/task1/run2/` | Per condition: perplexity per window (both suites), HellaSwag scores per example and ending, development NLL reproduction; FP16 lm_eval comparison |
| `results/task1/run2_resources/` | Per condition: storage accounting, prefill and decode latency, peak allocated memory |
| `results/task1/analysis/` | Tables T1-T6 and diagnostics (CSV, `summary.json`), figures F1-F5 (PDF), `qualitative.jsonl` and `qualitative.txt` |
| `results/task1/figures/` | report figures (F1-F5, F3_full), rebuilt with `.venv/bin/python -m task1.analysis --figures-only --out results/task1/figures` |

## Task 2: exact attention, associative recall and KV-cache compression

Protocol, predictions and dated amendments (AM1-AM4): `task2/PROTOCOL.md`, fixed before the results they govern.

### Data

| Source | Pin | sha256 |
| --- | --- | --- |
| Course data repository | commit `6a0a9ec9da7ef3d313ee3036cfec493886723644` (`data_lock/public_assets.json`) | |
| MQAR generator `scripts/mqar_generator.py` (course supplied, T 256) | data repository commit above | `af69fe1cfd03a63ddbe2cc5844691bff138f06206bd94e8c7cb7aad93c727d08` |
| MQAR development set `data/mqar/mqar_development.jsonl.gz` | data repository commit above | `b960a5c503956afdb77edb43c9c89003ca5cbed07cca3ca65fbc71d50be5d9fd` |
| MQAR test set `data/mqar/mqar_test.jsonl.gz` | data repository commit above | `84925dc5f2b7a7e0b042fc354e5ec34435002b829a90b35813accd005ad4b549` |
| Retrieval cases `data/kv_retrieval/kv_retrieval_cases.jsonl.gz` (180) | data repository commit above | `6e2c12dae84805ed54666ff647a06e51d9412adde65729635ce07a0caa64fc13` (decompressed `e12679b6a07e03cb6330b4a5987bd149953e46907dd9a1ebaa4936cdfca2b1d9`) |
| `Qwen/Qwen2.5-1.5B-Instruct` | revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, FP16, SDPA | |

File hashes are checked against the data repository's `SHA256SUMS.json` before use and recorded in every run.json. MQAR training sequences are generated with the course generator for each (K, regime, seed) stream and checked for disjointness against `task2/heldout_hashes.json.gz` (written by `python -m task2.make_heldout_hashes`).

### Runs, in order

Kaggle notebooks use two T4 GPUs and follow the Task 1 pattern: clone this repository at a pushed commit, pin the preinstalled torch, install `requirements-kaggle.txt`, run `python scripts/prepare_data.py` and `python scripts/env_check.py`, a preflight and smoke run of the real entry points, a plan, one queue per GPU, then `summary`, `check` and `zip` of the notebook module. Each zip is imported on the Mac (sha256-checked, never overwriting) with a manifest in `results/task2/`.

1. **Mac**: `python -m task2.make_heldout_hashes` (held-out hash list, committed before training).
2. **Kaggle, notebook `atml-pa4-t2-nb1`** (code commit `c99b65d`; `python -m task2.kaggle_nb1 jobs --stage main --jobs-dir <dir>`): Part A and the B1/B2 training runs and sweep.

   ```bash
   python -m task2.part_a verify --out results/task2/part_a/verify
   python -m task2.part_a bench --out results/task2/part_a/bench
   python -m task2.train_mqar --mechanism dense --K 16 --regime mixed --seed 6304 --out results/task2/mqar/dense_mixed_K16_s6304
   python -m task2.mqar_sweep --out results/task2/mqar_sweep
   ```

   (`train_mqar` for 13 configurations x seeds 6304, 6305, 6306; the full list is written by the `jobs` command). Manifest `results/task2/IMPORT_MANIFEST.json`.
3. **Kaggle, notebook `atml-pa4-t2-nb2`** (code commit `1376175`; `python -m task2.kaggle_nb2 jobs --stage main --jobs-dir <dir>`): the B3 curriculum runs (AM3) and Part C.

   ```bash
   python -m task2.train_mqar --mechanism local_dilated --K 16 --regime mixed --curriculum near_to_mixed --seed 6304 --out results/task2/mqar/local_dilated_curriculum_K16_s6304
   python -m task2.kv_eval --mode validate --out results/task2/part_c/validate
   python -m task2.kv_eval --mode eval --out results/task2/part_c/eval
   python -m task2.kv_bench --out results/task2/part_c/bench
   ```

   Manifest `results/task2/IMPORT_MANIFEST_nb2.json`.
4. **Kaggle, notebook `atml-pa4-t2-nb3`** (code commit `c3e3d06`; `python -m task2.kaggle_nb3 jobs --stage main --jobs-dir <dir>`): the post hoc AM4 diagnostic of the token-wise INT4 result.

   ```bash
   python -m task2.kv_diag --out results/task2/part_c/diag
   ```

   Manifest `results/task2/IMPORT_MANIFEST_nb3.json`.
5. **Mac, analysis**: every Task 2 table, figure, prediction outcome and the qualitative export, rebuilt from the committed results (headline numbers recomputed from the per-example files and checked against each run.json); the output directory must not exist:

   ```bash
   .venv/bin/python -m task2.analysis --out results/task2/analysis
   .venv/bin/python -m task2.analysis --figures-only --out results/task2/figures_v2
   ```

The 42 final MQAR checkpoints (`model_final.safetensors`) are not committed; they are preserved in the outputs of the notebook versions above, with sha256 in `IMPORT_MANIFEST.json` and `IMPORT_MANIFEST_nb2.json` and in each run's `run.json` (`checkpoint_sha256`).

### Results

| Path | Content |
| --- | --- |
| `results/task2/part_a/verify/`, `bench/` | Output and gradient errors per implementation, dtype and L; forward and forward-plus-backward timing and peak memory; SDPA backend table; score-matrix bytes |
| `results/task2/mqar/<mechanism>_<regime>_K<K>_s<seed>/` | Training log, development curve, per-query development and test predictions (`*.npz`), run record |
| `results/task2/mqar_sweep/` | Forward-only sweep at T 256-8192 |
| `results/task2/part_c/validate/`, `eval/`, `bench/`, `diag/` | Cache-pipeline validation; per-prompt rows of every method and per-prompt position arrays (`npz/`); qualitative text files; packed-cache benchmark; AM4 diagnostic |
| `results/task2/analysis/` | Tables A (`A_*.csv`), B1-B3 (`B*.csv`), C1-C5 (`C*.csv`), prediction outcomes `P_predictions.csv`, `C_qualitative.txt` and `.jsonl`, `summary.json`, figures A1-A2, B1-B3, C1-C2 (PDF); rebuilt with `.venv/bin/python -m task2.analysis --out results/task2/analysis` |
| `results/task2/figures_v2/` | Report figures, rebuilt with `.venv/bin/python -m task2.analysis --figures-only --out results/task2/figures_v2` |

## Task 3: draft-model distillation for speculative decoding

Protocol, decisions D1-D20, metric definitions, predictions P1-P7 and dated amendments AM1-AM5: `task3/PROTOCOL.md`, fixed before the results they govern. Target and teacher `Qwen/Qwen2.5-1.5B-Instruct`, draft and student `Qwen/Qwen2.5-0.5B-Instruct` with LoRA (r 8, alpha 16, q/k/v/o projections); off-policy and on-policy forward-KL distillation, seeds 6304 and 6305, 40,000 teacher-scored tokens per run; exact speculative sampling (`task3/spec.py`) at gamma 2 and 4.

### Data and models

| Source | Pin | sha256 |
| --- | --- | --- |
| Course data repository | commit `6a0a9ec9da7ef3d313ee3036cfec493886723644` (`data_lock/public_assets.json`) | |
| GSM8K training questions `data/public_locked/gsm8k_train_locked.jsonl.gz` (500) | data repository commit above | decompressed `70adc54a8dd45432b2be6b4ab76aad886e4282ae2e55c50dc3119075a71f45d1` |
| GSM8K test questions `data/public_locked/gsm8k_test_locked.jsonl.gz` (60 held out) | data repository commit above | decompressed `44e2e357ee52b0da9e870e724b9bd8cf8ac25f3cf5db5fe9f01f5263ed069d7a` |
| GSM8K test IDs `data/public_manifests/gsm8k_test_ids.jsonl` | data repository commit above | `b0ad559360962ffe9445161d9e01d3f1f2ab75aa54cba1ad2d91346366b6dd55` |
| Short-form training set `data/short_form/short_train.jsonl` (300) | data repository commit above | `50eb7a8240bb1e8bd17eef6e4758d4309a0369d330608ef419df14cd8eda67e5` |
| Short-form test set `data/short_form/short_test.jsonl` (60 held out: 30 familiar, 30 shifted templates) | data repository commit above | `2563b25d65f43b92a179a22dd2fd4621dfe209758927a6ee29022798ec4e6b5d` |
| Held-out hash list `task3/heldout_hashes.json.gz` | this repository | `92e3b5c461f907269a8eb679c06b9ad08266bbc167c4684380403e1c76f5d624` |
| `Qwen/Qwen2.5-1.5B-Instruct` | revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, FP16 | |
| `Qwen/Qwen2.5-0.5B-Instruct` | revision `7ae557604adf67be50417f59c2c2f167def9a775`, FP16 | |

Every run JSON records the hashes of the data files it read and the model revisions. The trained adapters and merged drafts are not committed; they stay in the notebook 1 output (`/kaggle/working/t3_artifacts`) with the sha256 of every file in `results/task3/nb1_artifacts_manifest.json` and in each training and merge run JSON.

Every Task 3 model is loaded with `attn_implementation="sdpa"` (`task3/data.py`), and the tokenizer of every run is loaded from `Qwen/Qwen2.5-1.5B-Instruct` at its recorded revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; `results/task3/provenance.json` lists, per run JSON, the attention implementation, the models with their revisions (merged drafts by file sha256 and base draft revision) and the tokenizer with the loading lines at the run's commit, rebuilt with `.venv/bin/python -m task3.provenance --out <new file> --expect-runs 38`.

Deviation (protocol D1): prefix banks (i) target and (ii) original draft are produced by this repository's generator (`task3/banks.py`), not by the data repository's `scripts/setup_data.py --prefix-banks`. That script fails at `generate(generator=...)` under the pinned transformers 4.57.1, and it uses the models' generation config (repetition penalty 1.1), which is not the temperature-1, top-p-1 sampling law of the assignment and would make banks (i) and (iii) differ by construction. The generator keeps the script's 120 held-out prompts, one generation of at most 192 tokens per prompt and bank, its seed rule and its position bins (1-16, 17-32, 33-64, 65-192); every bank run JSON records the deviation.

### Runs, in order

Kaggle notebooks use two T4 GPUs and follow the Task 1 and 2 pattern: clone this repository at a pushed commit, pin the preinstalled torch, install `requirements-kaggle.txt` (peft, torchao removed), run `python scripts/prepare_data.py` and `python scripts/env_check.py`, the real-model preflight, a smoke run of the real entry points, a plan, one queue per GPU, then `summary`, `check` and `zip` of the notebook module. Each zip is imported on the Mac (sha256-checked, never overwriting) with an import record in `results/task3/`.

1. **Mac**: held-out hash list, fixed-64 prompt IDs and the sampler check (Markov toy, 100,000 sequences per gamma, negative control), all committed before any model output:

   ```bash
   .venv/bin/python -m task3.make_heldout_hashes --out task3/heldout_hashes.json.gz
   .venv/bin/python -m task3.fixed64 --out task3/fixed64_ids.json
   .venv/bin/python -m task3.sampler_check --out results/task3/sampler_check.json
   ```

2. **Kaggle, notebook `atml-pa4-t3-nb1`** (code commit `46a4b9f`; `python -m task3.kaggle_nb1 jobs --stage main --jobs-dir <dir> --artifacts /kaggle/working/t3_artifacts --preflight results/task3/preflight/nb1_preflight.json`): preflight, prefix banks (i)-(iii), teacher collection, the four training runs, merges and own-student banks.

   ```bash
   python -m task3.preflight --out results/task3/preflight/nb1_preflight.json
   python -m task3.banks --kind teacher --out results/task3/banks/teacher.jsonl.gz
   python -m task3.banks --kind exact_spec_original_gamma4 --preflight results/task3/preflight/nb1_preflight.json --out results/task3/banks/exact_spec_original_gamma4.jsonl.gz
   python -m task3.collect --out results/task3/collection/teacher_collection.jsonl.gz
   python -m task3.train --method off_policy --seed 6304 --collection results/task3/collection/teacher_collection.jsonl.gz --adapter-dir /kaggle/working/t3_artifacts/adapters/off_policy_6304 --out results/task3/train/off_policy_6304
   python -m task3.train --method on_policy --seed 6304 --adapter-dir /kaggle/working/t3_artifacts/adapters/on_policy_6304 --out results/task3/train/on_policy_6304
   python -m task3.merge --train-json results/task3/train/on_policy_6304/run.json --adapter-dir /kaggle/working/t3_artifacts/adapters/on_policy_6304 --merged-dir /kaggle/working/t3_artifacts/merged/on_policy_6304 --out results/task3/merge/on_policy_6304.json
   python -m task3.banks --kind own --run-name on_policy_6304 --draft-path /kaggle/working/t3_artifacts/merged/on_policy_6304 --out results/task3/banks/own_on_policy_6304.jsonl.gz
   ```

   (likewise `original_draft` and every run; the full list is written by the `jobs` command). Import record `results/task3/nb1_import.json`, artifact hashes `results/task3/nb1_artifacts_manifest.json`.
3. **Kaggle, notebook `atml-pa4-t3-nb2`** (code commit `33bd9e6`), with the notebook 1 output attached as input: `python -m task3.kaggle_nb2 locate --input-root /kaggle/input --manifest results/task3/nb1_artifacts_manifest.json --out <file>` finds the `t3_artifacts` directory and checks every file against the manifest; the preflight is repeated under the AM3 rules; then `python -m task3.kaggle_nb2 jobs --stage eval` (both GPUs) and `--stage timing` (GPU 0 alone, GPU 1 idle), each with `--jobs-dir <dir> --artifacts <t3_artifacts> --preflight results/task3/preflight/nb2_preflight.json`:

   ```bash
   python -m task3.preflight --out results/task3/preflight/nb2_preflight.json
   python -m task3.bankeval --bank teacher --artifacts <t3_artifacts> --out results/task3/bankeval/teacher.json
   python -m task3.standalone --draft on_policy_6304 --artifacts <t3_artifacts> --out results/task3/standalone/on_policy_6304.json
   python -m task3.costs --artifacts <t3_artifacts> --out results/task3/costs/costs.json
   python -m task3.bench --phase speed --reps 1 --artifacts <t3_artifacts> --out results/task3/bench/bench_rep1.json
   python -m task3.bench --phase speed --reps 2 --artifacts <t3_artifacts> --out results/task3/bench/bench_rep2.json
   python -m task3.bench --phase fixed64 --reps 1,2 --artifacts <t3_artifacts> --out results/task3/bench/fixed64.json
   python -m task3.bench --phase unmerged --reps 1,2 --artifacts <t3_artifacts> --out results/task3/bench/unmerged.json
   ```

   (`bankeval` for all seven banks, `standalone` for all five drafts). Import record `results/task3/nb2_import.json`.
4. **Mac, analysis**: every Task 3 table, prediction verdict, qualitative selection and figure, rebuilt from the committed results (stored summaries recomputed from the per-example files and asserted equal); the output directory must not exist:

   ```bash
   .venv/bin/python -m task3.analysis --out results/task3/analysis_v3
   .venv/bin/python -m task3.analysis --figures-only --out results/task3/figures_v3
   ```

   The first command decodes the qualitative selections with the target tokenizer (Hugging Face cache or download). The first analysis directory (`results/task3/analysis`, commit `993b008`) labelled both P2 seed pairs with seed 6304; it was removed and replaced by `analysis_v2` (removed in turn); `analysis_v3` adds the throughput ratio, the pooled tokens-per-second ratio, post hoc throughput-ratio verdicts for P5 to P7 (columns `*_post_hoc_am5` in `predictions.csv`) and the per-template standalone breakdown, as set out in protocol amendment AM5. Existing rows and columns keep their values; `seed_differences` and `spec_compare_to_original` gain throughput-ratio rows.

On the Mac, `.venv/bin/python -m pytest -q tests/test_t3_*.py` covers the sampler, scorer, banks, distillation, evaluation entry points and notebook helpers end to end with tiny random models, and the analysis on a synthetic results tree.

### Results

| Path | Content |
| --- | --- |
| `results/task3/sampler_check.json` | Markov-toy chi-squared tests (correct sampler and negative control) with joint sequence probabilities |
| `results/task3/preflight/` | FP32 and FP16 cache-path preflights of notebooks 1 and 2 |
| `results/task3/banks/` | Prefix banks (i)-(iii) and the four own-student banks: sequences, saved positions, producing model and seed |
| `results/task3/collection/` | Frozen teacher collection (5,300 responses) |
| `results/task3/train/<run>/` | Per update: loss, KL by category, clip norm, gradient scale, timing; per presentation: source ID, rollout seed, response tokens, termination, scored tokens |
| `results/task3/merge/` | Merged-draft hashes and the merged-versus-unmerged logit error (D20) |
| `results/task3/bankeval/` | Per bank: per-position forward KL, reverse KL, TV, greedy agreement, target entropy and top-5 tokens of all six models (`.npz`), cell means |
| `results/task3/bench/` | Speed benchmark (two repetitions), fixed-64 diagnostic and unmerged timing: one record per timed run (`*_runs.jsonl.gz`) and per-round arrays (`*_rounds.npz`) |
| `results/task3/costs/` | Isolated decode and verification costs at context 64-512, c and v_gamma, parameter counts |
| `results/task3/standalone/` | Standalone draft responses with extracted answers, correctness and format compliance (scorer `t3-scorer-v1`) |
| `results/task3/analysis_v3/` | Tables (CSV and JSON) for sampler correctness, distillation, bank alignment, the (i) versus (iii) consistency check, speculative decoding, workload and length breakdowns, fixed-64, unmerged timing, standalone accuracy, deployment break-even, predictions P1-P7 (`predictions.csv`), `qualitative.txt` and `.jsonl`, `summary.json`, figures (PDF) |
| `results/task3/figures_v3/` | Report figures, rebuilt with `.venv/bin/python -m task3.analysis --figures-only --out results/task3/figures_v3` |
| `results/task3/provenance.json` | Attention implementation, models and tokenizer per Task 3 run JSON, rebuilt with `.venv/bin/python -m task3.provenance --out <new file> --expect-runs 38` |

`results/task3/analysis_v3/run.json` records `git_dirty` true because the removal of `analysis_v2` and `figures_v2` was pending in the working tree when it ran (its committed inputs were identical to its head commit). Rebuilding at a later HEAD reproduces every table and figure in `analysis_v3` and `figures_v3` byte-identically; only `summary.json` (the recorded head commit) and `run.json` (run metadata) differ.

### Attribution (Task 3)

- `task3/banks.py` re-implements the prompt list, seed rule and position bins of the course data repository's `scripts/setup_data.py --prefix-banks` (see the deviation above); no code is copied.
- LoRA adapters, training and merging use [peft](https://github.com/huggingface/peft) 0.22.0; the speculative sampler, distillation loop and analysis are written in this repository.

## Attribution

- Course data repository [AbDu11aHHH/atml-pa4-datasets](https://github.com/AbDu11aHHH/atml-pa4-datasets) (commit `6a0a9ec`), whose scripts prepare the fixed dataset selections and are called rather than copied. Its MQAR generator (`scripts/mqar_generator.py`) produces the Task 2 training streams; it is loaded from the data repository after a sha256 check, not copied.
- Models from Hugging Face: [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Datasets: [allenai/c4](https://huggingface.co/datasets/allenai/c4), [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), [Rowan/hellaswag](https://huggingface.co/datasets/Rowan/hellaswag), [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k).
- lm-evaluation-harness 0.4.13: its HellaSwag preprocessing function is imported for prompt formatting, and its HFLM log-likelihood is used to check the scorer on the FP16 model.
