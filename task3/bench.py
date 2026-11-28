"""Timing phases of Task 3 (protocol D15, D16, AM4): speed benchmark, fixed-64 diagnostic and unmerged adapter.

speed: every held-out item, cap 64, EOS-aware; per repetition r, items in manifest order; for item j the gamma order
is (2, 4) when j + r is even, else (4, 2), and the draft order is row j mod 5 of the cyclic Latin square over
(original, off_policy_6304, off_policy_6305, on_policy_6304, on_policy_6305); each speculative run has its own
target-only run immediately before it (repetition 1) or immediately after it (repetition 2). fixed64: the 24 items of
task3/fixed64_ids.json with the same order and adjacency rules, EOS not a stopping token (exactly 64 tokens per run).
unmerged: off_policy_6304 through the peft wrapper paired with the merged off_policy_6304 draft on the same seed,
merged first when j + r is even, gamma order as above, no target-only run. Seeds: 6304 + 10007*j + 2000 + r (speed,
unmerged), + 3000 + r (fixed64), shared by both gammas, all drafts and the target-only runs of that item and
repetition. Warm-up before timing: 3 target-only and 3 speculative generations at gamma 4 per draft on the first 3
GSM8K training items, cap 64. Memory per run as in AM4.

Outputs (--out FILE.json, the run JSON): FILE_runs.jsonl.gz (one record per timed run: every scalar field of
speculative_generate / target_only_generate, output IDs, order, seed, memory) and FILE_rounds.npz (per-round arrays
of every speculative run, numeric only).

    python -m task3.bench --phase speed --reps 1 --artifacts DIR --out results/task3/bench/bench_rep1.json
"""
import argparse
import time

import numpy as np

from common.io import sha256_file, sha256_gz_content, write_jsonl_gz
from common.runmeta import RunRecorder
from common.seeding import seed_everything

from . import data as D
from . import evalsetup as E
from .lm import HFCachedLM
from .sampling import EOS_IDS, GENERATION_SETTINGS, SAMPLER_ID, VOCAB_SIZE, Timer, make_generator
from .spec import speculative_generate, target_only_generate

BENCH_ID = "t3-bench-v1"
PHASES = ("speed", "fixed64", "unmerged")
UNMERGED_NAME = f"{E.UNMERGED_RUN}_unmerged"
DONE = "bench done: "
ROUND_COLS = ("run_index", "round", "proposed", "accepted", "examined", "rejected", "bonus", "bonus_skipped_cap",
              "eos", "residual_fallback", "emitted", "discarded", "ctx_len_start", "remaining",
              "draft_forward_calls", "draft_tokens_fed", "draft_catchup_tokens", "target_tokens_fed",
              "target_cache_len_end", "draft_cache_len_end", "draft_s", "verify_s", "accept_s", "cache_s")
FLOAT_COLS = ("draft_s", "verify_s", "accept_s", "cache_s")


def phase_eos(phase) -> tuple:
    """Stopping tokens: none in the fixed-64 diagnostic, the D5 EOS set otherwise."""
    return () if phase == "fixed64" else tuple(EOS_IDS)


def phase_drafts(phase) -> tuple:
    return (E.UNMERGED_RUN, UNMERGED_NAME) if phase == "unmerged" else E.DRAFTS


def schedule(phase, items, reps) -> list:
    """Timed runs in execution order: dict(order_index, phase, rep, item_index, prompt_id, group, kind, draft,
    gamma, seed, pair_index)."""
    out = []
    seed_phase = "unmerged" if phase == "unmerged" else phase
    for r in reps:
        for it in items:
            j = it["index"]
            seed = E.am4_seed(seed_phase, j, r)
            base = {"phase": phase, "rep": r, "item_index": j, "prompt_id": it["prompt_id"], "group": it["group"],
                    "seed": seed}
            for g in E.gamma_order(j, r):
                if phase == "unmerged":
                    order = (E.UNMERGED_RUN, UNMERGED_NAME) if E.merged_first(j, r) else (UNMERGED_NAME,
                                                                                          E.UNMERGED_RUN)
                    for d in order:
                        out.append({**base, "kind": "speculative", "draft": d, "gamma": g, "pair_index": None})
                    continue
                for d in E.latin_row(j):
                    pair = len(out) // 2
                    spec = {**base, "kind": "speculative", "draft": d, "gamma": g, "pair_index": pair}
                    tonly = {**base, "kind": "target_only", "draft": None, "gamma": None, "paired_draft": d,
                             "paired_gamma": g, "pair_index": pair}
                    out += [tonly, spec] if r == 1 else [spec, tonly]
    for i, s in enumerate(out):
        s["order_index"] = i
    return out


def _run_one(spec, target, drafts, prompt_ids, cap, eos, device, timer, probe, pbytes):
    gen = make_generator(spec["seed"], device)
    if spec["kind"] == "target_only":
        before = probe.start()
        res = target_only_generate(target, prompt_ids, cap, eos, gen, timer=timer)
        mem = probe.stop(before, pbytes["target"])
    else:
        before = probe.start()
        res = speculative_generate(target, drafts[spec["draft"]], prompt_ids, spec["gamma"], cap, eos, gen,
                                   timer=timer)
        mem = probe.stop(before, pbytes["target"] + pbytes[spec["draft"]])
    return res, mem


def execute(specs, target, drafts, prompt_ids_by_item, cap, eos, device, pbytes, progress=None):
    """Run the schedule; returns (run records, round columns)."""
    timer = Timer(device)
    probe = E.MemoryProbe(device)
    records, cols = [], {c: [] for c in ROUND_COLS}
    for spec in specs:
        res, mem = _run_one(spec, target, drafts, prompt_ids_by_item[spec["item_index"]], cap, eos, device, timer,
                            probe, pbytes)
        rec = {**spec, "cap": cap, "eos_ids": list(eos), "memory": mem}
        rounds = res.pop("rounds", None)
        rec.update(res)
        if rounds is not None:
            for rd in rounds:
                cols["run_index"].append(spec["order_index"])
                for c in ROUND_COLS[1:]:
                    cols[c].append(rd[c])
        records.append(rec)
        if progress is not None:
            progress(rec)
    return records, cols


def round_arrays(cols) -> dict:
    out = {}
    for c in ROUND_COLS:
        out[c] = np.asarray(cols[c], dtype=np.float64 if c in FLOAT_COLS else np.int32)
    return out


def summarize(records) -> dict:
    """Per (draft, gamma): runs, output tokens, pooled acceptance, terminations, mean paired time ratio."""
    by_pair = {}
    for r in records:
        if r.get("pair_index") is not None:
            by_pair.setdefault((r["rep"], r["pair_index"]), {})[r["kind"]] = r
    out = {}
    for r in records:
        if r["kind"] != "speculative":
            continue
        key = f"{r['draft']}|gamma{r['gamma']}"
        c = out.setdefault(key, {"runs": 0, "output_tokens": 0, "accepted": 0, "examined": 0, "proposed": 0,
                                 "target_verification_passes": 0, "eos": 0, "cap": 0, "total_s": 0.0,
                                 "ratios": []})
        c["runs"] += 1
        for k in ("output_tokens", "accepted", "examined", "proposed", "target_verification_passes"):
            c[k] += r[k]
        c[r["termination"]] += 1
        c["total_s"] += r["total_s"]
        p = by_pair.get((r["rep"], r.get("pair_index")), {})
        if "target_only" in p:
            c["ratios"].append(p["target_only"]["total_s"] / r["total_s"])
    for c in out.values():
        c["accepted_per_examined"] = c["accepted"] / c["examined"] if c["examined"] else None
        c["accepted_per_proposed"] = c["accepted"] / c["proposed"] if c["proposed"] else None
        c["mean_time_ratio_target_only_over_speculative"] = (sum(c["ratios"]) / len(c["ratios"])
                                                             if c["ratios"] else None)
        c["n_pairs"] = len(c.pop("ratios"))
    return out


def warmup(target, drafts, warm_ids, cap, device) -> dict:
    """3 target-only and 3 speculative generations at gamma 4 per draft on the first 3 GSM8K training items."""
    timer = Timer(device)
    out = {"target_only_s": [], "speculative_s": {}}
    for i, ids in enumerate(warm_ids):
        res = target_only_generate(target, ids, cap, EOS_IDS, make_generator(E.SEED_BASE + i, device), timer=timer)
        out["target_only_s"].append(res["total_s"])
    for name, d in drafts.items():
        out["speculative_s"][name] = []
        for i, ids in enumerate(warm_ids):
            res = speculative_generate(target, d, ids, E.WARMUP_GAMMA, cap, EOS_IDS,
                                       make_generator(E.SEED_BASE + i, device), timer=timer)
            out["speculative_s"][name].append(res["total_s"])
    out["total_s"] = sum(out["target_only_s"]) + sum(sum(v) for v in out["speculative_s"].values())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", required=True, choices=PHASES)
    ap.add_argument("--reps", default="1,2", help="comma-separated repetitions (1, 2 or 1,2)")
    ap.add_argument("--out", required=True, help="run JSON (.json, must not exist)")
    ap.add_argument("--artifacts", required=True, help="directory with merged/<run>/ and adapters/<run>/")
    ap.add_argument("--merge-dir", default=str(E.MERGE_DIR))
    ap.add_argument("--train-dir", default=str(E.TRAIN_DIR))
    ap.add_argument("--target-path", default="model_target")
    ap.add_argument("--draft-path", default="model_draft")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--limit-items", type=int, default=None, help="tests only: first n items per group")
    ap.add_argument("--limit-cap", type=int, default=None, help="tests only: generation cap")
    ap.add_argument("--only-ids", default=None, help="tests and smoke only: comma-separated prompt IDs")
    a = ap.parse_args(argv)

    reps = tuple(int(x) for x in a.reps.split(","))
    if not reps or any(r not in E.REPS for r in reps) or list(reps) != sorted(set(reps)):
        raise SystemExit(f"--reps must be 1, 2 or 1,2, got {a.reps!r}")
    limited = a.limit_items is not None or a.limit_cap is not None or a.only_ids is not None
    paths = E.outputs_for(a.out, ("_runs.jsonl.gz", "_rounds.npz"))
    E.refuse_existing(paths, limited)
    runs_needed = (E.UNMERGED_RUN,) if a.phase == "unmerged" else E.RUNS
    checked = E.check_artifacts(a.artifacts, runs=runs_needed, merge_dir=a.merge_dir, train_dir=a.train_dir,
                                adapters=a.phase == "unmerged")
    items, prov = E.heldout_items(a.limit_items)
    if a.phase == "fixed64":
        items = E.fixed64_items(items) if a.limit_items is None else [it for it in items if it["group"] == "math"]
    items = E.select_ids(items, a.only_ids)
    cap = a.limit_cap or E.BENCH_CAP
    eos = phase_eos(a.phase)
    specs = schedule(a.phase, items, reps)
    seed_everything(E.SEED_BASE)
    warm_items = [x for x in D.training_items(limit_math=E.WARMUP_N, limit_short=0)[0] if x["category"] == "math"]

    config = {"bench_id": BENCH_ID, "eval_id": E.EVAL_ID, "sampler_id": SAMPLER_ID, "phase": a.phase,
              "reps": list(reps), "cap": cap, "eos_ids": list(eos), "eos_is_stop": bool(eos),
              "gammas": list(E.GAMMAS), "drafts": list(phase_drafts(a.phase)),
              "latin_square": [list(E.latin_row(i)) for i in range(len(E.DRAFTS))],
              "order_rule": "repetition 1 then 2; items in manifest order; gamma order (2, 4) if j + r even else "
                            "(4, 2); within a gamma the draft order is row j mod 5 of L[i][k] = (i + k) mod 5; "
                            "target-only immediately before its speculative run in repetition 1, immediately after "
                            "in repetition 2" if a.phase != "unmerged" else
                            "repetition 1 then 2; items in manifest order; gamma order (2, 4) if j + r even else "
                            "(4, 2); merged off_policy_6304 first when j + r is even; no target-only run",
              "seed_rule": f"6304 + 10007*j + {E.SEED_OFFSETS[a.phase]} + r",
              "warmup": {"items": [x["prompt_id"] for x in warm_items], "target_only": E.WARMUP_N,
                         "speculative_gamma": E.WARMUP_GAMMA, "cap": cap, "seeds": "6304 + i for warm-up item i"},
              "memory_rule": "peak counter reset before every timed run; reported = parameter bytes of the models "
                             "used + (peak allocated - allocated before)",
              "single_gpu": "target and every draft of the phase loaded on one device; the other GPU is idle",
              "n_items": len(items), "item_ids": [it["prompt_id"] for it in items], "n_runs": len(specs),
              "limit_items": a.limit_items, "limit_cap": a.limit_cap, "only_ids": a.only_ids,
              "device": a.device, "dtype": a.dtype,
              "target_path": a.target_path, "draft_path": a.draft_path, "artifacts": checked,
              "generation_settings": dict(GENERATION_SETTINGS, eos_ids=list(eos)), "data_provenance": prov}
    rec = RunRecorder(paths["json"], config)

    import torch

    t0 = time.perf_counter()
    tok = D.load_tokenizer(a.target_path)
    target_m, target_pv = D.load_model(a.target_path, a.device, a.dtype)
    if a.phase == "unmerged":
        dm = E.load_drafts((E.UNMERGED_RUN,), a.draft_path, checked, a.device, a.dtype)
        dm[UNMERGED_NAME] = E.load_unmerged(a.draft_path, checked[E.UNMERGED_RUN]["adapter_dir"], a.device, a.dtype)
    else:
        dm = E.load_drafts(E.DRAFTS, a.draft_path, checked, a.device, a.dtype)
    for name, (_, pv) in [("target", (target_m, target_pv)), *dm.items()]:
        if pv["vocab_size"] != VOCAB_SIZE:
            raise SystemExit(f"{name}: vocabulary {pv['vocab_size']} != {VOCAB_SIZE}")
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    pbytes = {"target": E.param_bytes(target_m), **{n: E.param_bytes(m) for n, (m, _) in dm.items()}}
    target = HFCachedLM(target_m, expect_vocab=VOCAB_SIZE)
    drafts = {n: HFCachedLM(m, expect_vocab=VOCAB_SIZE) for n, (m, _) in dm.items()}
    rec.update(model_revisions={"target": target_pv, **{n: pv for n, (_, pv) in dm.items()}},
               param_bytes=pbytes, timing={"load_s": load_s})

    warm_ids = [D.chat_ids(tok, x["prompt"]) for x in warm_items]
    w = warmup(target, drafts, warm_ids, cap, a.device)
    warm_setup = {"load_s": load_s, "warmup": w, "total_s": load_s + w["total_s"]}
    rec.update(timing={"warm_setup": warm_setup})

    ids_by_item = {it["index"]: D.chat_ids(tok, it["prompt"]) for it in items}
    done = {"n": 0}
    t_timed = time.perf_counter()

    def progress(r):
        done["n"] += 1
        if done["n"] % 20 == 0 or done["n"] == len(specs):
            rec.update(progress={"runs_done": done["n"], "n_runs": len(specs), "last": r["order_index"]},
                       timing={"warm_setup": warm_setup, "timed_s": time.perf_counter() - t_timed})

    records, cols = execute(specs, target, drafts, ids_by_item, cap, eos, a.device, pbytes, progress)
    timed_s = time.perf_counter() - t_timed
    write_jsonl_gz(paths["_runs.jsonl.gz"], records)
    np.savez_compressed(paths["_rounds.npz"], **round_arrays(cols))
    terms = {}
    for r in records:
        terms[r["termination"]] = terms.get(r["termination"], 0) + 1
    rec.finish("ok", n_runs=len(records), terminations=terms, summary=summarize(records),
               runs_file={"path": str(paths["_runs.jsonl.gz"]),
                          "content_sha256": sha256_gz_content(paths["_runs.jsonl.gz"])},
               rounds_file={"path": str(paths["_rounds.npz"]), "sha256": sha256_file(paths["_rounds.npz"]),
                            "columns": list(ROUND_COLS), "n_rounds": len(cols["run_index"])},
               timing={"warm_setup": warm_setup, "timed_s": timed_s,
                       "max_run_total_s": max((r["total_s"] for r in records), default=None)},
               max_reported_peak_bytes=max((r["memory"]["reported_peak_bytes"] or 0 for r in records), default=0))
    print(f"{DONE}{a.phase} reps {','.join(map(str, reps))}: {len(records)} runs, terminations {terms} "
          f"-> {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
