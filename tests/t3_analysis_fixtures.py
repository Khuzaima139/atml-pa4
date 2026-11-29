"""Synthetic Task 3 results tree for the analysis tests: every file task3.analysis reads, with the same keys and
internal consistency as the real run outputs (stored summaries computed by the real summary functions)."""
import json
import shutil

import numpy as np

from common.io import write_jsonl_gz
from common.paths import REPO_ROOT
from task3 import bankeval as BE
from task3 import bench as BN
from task3 import evalsetup as E
from task3 import standalone as SA
from task3.banks import select_positions
from task3.costs import LENGTHS
from task3.costs import ratios as cost_ratios

META = {"git_commit": "0" * 40, "git_dirty": False}
N_GROUP = {"math": 6, "familiar": 3, "shifted": 3}
CAP = 24
UPDATES = 12
MONTHS = ("January", "March", "July")


def items():
    out, j = [], 0
    for g, n in N_GROUP.items():
        for i in range(n):
            pid = f"GSM8K-{i:04d}" if g == "math" else f"SHORT-{g}-{i:04d}"
            out.append({"index": j, "prompt_id": pid, "group": g, "domain": "math" if g == "math" else "short",
                        "family": None if g == "math" else i % 3, "split": None if g == "math" else g})
            j += 1
    return out


def _json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True))


def make_banks(root, rng, its):
    for b in BE.BANKS:
        seqs, cols = [], {k: [] for k in ("prompt_index", "position", "bin", "group", "sampled_token_id",
                                          "target_entropy", *BE.METRICS, "top5_ids", "top5_probs")}
        for it in its:
            L = int(rng.integers(100, 193)) if it["group"] == "math" else int(rng.integers(3, 30))
            resp = rng.integers(0, 1000, size=L).tolist()
            pos = select_positions(it["prompt_id"], b, L)
            seqs.append({"record_type": "sequence", "bank": b, "prompt_index": it["index"], "prompt_id": it["prompt_id"],
                         "prompt": f"question {it['index']}", "positions": pos, "response_token_ids": resp,
                         "source_length": L, "termination_reason": "cap" if L == 192 else "eos",
                         "group": it["group"]})
            n = len(pos)
            shift = np.array([0.0, -0.03, -0.03, -0.01, -0.01])
            tv = np.clip(rng.uniform(0.05, 0.3, size=(n, 1)) + shift + rng.normal(0, 0.01, (n, 5)), 0, 1)
            cols["prompt_index"].append(np.full(n, it["index"], np.int32))
            cols["position"].append(np.asarray(pos, np.int32))
            cols["bin"].append(np.asarray([BE.bin_index(p) for p in pos], np.int8))
            cols["group"].append(np.full(n, E.GROUPS.index(it["group"]), np.int8))
            cols["sampled_token_id"].append(np.asarray([resp[p - 1] for p in pos], np.int32))
            cols["target_entropy"].append(rng.uniform(0, 2, n))
            cols["tv"].append(tv)
            cols["one_minus_tv"].append(1 - tv)
            cols["forward_kl"].append(tv * 1.5 + rng.uniform(0, 0.01, (n, 5)))
            cols["reverse_kl"].append(tv * 1.4 + rng.uniform(0, 0.01, (n, 5)))
            cols["greedy_agreement"].append((rng.random((n, 5)) > tv).astype(np.int8))
            cols["top5_ids"].append(rng.integers(0, 1000, (n, 6, 5)).astype(np.int32))
            cols["top5_probs"].append(rng.dirichlet(np.ones(5), (n, 6)).astype(np.float32))
        arr = {k: np.concatenate(v) for k, v in cols.items()}
        d = root / "bankeval"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{b}.npz", **arr)
        _json(d / f"{b}.json", {"status": "ok", "meta": META, "n_positions": int(len(arr["position"])),
                                "means": BE.cell_means(arr, arr["group"], arr["bin"])})
        write_jsonl_gz(root / "banks" / f"{b}.jsonl.gz", seqs)
        _json(root / "banks" / f"{b}.json", {"status": "ok", "meta": META})


def _spec(rng, gamma, cap, eos_ok, p):
    out, rounds = 0, []
    term = None
    while term is None:
        remaining = cap - out
        k = min(gamma, remaining)
        acc = 0
        while acc < k and rng.random() < p:
            acc += 1
        rejected = acc < k
        bonus = (not rejected) and k < remaining
        raw = acc + int(rejected) + int(bonus)
        eos = bool(eos_ok and rng.random() < 0.15)
        emitted = int(rng.integers(1, raw + 1)) if eos else raw
        out += emitted
        t = rng.uniform(0.01, 0.03, 4) * np.array([k, 1, 0.01, 0.005])
        rounds.append({"round": len(rounds), "proposed": k, "accepted": acc, "examined": acc + int(rejected),
                       "rejected": int(rejected), "bonus": int(bonus), "bonus_skipped_cap": int(not rejected and not bonus),
                       "eos": int(eos), "residual_fallback": 0, "emitted": emitted, "discarded": raw - emitted,
                       "ctx_len_start": 50 + out, "remaining": remaining, "draft_forward_calls": k,
                       "draft_tokens_fed": k + 1, "draft_catchup_tokens": 1, "target_tokens_fed": k + 1,
                       "target_cache_len_end": 50 + out, "draft_cache_len_end": 50 + out, "draft_s": t[0],
                       "verify_s": t[1], "accept_s": t[2], "cache_s": t[3]})
        if eos:
            term = "eos"
        elif out >= cap:
            term = "cap"
    return out, term, rounds


def make_bench(root, rng, its):
    p_of = {"original": 0.8, "off_policy_6304": 0.85, "off_policy_6305": 0.85, "on_policy_6304": 0.83,
            "on_policy_6305": 0.83, "off_policy_6304_unmerged": 0.85}
    for name, phase, reps in (("bench_rep1", "speed", (1,)), ("bench_rep2", "speed", (2,)),
                              ("fixed64", "fixed64", (1, 2)), ("unmerged", "unmerged", (1, 2))):
        sel = [it for it in its if it["group"] == "math"][:4] if phase == "fixed64" else its
        specs = BN.schedule(phase, sel, reps)
        recs, cols = [], {c: [] for c in BN.ROUND_COLS}
        for s in specs:
            eos_ok = phase != "fixed64" and s["group"] != "math"
            mem = {"allocated_before_bytes": 10, "peak_allocated_bytes": 20, "param_bytes_used": 100,
                   "reported_peak_bytes": int(110 + rng.integers(0, 5))}
            if s["kind"] == "target_only":
                n = int(rng.integers(1, CAP + 1)) if eos_ok and rng.random() < 0.5 else CAP
                pre = 0.04
                steps = rng.uniform(0.03, 0.035, n)
                recs.append({**s, "output_ids": rng.integers(0, 1000, n).tolist(), "output_tokens": n,
                             "termination": "eos" if n < CAP else "cap", "prefill_s": pre,
                             "total_s": pre + float(steps.sum()) + 0.001, "memory": mem})
                continue
            out, term, rounds = _spec(rng, s["gamma"], CAP, eos_ok, p_of[s["draft"]])
            for rd in rounds:
                cols["run_index"].append(s["order_index"])
                for c in BN.ROUND_COLS[1:]:
                    cols[c].append(rd[c])
            tot = {c: float(sum(rd[f"{c}_s"] for rd in rounds)) for c in ("draft", "verify", "accept", "cache")}
            rec = {**s, "output_ids": rng.integers(0, 1000, out).tolist(), "output_tokens": out, "termination": term,
                   "prefill_target_s": 0.04, "prefill_draft_s": 0.03, "host_s": 0.001, "memory": mem,
                   "n_rounds": len(rounds), "target_verification_passes": len(rounds),
                   **{f"{c}_s_total": v for c, v in tot.items()},
                   **{k: int(sum(rd[k] for rd in rounds)) for k in ("accepted", "examined", "proposed",
                                                                     "draft_forward_calls")}}
            rec["total_s"] = 0.071 + sum(tot.values())
            rec["target_passes_per_output_token"] = len(rounds) / out
            recs.append(rec)
        d = root / "bench"
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl_gz(d / f"{name}_runs.jsonl.gz", recs)
        np.savez_compressed(d / f"{name}_rounds.npz", **BN.round_arrays(cols))
        _json(d / f"{name}.json", {"status": "ok", "meta": META, "n_runs": len(recs),
                                   "summary": BN.summarize(recs)})


def _short_text(rng, it, gold):
    f = it["family"]
    r = rng.random()
    if r < 0.5:
        return gold
    if r < 0.7:
        return f"The answer is {gold}."
    return {0: "June", 1: "17", 2: "ZZ"}[f]


def make_standalone(root, rng, its):
    golds = {}
    for it in its:
        if it["domain"] == "math":
            golds[it["index"]] = f"steps #### {it['index'] + 10}"
        else:
            golds[it["index"]] = {0: MONTHS[it["index"] % 3], 1: str(it["index"] * 3), 2: "AB"}[it["family"]]
    for d in E.DRAFTS:
        recs = []
        for r in E.REPS:
            for it in its:
                g = golds[it["index"]]
                if it["domain"] == "math":
                    ans = it["index"] + 10 + (0 if rng.random() < 0.5 else 1)
                    text = rng.choice([f"so #### {ans}", f"the total is {ans}", "no idea"])
                else:
                    text = _short_text(rng, it, g)
                item = {"domain": it["domain"], "gold": g, "family": it["family"], "split": it["split"]}
                n = int(rng.integers(1, 40))
                recs.append({"draft": d, "rep": r, "item_index": it["index"], "prompt_id": it["prompt_id"],
                             "domain": it["domain"], "group": it["group"], "seed": 1, "cap": 512,
                             "output_ids": list(range(n)), "text": str(text),
                             "termination": "cap" if rng.random() < 0.2 else "eos", "output_tokens": n,
                             "total_s": 0.1, **SA.score(item, str(text))})
        write_jsonl_gz(root / "standalone" / f"{d}_responses.jsonl.gz", recs)
        _json(root / "standalone" / f"{d}.json", {"status": "ok", "meta": META, "summary": SA.summarize(recs)})


def make_train(root, rng):
    for r in E.RUNS:
        method, seed = r.rsplit("_", 1)
        ups, cum = [], 0
        sizes = [256] * (UPDATES - 1) + [64]
        for u, n in enumerate(sizes, 1):
            cum += n
            ups.append({"update": u, "cumulative_scored": cum, "positions": n, "loss": float(rng.uniform(0.1, 0.3)),
                        "kl_mean_by_category": {"math": 0.2, "short": 0.25}, "skipped": u == 3 and method == "on_policy",
                        "clip_norm": 0.9, "lr": 3e-4})
        total = cum
        pres, left, i = [], total, 0
        while left > 0:
            sc = int(min(left, rng.integers(10, 200)))
            pres.append({"presentation": i, "scored": sc, "truncated": False})
            left -= sc
            i += 1
        pres[-1]["truncated"] = True
        summary = {"n_updates": UPDATES, "scored_total": total, "skipped_updates": [u["update"] for u in ups if u["skipped"]],
                   "n_presentations": len(pres), "truncated_presentations": [pres[-1]["presentation"]],
                   "presentations_by_category": {"math": 3, "short": len(pres) - 3}, "wrap_arounds": 0,
                   "scored_by_category": {"math": total - 1000, "short": 1000},
                   "response_tokens_by_category": {"math": total - 900, "short": 1100},
                   "terminations": {"math_cap": 2, "math_eos": 1}, "final_scale": 65536.0}
        timing = {"student_rollout_s": 100.0 if method == "on_policy" else 0.0, "teacher_scoring_s": 4.0,
                  "forward_backward_s": 10.0, "optimizer_step_s": 1.0}
        timing["train_loop_s"] = sum(timing.values()) + 2.0
        _json(root / "train" / r / "run.json", {"status": "ok", "meta": META, "updates": ups, "summary": summary,
                                                "config": {"n_updates_full": UPDATES, "method": method,
                                                           "seed": int(seed)},
                                                "timing": timing, "lora": {"trainable_parameters": 1081344},
                                                "peak_gpu_memory_bytes": 123})
        write_jsonl_gz(root / "train" / r / "presentations.jsonl.gz", pres)
        per = [{"max_abs_logit_diff": float(rng.uniform(0.05, 0.3)), "argmax_agreement": 1.0, "tokens": 50}
               for _ in range(8)]
        _json(root / "merge" / f"{r}.json", {"status": "ok", "meta": META, "timing": {"merge_s": 0.04, "save_s": 1.2},
                                             "d20": {"max_abs_logit_diff": max(p["max_abs_logit_diff"] for p in per),
                                                     "per_prompt": per, "rule": "first 8 prompts"}})
    _json(root / "collection" / "teacher_collection.json",
          {"status": "ok", "meta": META, "timing": {"teacher_generation_s_total": 500.0}})


def make_costs(root, rng):
    costs = {}
    for m in ("target", *E.DRAFTS, "off_policy_6304_unmerged"):
        base = 0.033 if m == "target" else (0.04 if m.endswith("unmerged") else 0.028)
        costs[m] = {}
        for L in LENGTHS:
            cell = {}
            for k, f in (("step", 1.0), ("verify_gamma2", 0.97), ("verify_gamma4", 0.98)):
                t = (base * f * (1 + rng.normal(0, 0.01, 20))).tolist()
                cell[k] = {"median_s": float(np.median(t)), "times_s": t, "tokens_fed": 1}
            costs[m][str(L)] = cell
    _json(root / "costs" / "costs.json", {"status": "ok", "meta": META, "costs": costs, "ratios": cost_ratios(costs),
                                          "parameter_counts": {"target": 1543714304, "draft": 494032768,
                                                               "lora_adapter": 1081344}})


def make_results(root, seed=0):
    """Write a synthetic results/task3 tree under root; the sampler check and preflight files are copied from the
    committed results."""
    rng = np.random.default_rng(seed)
    its = items()
    make_banks(root, rng, its)
    make_bench(root, rng, its)
    make_standalone(root, rng, its)
    make_train(root, rng)
    make_costs(root, rng)
    real = REPO_ROOT / "results" / "task3"
    shutil.copy(real / "sampler_check.json", root / "sampler_check.json")
    (root / "preflight").mkdir(exist_ok=True)
    for n in (1, 2):
        shutil.copy(real / "preflight" / f"nb{n}_preflight.json", root / "preflight" / f"nb{n}_preflight.json")
    return its
