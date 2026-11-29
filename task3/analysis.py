"""Task 3 analysis: tables, recomputation checks, paired bootstrap, prediction verdicts, qualitative selections and
figures, from the committed Task 3 results only.

Reads files under --results (default results/task3) and writes a new directory --out.

    python -m task3.analysis --out results/task3/analysis_v3
    python -m task3.analysis --figures-only --out results/task3/figures_v3

Values stored in run JSONs (bank-evaluation cell means, benchmark summaries, standalone summaries and scores,
training summaries, cost ratios) are recomputed from the per-example files and asserted equal before any table is
written. Every table is written as CSV and JSON. --figures-only recomputes the figure tables from the committed
results, checks them against the CSV files in --analysis and writes only the figures.

Speedup metrics: the committed time ratio (target-only time / speculative time, protocol Section 3) and, added by
protocol amendment AM5 (post hoc), the throughput ratio ((speculative tokens / speculative time) / (target-only tokens
/ target-only time)) per prompt and the pooled tokens-per-second ratio; both are tabulated and neither replaces the other.

Uncertainty (protocol D18): paired percentile bootstrap over prompts, 10,000 resamples, seed 6304; repetitions are
averaged within a prompt first (pooled counts are summed over repetitions within a prompt); each training seed is
reported separately. Stored values are unrounded.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from common import bootstrap as B
from common.io import read_jsonl, sha256_file, write_json_new
from common.paths import REPO_ROOT
from common.runmeta import RunRecorder
from task1.analysis import AnalysisError, check, committed_check, write_csv  # noqa: F401
from task3.bankeval import AGG_BINS, BANKS, BIN_NAMES, METRICS, cell_means
from task3.bench import ROUND_COLS
from task3.bench import summarize as bench_summarize
from task3.costs import ratios as cost_ratios
from task3.evalsetup import DRAFTS, GAMMAS, GROUPS, REPS, RUNS
from task3.scorer import SCORER_ID, score_math, score_short
from task3.standalone import summarize as standalone_summarize

ANALYSIS_ID = "t3-analysis-v2"
ROUND_RULE = "stored values are unrounded; displayed values use 4 significant digits (Python format '.4g')"
REL_TOL = 1e-9
BOOT_RESAMPLES = B.DEFAULT_RESAMPLES
BOOT_SEED = B.DEFAULT_SEED
DRAFT_LABEL = {"original": "original", "off_policy_6304": "off-policy seed 6304",
               "off_policy_6305": "off-policy seed 6305", "on_policy_6304": "on-policy seed 6304",
               "on_policy_6305": "on-policy seed 6305"}
BANK_LABEL = {"teacher": "(i) target", "original_draft": "(ii) original draft",
              "exact_spec_original_gamma4": "(iii) speculative, original draft, gamma 4",
              **{f"own_{r}": f"own rollouts of {DRAFT_LABEL[r]}" for r in RUNS}}
STUDENT_BANKS = ("original_draft",) + tuple(f"own_{r}" for r in RUNS)
GROUP_LABEL = {"math": "mathematics", "familiar": "familiar templates", "shifted": "shifted templates", "all": "all"}
PRIMARY_BIN = "1-64"
DIFF_BINS = ("1-64", "65-192", "all")
SEED_PAIRS = ((6304, "on_policy_6304", "off_policy_6304"), (6305, "on_policy_6305", "off_policy_6305"))
LEN_BINS = ((1, 16), (17, 32), (33, 63), (64, 64))
REF_LENGTH = "128"
TESTS = {
    "toy_chi_squared_and_negative_control": ["tests/test_t3_sampler_toy.py::test_sampler_check_entry_point_small",
                                             "tests/test_t3_sampler_toy.py::test_exact_law_of_positive_residual_equals_target",
                                             "tests/test_t3_sampler_toy.py::test_negative_control_expected_statistic_above_200",
                                             "tests/test_t3_sampler_toy.py::test_toy_round_structure_gamma4_at_length3"],
    "cache_rollback": ["tests/test_t3_spec_qwen.py::test_cache_consistency_random_draft",
                       "tests/test_t3_sampler_toy.py::test_markov_lm_rows_and_crop",
                       "tests/test_t3_spec_qwen.py::test_forced_rejection_at_first_proposal"],
    "bonus_token": ["tests/test_t3_spec_qwen.py::test_full_acceptance_when_draft_equals_target"],
    "eos": ["tests/test_t3_spec_qwen.py::test_eos_inside_round_ends_generation"],
    "cap": ["tests/test_t3_spec_qwen.py::test_cap_handling"],
    "target_only_reference": ["tests/test_t3_spec_qwen.py::test_target_only_matches_manual_loop",
                              "tests/test_t3_spec_qwen.py::test_same_seed_same_output"],
}
QUAL_RULE = ("protocol D19: (a) bank (i), all saved positions; per workload group the 2 positions with the largest "
             "|TV(on-policy seed 6304) - TV(off-policy seed 6304)| and the 2 with the largest TV(original) - "
             "TV(off-policy seed 6304); ties broken by prompt index then position; top-5 tokens of the target and the "
             "five drafts. (b) speed benchmark, gamma 4, repetition 1, original draft: per workload group the prompt "
             "with the median paired speedup (lower median for an even count) and the prompt with the lowest; all "
             "five drafts at gamma 4, repetition 1, and the target-only run paired with the original draft")


def fmt(v):
    return "n/a" if v is None else f"{v:.4g}"


def close(a, b, tol=REL_TOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def deep_close(a, b, path="") -> list:
    """Paths where two JSON-like objects differ (floats compared with REL_TOL)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys {sorted(set(a) ^ set(b))}"]
        return [x for k in a for x in deep_close(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length"]
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in deep_close(u, v, f"{path}[{i}]")]
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        return [] if a == b else [f"{path}: {a!r} != {b!r}"]
    return [] if close(float(a), float(b)) else [f"{path}: {a!r} != {b!r}"]


# ------------------------------------------------------------------------------------------------ inputs
class Inputs:
    """Reads files under the results root and records the sha256 of each file read."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.read = {}

    def _rec(self, p: Path):
        self.read[str(p)] = sha256_file(p)

    def json(self, rel):
        p = self.root / rel
        self._rec(p)
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)

    def jsonl(self, rel):
        p = self.root / rel
        self._rec(p)
        return read_jsonl(p)

    def npz(self, rel):
        p = self.root / rel
        self._rec(p)
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def _ok(run, name):
    check(run.get("status") == "ok", f"{name}: status {run.get('status')!r}")


def load(inp: Inputs) -> dict:
    D = {"bank": {}, "bankseq": {}, "bench": {}, "standalone": {}, "train": {}, "merge": {}}
    for b in BANKS:
        run = inp.json(f"bankeval/{b}.json")
        _ok(run, b)
        D["bank"][b] = {"run": run, "a": inp.npz(f"bankeval/{b}.npz")}
        brun = inp.json(f"banks/{b}.json")
        _ok(brun, f"bank {b}")
        D["bankseq"][b] = {r["prompt_index"]: r for r in inp.jsonl(f"banks/{b}.jsonl.gz")
                           if r["record_type"] == "sequence"}
    for ph in ("bench_rep1", "bench_rep2", "fixed64", "unmerged"):
        run = inp.json(f"bench/{ph}.json")
        _ok(run, ph)
        D["bench"][ph] = {"run": run, "runs": inp.jsonl(f"bench/{ph}_runs.jsonl.gz"),
                          "rounds": inp.npz(f"bench/{ph}_rounds.npz")}
    for d in DRAFTS:
        run = inp.json(f"standalone/{d}.json")
        _ok(run, f"standalone {d}")
        D["standalone"][d] = {"run": run, "responses": inp.jsonl(f"standalone/{d}_responses.jsonl.gz")}
    for r in RUNS:
        run = inp.json(f"train/{r}/run.json")
        _ok(run, f"train {r}")
        D["train"][r] = {"run": run, "presentations": inp.jsonl(f"train/{r}/presentations.jsonl.gz")}
        D["merge"][r] = inp.json(f"merge/{r}.json")
        _ok(D["merge"][r], f"merge {r}")
    D["collection"] = inp.json("collection/teacher_collection.json")
    _ok(D["collection"], "collection")
    D["costs"] = inp.json("costs/costs.json")
    _ok(D["costs"], "costs")
    D["sampler"] = inp.json("sampler_check.json")
    _ok(D["sampler"], "sampler check")
    D["preflight"] = {n: inp.json(f"preflight/nb{n}_preflight.json") for n in (1, 2)}
    for n, p in D["preflight"].items():
        _ok(p, f"preflight {n}")
    return D


# ------------------------------------------------------------------------------------------------ checks
def check_bankeval(D):
    for b, x in D["bank"].items():
        a = x["a"]
        got = cell_means(a, a["group"], a["bin"])
        bad = deep_close(got, x["run"]["means"], f"bankeval {b}")
        check(not bad, f"bankeval {b}: stored means differ from the npz: {bad[:3]}")
        check(len(a["position"]) == x["run"]["n_positions"], f"bankeval {b}: position count")
        for p in np.unique(a["prompt_index"]):
            seq = D["bankseq"][b][int(p)]
            m = a["prompt_index"] == p
            check(list(a["position"][m]) == seq["positions"], f"bankeval {b}: positions of prompt {p} differ")
        tv = a["tv"]
        check(np.allclose(a["one_minus_tv"], 1 - tv, rtol=0, atol=1e-12), f"bankeval {b}: 1 - TV")
    return {"bankeval": "token-weighted cell means recomputed from each npz equal run JSON; positions equal the bank"}


def check_bench(D):
    for ph, x in D["bench"].items():
        recs = x["runs"]
        got = bench_summarize(recs)
        bad = deep_close(got, x["run"]["summary"], f"bench {ph}")
        check(not bad, f"bench {ph}: stored summary differs from the run records: {bad[:3]}")
        check(len(recs) == x["run"]["n_runs"], f"bench {ph}: run count")
        rd = x["rounds"]
        idx = rd["run_index"]
        by = {r["order_index"]: r for r in recs}
        spec = [r for r in recs if r["kind"] == "speculative"]
        sums = {c: np.bincount(idx, weights=rd[c], minlength=len(recs)) for c in
                ("accepted", "examined", "proposed", "draft_forward_calls", "emitted")}
        nround = np.bincount(idx, minlength=len(recs))
        for r in spec:
            i = r["order_index"]
            for c in ("accepted", "examined", "proposed", "draft_forward_calls"):
                check(int(sums[c][i]) == r[c], f"bench {ph}: rounds {c} of run {i}")
            check(int(nround[i]) == r["target_verification_passes"] == r["n_rounds"], f"bench {ph}: rounds of {i}")
            check(int(sums["emitted"][i]) == r["output_tokens"] == len(r["output_ids"]), f"bench {ph}: tokens {i}")
            check(r["accepted"] <= r["examined"] <= r["proposed"], f"bench {ph}: CF5 counts of run {i}")
            check(r["target_passes_per_output_token"] >= 1 / (r["gamma"] + 1) - 1e-12, f"bench {ph}: CF5 passes {i}")
        check(set(idx.tolist()) <= {r["order_index"] for r in spec}, f"bench {ph}: rounds of non-speculative runs")
        check(all(by[i]["kind"] == "speculative" for i in set(idx.tolist())), f"bench {ph}: round index")
    return {"bench": "per-condition summaries recomputed from run records equal run JSON; per-run counts recomputed "
                     "from the round arrays; accepted <= examined <= proposed and passes per token >= 1/(gamma+1)"}


def check_standalone(D):
    for d, x in D["standalone"].items():
        recs = x["responses"]
        for r in recs:
            if r["domain"] == "math":
                s = score_math(r["text"], r["gold"])
                ok = (s["correct"] == r["correct"] and s["prediction"] == r["extracted"]
                      and s["extractable"] == r["extractable"])
            else:
                fam, form = r["template"].split("_")
                s = score_short(r["text"], r["gold"], int(fam), form)
                ok = s["correct"] == r["correct"] and s["format_ok"] == r["format_ok"]
            check(ok and r["scorer_id"] == SCORER_ID, f"standalone {d}: rescoring differs for {r['prompt_id']}")
        bad = deep_close(standalone_summarize(recs), x["run"]["summary"], f"standalone {d}")
        check(not bad, f"standalone {d}: stored summary differs: {bad[:3]}")
    return {"standalone": f"every response rescored with {SCORER_ID}; summaries recomputed equal run JSON"}


def check_train(D):
    for r, x in D["train"].items():
        run, ups = x["run"], x["run"]["updates"]
        s = run["summary"]
        check(len(ups) == s["n_updates"] == run["config"]["n_updates_full"], f"train {r}: update count")
        check(sum(u["positions"] for u in ups) == s["scored_total"] == ups[-1]["cumulative_scored"],
              f"train {r}: scored tokens")
        check([u["update"] for u in ups if u["skipped"]] == s["skipped_updates"], f"train {r}: skipped updates")
        pres = x["presentations"]
        check(len(pres) == s["n_presentations"], f"train {r}: presentations")
        check(sum(p["scored"] for p in pres) == s["scored_total"], f"train {r}: presentation scored tokens")
        check([p["presentation"] for p in pres if p["truncated"]] == s["truncated_presentations"],
              f"train {r}: truncated presentations")
    return {"train": "update count, scored tokens, skipped updates and truncations recomputed from updates and "
                     "presentations equal the run summary"}


def check_costs(D):
    c = D["costs"]
    bad = deep_close(cost_ratios(c["costs"]), c["ratios"], "costs")
    check(not bad, f"costs: stored ratios differ from the medians: {bad[:3]}")
    for m, per in c["costs"].items():
        for L, cell in per.items():
            for k, v in cell.items():
                check(close(float(np.median(v["times_s"])), v["median_s"]), f"costs {m} {L} {k}: median")
    return {"costs": "medians recomputed from stored times; c and v_gamma recomputed equal run JSON"}


# ------------------------------------------------------------------------------------------------ bootstrap
class Boot:
    """Count matrices of the common paired bootstrap draws: W[b, j] = times unit j is drawn in resample b."""

    def __init__(self, n_resamples=BOOT_RESAMPLES, seed=BOOT_SEED):
        self.n, self.seed, self._cache = n_resamples, seed, {}

    def W(self, n_units, seed=None):
        seed = self.seed if seed is None else seed
        key = (n_units, seed)
        if key not in self._cache:
            parts = []
            for idx in B._draws(n_units, self.n, seed):
                w = np.zeros((idx.shape[0], n_units))
                np.add.at(w, (np.repeat(np.arange(idx.shape[0]), n_units), idx.ravel()), 1.0)
                parts.append(w)
            self._cache[key] = np.concatenate(parts)
        return self._cache[key]


def interval(values):
    v = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        return [None, None]
    lo, hi = np.percentile(v, B.PERCENTILES)
    return [float(lo), float(hi)]


def ratio_ci(W, num, den):
    """Ratio of sums over resampled units; None when a resample has an empty denominator."""
    d = W @ den
    if np.any(d <= 0):
        return [None, None]
    return interval((W @ num) / d)


def boot_row(point, ci, **kw):
    if {"point", "ci_low", "ci_high", "n_resamples", "seed"} & set(kw):
        raise ValueError(f"reserved bootstrap keys in {sorted(kw)}")
    return {**kw, "point": point, "ci_low": ci[0], "ci_high": ci[1], "n_resamples": BOOT_RESAMPLES,
            "seed": BOOT_SEED}


# ------------------------------------------------------------------------------------------------ banks
def bank_units(D):
    """Prompt indices (sorted) and their groups, identical across banks."""
    ref = None
    for b, x in D["bank"].items():
        a = x["a"]
        u = {int(p): GROUPS[int(g)] for p, g in zip(a["prompt_index"], a["group"])}
        check(ref is None or u == ref, f"bank {b}: prompt set or groups differ from the other banks")
        ref = u
    return sorted(ref), ref


def bank_sums(D, b, units, bins, metric, drafts=DRAFTS):
    """(sums [n_units, n_drafts], counts [n_units]) of one metric over the positions in `bins`."""
    a = D["bank"][b]["a"]
    m = np.isin(a["bin"], AGG_BINS[bins])
    pos = {u: i for i, u in enumerate(units)}
    rows = np.array([pos.get(int(p), -1) for p in a["prompt_index"]])
    m &= rows >= 0
    cnt = np.bincount(rows[m], minlength=len(units)).astype(float)
    cols = [DRAFTS.index(d) for d in drafts]
    vals = a[metric][m][:, cols].astype(np.float64)
    s = np.zeros((len(units), len(cols)))
    np.add.at(s, rows[m], vals)
    return s, cnt


def bank_cells(D):
    """Token-weighted means per bank x draft x group x bin with n (empty cells empty)."""
    out = []
    for b, x in D["bank"].items():
        means = x["run"]["means"]
        for d in DRAFTS:
            for g in (*GROUPS, "all"):
                for bn in (*BIN_NAMES, "1-64", "all"):
                    c = means["drafts"][d][g][bn]
                    out.append({"bank": b, "bank_label": BANK_LABEL[b], "draft": d, "draft_label": DRAFT_LABEL[d],
                                "group": g, "bin": bn, "n_positions": c["n"],
                                **{k: c[k] for k in METRICS},
                                "target_entropy": means["target_entropy"][g][bn]["target_entropy"]})
    return out


def bank_comparisons():
    comps = [(d, "original", f"{DRAFT_LABEL[d]} minus original") for d in RUNS]
    comps += [(on, off, f"on-policy minus off-policy, seed {s}") for s, on, off in SEED_PAIRS]
    return comps


def bank_diffs(D, boot):
    """Paired bootstrap over prompts of token-weighted differences between drafts on the same positions."""
    units, grp = bank_units(D)
    out = []
    for b in BANKS:
        for g in ("all", *GROUPS):
            uu = units if g == "all" else [u for u in units if grp[u] == g]
            W = boot.W(len(uu))
            for bn in DIFF_BINS:
                for metric in METRICS:
                    s, cnt = bank_sums(D, b, uu, bn, metric)
                    n = int(cnt.sum())
                    for x, y, label in bank_comparisons():
                        dif = s[:, DRAFTS.index(x)] - s[:, DRAFTS.index(y)]
                        point = float(dif.sum() / n) if n else None
                        ci = ratio_ci(W, dif, cnt) if n else [None, None]
                        out.append(boot_row(point, ci, bank=b, comparison=label, a=y, b=x, group=g, bin=bn,
                                            metric=metric, n_positions=n, n_prompts=len(uu)))
    return out


def _seq_vals(D, b, units):
    seq = D["bankseq"][b]
    length = np.array([seq[u]["source_length"] for u in units], float)
    eos64 = np.array([float(seq[u]["termination_reason"] == "eos" and seq[u]["source_length"] <= 64) for u in units])
    return length, eos64


def consistency(D, boot):
    """Section 3 check of bank (iii) against bank (i): per-prompt means, bootstrap of the (iii) - (i) difference."""
    units, grp = bank_units(D)
    out = []
    for g in ("all", *GROUPS):
        uu = units if g == "all" else [u for u in units if grp[u] == g]
        W = boot.W(len(uu))
        per = {}
        for b in ("teacher", "exact_spec_original_gamma4"):
            a = D["bank"][b]["a"]
            pos = {u: i for i, u in enumerate(uu)}
            rows = np.array([pos.get(int(p), -1) for p in a["prompt_index"]])
            m = rows >= 0
            cnt = np.bincount(rows[m], minlength=len(uu)).astype(float)
            ent = np.bincount(rows[m], weights=a["target_entropy"][m], minlength=len(uu))
            omt = np.bincount(rows[m], weights=a["one_minus_tv"][m][:, DRAFTS.index("original")], minlength=len(uu))
            check(np.all(cnt > 0), f"consistency: a prompt without saved positions in bank {b}")
            length, eos64 = _seq_vals(D, b, uu)
            per[b] = {"mean_target_entropy": ent / cnt, "mean_original_one_minus_tv": omt / cnt,
                      "response_length": length, "eos_within_64": eos64}
        for k in per["teacher"]:
            x, y = per["teacher"][k], per["exact_spec_original_gamma4"][k]
            d = y - x
            out.append(boot_row(float(d.mean()), interval(W @ d / len(uu)), quantity=k, group=g,
                                bank_i_mean=float(x.mean()), bank_iii_mean=float(y.mean()), n_prompts=len(uu),
                                statistic="mean over prompts of (iii) minus (i)"))
    return out


# ------------------------------------------------------------------------------------------------ speculative
def shat(alpha, gamma, c, v):
    alpha = np.asarray(alpha, dtype=np.float64)
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even(gamma, c, v, tol=1e-12):
    """Smallest alpha in [0, 1] with 1 + sum alpha^j > gamma c + v (bisection), or None."""
    rhs = gamma * c + v

    def f(a):
        return 1 + sum(a ** j for j in range(1, gamma + 1)) - rhs

    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if f(mid) > 0 else (mid, hi)
    return hi


def depth_counts(rec_rounds, gamma):
    """Per depth d = 1..gamma: (examined at d, accepted at d) from per-round (proposed, accepted)."""
    prop, acc = rec_rounds
    ex = np.array([np.sum((prop >= d) & (acc >= d - 1)) for d in range(1, gamma + 1)], float)
    ac = np.array([np.sum(acc >= d) for d in range(1, gamma + 1)], float)
    return ex, ac


def iid_prefix(alpha1, prop):
    """Mean accepted proposals per round predicted by i.i.d. acceptance with probability alpha1."""
    return float(np.mean([sum(alpha1 ** i for i in range(1, int(k) + 1)) for k in prop])) if len(prop) else None


def _rounds_by_run(x):
    rd = x["rounds"]
    order = np.argsort(rd["run_index"], kind="stable")
    idx = rd["run_index"][order]
    out = {}
    bounds = np.flatnonzero(np.diff(idx)) + 1
    for seg in np.split(np.arange(len(idx)), bounds):
        if len(seg):
            rows = order[seg]
            out[int(idx[seg[0]])] = {c: rd[c][rows] for c in ROUND_COLS}
    return out


def per_prompt(D, phases):
    """Per (draft, gamma): per-item arrays (items sorted) with repetitions averaged (ratios, rates, times) or
    summed (counts); and per-run rows for length bins. Target-only partner: same repetition and pair index."""
    P, runs = {}, []
    for ph in phases:
        x = D["bench"][ph]
        rr = _rounds_by_run(x)
        pair = {(r["rep"], r["pair_index"]): r for r in x["runs"] if r["kind"] == "target_only"}
        for r in x["runs"]:
            if r["kind"] != "speculative":
                continue
            t = pair[(r["rep"], r["pair_index"])]
            check(t["paired_draft"] == r["draft"] and t["paired_gamma"] == r["gamma"] and t["seed"] == r["seed"]
                  and t["item_index"] == r["item_index"], f"{ph}: target-only partner of run {r['order_index']}")
            rd = rr[r["order_index"]]
            ex, ac = depth_counts((rd["proposed"], rd["accepted"]), r["gamma"])
            row = {"draft": r["draft"], "gamma": r["gamma"], "rep": r["rep"], "item": r["item_index"],
                   "group": r["group"], "prompt_id": r["prompt_id"], "ratio": t["total_s"] / r["total_s"],
                   "accepted": r["accepted"], "examined": r["examined"], "proposed": r["proposed"],
                   "passes": r["target_verification_passes"], "tokens": r["output_tokens"],
                   "draft_calls": r["draft_forward_calls"], "lat": r["total_s"], "lat_t": t["total_s"],
                   "tps": r["output_tokens"] / r["total_s"], "tps_t": t["output_tokens"] / t["total_s"],
                   "thr": (r["output_tokens"] / r["total_s"]) / (t["output_tokens"] / t["total_s"]),
                   "tok_t": t["output_tokens"], "lat_sum": r["total_s"], "lat_t_sum": t["total_s"],
                   "eos": float(r["termination"] == "eos"), "cap": float(r["termination"] == "cap"),
                   "eos_t": float(t["termination"] == "eos"),
                   "prefill": r["prefill_target_s"] + r["prefill_draft_s"], "prefill_t": t["prefill_s"],
                   "host": r["host_s"], "mem": r["memory"]["reported_peak_bytes"],
                   "mem_t": t["memory"]["reported_peak_bytes"], "rounds": r["n_rounds"],
                   **{f"{c}_s": r[f"{c}_s_total"] for c in ("draft", "verify", "accept", "cache")},
                   "ex_d": ex, "ac_d": ac, "prop_rounds": rd["proposed"]}
            runs.append(row)
    for key in {(r["draft"], r["gamma"]) for r in runs}:
        rows = [r for r in runs if (r["draft"], r["gamma"]) == key]
        items = sorted({r["item"] for r in rows})
        by = {j: [r for r in rows if r["item"] == j] for j in items}
        nrep = {len(v) for v in by.values()}
        check(len(nrep) == 1, f"{key}: unequal repetitions per item")
        arr = {"items": np.array(items), "group": [by[j][0]["group"] for j in items],
               "prompt_id": [by[j][0]["prompt_id"] for j in items], "n_reps": nrep.pop()}
        for k in ("ratio", "thr", "lat", "lat_t", "tps", "tps_t", "prefill", "prefill_t", "host"):
            arr[k] = np.array([np.mean([r[k] for r in by[j]]) for j in items])
        for k in ("accepted", "examined", "proposed", "passes", "tokens", "draft_calls", "eos", "cap", "eos_t",
                  "rounds", "draft_s", "verify_s", "accept_s", "cache_s", "tok_t", "lat_sum", "lat_t_sum"):
            arr[k] = np.array([np.sum([r[k] for r in by[j]]) for j in items], float)
        arr["ex_d"] = np.array([np.sum([r["ex_d"] for r in by[j]], axis=0) for j in items])
        arr["ac_d"] = np.array([np.sum([r["ac_d"] for r in by[j]], axis=0) for j in items])
        arr["mem"] = [r["mem"] for r in rows]
        arr["mem_t"] = [r["mem_t"] for r in rows]
        arr["prop_rounds"] = np.concatenate([r["prop_rounds"] for r in rows])
        P[key] = arr
    return P, runs


def _sel(arr, g):
    return np.ones(len(arr["items"]), bool) if g == "all" else np.array([x == g for x in arr["group"]])


def cv(D):
    at = D["costs"]["ratios"]["at_ref"]
    check(str(at["length"]) == REF_LENGTH, "costs: reference length")
    return at["c"], at["v"]


def _pooled_tps_ratio(tok, lat, tok_t, lat_t):
    """Pooled tokens per second of the speculative runs over pooled tokens per second of the target-only runs."""
    return (tok / lat) / (tok_t / lat_t)


def spec_rows(D, P, boot, groups=("all",)):
    """Per draft x gamma (x group): system metrics, measured S with interval, S_hat, break-even alpha."""
    c, v = cv(D)
    out = []
    for d in DRAFTS:
        for g in GAMMAS:
            A = P[(d, g)]
            for grp in groups:
                m = _sel(A, grp)
                n = int(m.sum())
                W = boot.W(n)
                sub = {k: (A[k][m] if isinstance(A[k], np.ndarray) and len(A[k]) == len(m) else None) for k in A}
                alpha = sub["accepted"].sum() / sub["examined"].sum()
                S = float(sub["ratio"].mean())
                S_b = W @ sub["ratio"] / n
                thr = float(sub["thr"].mean())
                thr_b = W @ sub["thr"] / n
                pool = _pooled_tps_ratio(sub["tokens"].sum(), sub["lat_sum"].sum(), sub["tok_t"].sum(),
                                         sub["lat_t_sum"].sum())
                pool_b = _pooled_tps_ratio(W @ sub["tokens"], W @ sub["lat_sum"], W @ sub["tok_t"],
                                           W @ sub["lat_t_sum"])
                a_b = (W @ sub["accepted"]) / (W @ sub["examined"])
                sh = float(shat(alpha, g, c[d], v[f"gamma{g}"]))
                sh_b = shat(a_b, g, c[d], v[f"gamma{g}"])
                be = break_even(g, c[d], v[f"gamma{g}"])
                rounds = sub["rounds"].sum()
                row = {"draft": d, "draft_label": DRAFT_LABEL[d], "gamma": g, "group": grp, "n_prompts": n,
                       "n_runs": int(n * A["n_reps"]),
                       "accepted_per_examined": float(alpha),
                       "accepted_per_examined_ci": ratio_ci(W, sub["accepted"], sub["examined"]),
                       "accepted_per_proposed": float(sub["accepted"].sum() / sub["proposed"].sum()),
                       "mean_accepted_prefix_per_verification": float(sub["accepted"].sum() / sub["passes"].sum()),
                       "target_passes_per_output_token": float(sub["passes"].sum() / sub["tokens"].sum()),
                       "draft_forward_passes": int(sub["draft_calls"].sum()),
                       "draft_forward_passes_per_output_token": float(sub["draft_calls"].sum() / sub["tokens"].sum()),
                       "output_tokens": int(sub["tokens"].sum()),
                       "tokens_per_s": float(sub["tps"].mean()), "tokens_per_s_target_only": float(sub["tps_t"].mean()),
                       "latency_s": float(sub["lat"].mean()), "latency_s_target_only": float(sub["lat_t"].mean()),
                       "eos_count": int(sub["eos"].sum()), "cap_count": int(sub["cap"].sum()),
                       "eos_count_target_only": int(sub["eos_t"].sum()),
                       "prefill_s": float(sub["prefill"].mean()), "prefill_s_target_only": float(sub["prefill_t"].mean()),
                       "host_s": float(sub["host"].mean()),
                       **{f"per_round_{k}_ms": float(1e3 * sub[f"{k}_s"].sum() / rounds)
                          for k in ("draft", "verify", "accept", "cache")},
                       "S_measured": S, "S_ci": interval(S_b), "S_minus_1_ci": interval(S_b - 1),
                       "alpha_hat": float(alpha), "c": c[d], "v_gamma": v[f"gamma{g}"], "S_hat": sh,
                       "S_hat_ci": interval(sh_b), "S_minus_S_hat": S - sh, "S_minus_S_hat_ci": interval(S_b - sh_b),
                       "abs_rel_gap_S_vs_S_hat": abs(S - sh) / sh,
                       "throughput_ratio": thr, "throughput_ratio_ci": interval(thr_b),
                       "throughput_ratio_minus_1_ci": interval(thr_b - 1),
                       "pooled_tps_ratio": float(pool), "pooled_tps_ratio_ci": interval(pool_b),
                       "throughput_ratio_minus_S_hat": thr - sh,
                       "throughput_ratio_minus_S_hat_ci": interval(thr_b - sh_b),
                       "abs_rel_gap_throughput_vs_S_hat": abs(thr - sh) / sh,
                       "mean_output_tokens": float(sub["tokens"].sum() / (n * A["n_reps"])),
                       "mean_output_tokens_target_only": float(sub["tok_t"].sum() / (n * A["n_reps"])),
                       "break_even_alpha": "none" if be is None else be,
                       "n_resamples": BOOT_RESAMPLES, "seed": BOOT_SEED}
                if grp == "all":
                    mm = [x for x in A["mem"] if x is not None]
                    mt = [x for x in A["mem_t"] if x is not None]
                    row.update(peak_memory_mib_max=max(mm) / 2 ** 20 if mm else None,
                               peak_memory_mib_mean=float(np.mean(mm)) / 2 ** 20 if mm else None,
                               peak_memory_mib_max_target_only=max(mt) / 2 ** 20 if mt else None)
                out.append(row)
    return out


def flat_ci(rows):
    """Split [lo, hi] list fields into *_low / *_high columns for CSV and JSON."""
    out = []
    for r in rows:
        x = {}
        for k, v in r.items():
            if k.endswith("_ci") and isinstance(v, list):
                x[k + "_low"], x[k + "_high"] = v
            else:
                x[k] = v
        out.append(x)
    return out


def spec_compare(P, boot):
    """Paired differences of each trained draft against the original: S, accepted/examined, tokens per second."""
    out = []
    for g in GAMMAS:
        o = P[("original", g)]
        n = len(o["items"])
        W = boot.W(n)
        for d in RUNS:
            A = P[(d, g)]
            check(np.array_equal(A["items"], o["items"]), f"spec compare {d}: items differ")
            for metric, f_point, f_boot in (
                    ("S_measured", lambda X: X["ratio"].mean(), lambda X: W @ X["ratio"] / n),
                    ("throughput_ratio", lambda X: X["thr"].mean(), lambda X: W @ X["thr"] / n),
                    ("tokens_per_s", lambda X: X["tps"].mean(), lambda X: W @ X["tps"] / n),
                    ("accepted_per_examined", lambda X: X["accepted"].sum() / X["examined"].sum(),
                     lambda X: (W @ X["accepted"]) / (W @ X["examined"]))):
                out.append(boot_row(float(f_point(A) - f_point(o)), interval(f_boot(A) - f_boot(o)), gamma=g,
                                    draft=d, comparison=f"{DRAFT_LABEL[d]} minus original", metric=metric,
                                    n_prompts=n))
    return out


def _valid_interval(num, den):
    """Percentile interval of num / den over the resamples with a positive denominator, and their count."""
    ok = den > 0
    if not ok.any():
        return [None, None], 0
    return interval(num[ok] / den[ok]), int(ok.sum())


def length_bins(runs, boot):
    """Per draft x gamma x speculative output-length bin: counts, acceptance, and the mean time ratio and mean
    throughput ratio over the runs in the bin with prompt-level bootstrap intervals (resamples in which no run of
    the bin is drawn are left out; their number is reported)."""
    items = sorted({r["item"] for r in runs})
    pos = {j: i for i, j in enumerate(items)}
    W = boot.W(len(items))
    out = []
    for d in DRAFTS:
        for g in GAMMAS:
            for lo, hi in LEN_BINS:
                rows = [r for r in runs if r["draft"] == d and r["gamma"] == g and lo <= r["tokens"] <= hi]
                cell = {"draft": d, "gamma": g, "output_tokens_bin": f"{lo}-{hi}" if lo != hi else f"{lo}",
                        "n_runs": len(rows)}
                if rows:
                    s = {k: sum(r[k] for r in rows) for k in ("accepted", "examined", "passes", "tokens")}
                    idx = np.array([pos[r["item"]] for r in rows])
                    cnt = np.bincount(idx, minlength=len(items)).astype(float)
                    cell.update(accepted_per_examined=s["accepted"] / s["examined"] if s["examined"] else None,
                                target_passes_per_output_token=s["passes"] / s["tokens"],
                                eos_count=int(sum(r["eos"] for r in rows)))
                    for name, key in (("mean_time_ratio", "ratio"), ("mean_throughput_ratio", "thr")):
                        v = np.bincount(idx, weights=[r[key] for r in rows], minlength=len(items))
                        ci, nv = _valid_interval(W @ v, W @ cnt)
                        cell.update({name: float(v.sum() / cnt.sum()), f"{name}_ci_low": ci[0],
                                     f"{name}_ci_high": ci[1], f"{name}_n_valid_resamples": nv})
                else:
                    cell.update(accepted_per_examined=None, target_passes_per_output_token=None, eos_count=None,
                                **{k: None for n in ("mean_time_ratio", "mean_throughput_ratio")
                                   for k in (n, f"{n}_ci_low", f"{n}_ci_high", f"{n}_n_valid_resamples")})
                out.append(cell)
    return out


def depth_rows(P, boot):
    out, diffs = [], []
    for d in DRAFTS:
        for g in GAMMAS:
            A = P[(d, g)]
            n = len(A["items"])
            W = boot.W(n)
            ex, ac = A["ex_d"], A["ac_d"]
            for k in range(g):
                out.append({"draft": d, "gamma": g, "depth": k + 1, "examined": int(ex[:, k].sum()),
                            "accepted": int(ac[:, k].sum()),
                            "acceptance": float(ac[:, k].sum() / ex[:, k].sum()) if ex[:, k].sum() else None})
            a1 = ac[:, 0].sum() / ex[:, 0].sum()
            a2 = ac[:, 1:].sum() / ex[:, 1:].sum()
            b1 = (W @ ac[:, 0]) / (W @ ex[:, 0])
            b2 = (W @ ac[:, 1:].sum(1)) / (W @ ex[:, 1:].sum(1))
            diffs.append(boot_row(float(a2 - a1), interval(b2 - b1), draft=d, gamma=g,
                                  acceptance_depth1=float(a1), acceptance_depth_ge2=float(a2),
                                  measured_mean_accepted_prefix=float(A["accepted"].sum() / A["passes"].sum()),
                                  iid_predicted_mean_accepted_prefix=iid_prefix(a1, A["prop_rounds"]), n_prompts=n,
                                  statistic="acceptance at depth >= 2 given earlier acceptance minus depth 1"))
    return out, diffs


def fixed64_rows(D, boot):
    P, _ = per_prompt(D, ("fixed64",))
    rows = spec_rows(D, P, boot)
    keep = ("draft", "draft_label", "gamma", "n_prompts", "n_runs", "S_measured", "S_ci", "throughput_ratio",
            "throughput_ratio_ci", "pooled_tps_ratio", "pooled_tps_ratio_ci", "accepted_per_examined",
            "target_passes_per_output_token", "tokens_per_s", "tokens_per_s_target_only", "latency_s",
            "latency_s_target_only", "S_hat", "eos_count", "cap_count", "n_resamples", "seed")
    return flat_ci([{k: r[k] for k in keep} for r in rows])


def unmerged_rows(D, boot):
    x = D["bench"]["unmerged"]
    rr = _rounds_by_run(x)
    un = [r for r in x["runs"] if r["draft"].endswith("_unmerged")]
    me = {(r["rep"], r["item_index"], r["gamma"]): r for r in x["runs"] if not r["draft"].endswith("_unmerged")}
    out = []
    for g in GAMMAS:
        by = {}
        for r in un:
            if r["gamma"] != g:
                continue
            m = me[(r["rep"], r["item_index"], g)]
            check(m["seed"] == r["seed"], "unmerged: seed of the merged partner")
            by.setdefault(r["item_index"], []).append((r, m))
        items = sorted(by)
        ratio = np.array([np.mean([u["total_s"] / m["total_s"] for u, m in by[j]]) for j in items])
        dpr = {k: sum(rr[w["order_index"]]["draft_s"].sum() for p in by.values() for pair in p for w in [pair[i]])
               / sum(len(rr[w["order_index"]]["draft_s"]) for p in by.values() for pair in p for w in [pair[i]])
               for k, i in (("unmerged", 0), ("merged", 1))}
        acc = {k: sum(pair[i]["accepted"] for p in by.values() for pair in p)
               / sum(pair[i]["examined"] for p in by.values() for pair in p) for k, i in (("unmerged", 0), ("merged", 1))}
        lat = {k: float(np.mean([np.mean([pair[i]["total_s"] for pair in by[j]]) for j in items]))
               for k, i in (("unmerged", 0), ("merged", 1))}
        W = boot.W(len(items))
        out.append(boot_row(float(ratio.mean()), interval(W @ ratio / len(items)), gamma=g,
                            statistic="mean over prompts of unmerged / merged speculative time (paired, same seed)",
                            latency_s_merged=lat["merged"], latency_s_unmerged=lat["unmerged"],
                            per_round_draft_ms_merged=1e3 * dpr["merged"],
                            per_round_draft_ms_unmerged=1e3 * dpr["unmerged"],
                            accepted_per_examined_merged=acc["merged"], accepted_per_examined_unmerged=acc["unmerged"],
                            n_prompts=len(items)))
    return out


def d20_rows(D):
    out = []
    for r in RUNS:
        d = D["merge"][r]["d20"]
        mx = max(p["max_abs_logit_diff"] for p in d["per_prompt"])
        check(close(mx, d["max_abs_logit_diff"]), f"D20 {r}: max over prompts")
        out.append({"run": r, "draft_label": DRAFT_LABEL[r], "max_abs_logit_diff": d["max_abs_logit_diff"],
                    "min_argmax_agreement": min(p["argmax_agreement"] for p in d["per_prompt"]),
                    "n_prompts": len(d["per_prompt"]), "tokens": sum(p["tokens"] for p in d["per_prompt"]),
                    "rule": d["rule"]})
    return out


def cost_rows(D):
    c = D["costs"]
    out = []
    for m, per in c["costs"].items():
        for L, cell in per.items():
            row = {"model": m, "context_length": int(L), "step_median_ms": 1e3 * cell["step"]["median_s"]}
            for g in GAMMAS:
                row[f"verify_gamma{g}_median_ms"] = 1e3 * cell[f"verify_gamma{g}"]["median_s"]
            row["c"] = c["ratios"]["c"].get(m, {}).get(L) if m != "target" else None
            for g in GAMMAS:
                row[f"v_gamma{g}"] = c["ratios"]["v"][L][f"gamma{g}"] if m == "target" else None
            out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ distillation
def train_curve(D):
    out = []
    for r, x in D["train"].items():
        for u in x["run"]["updates"]:
            out.append({"run": r, "update": u["update"], "cumulative_scored_tokens": u["cumulative_scored"],
                        "loss": u["loss"], "kl_mathematics": u["kl_mean_by_category"].get("math"),
                        "kl_short_form": u["kl_mean_by_category"].get("short"), "skipped": u["skipped"],
                        "clip_norm": u["clip_norm"], "lr": u["lr"]})
    return out


def collection_s(D):
    t = D["collection"]["timing"]
    return float(t["teacher_generation_s_total"])


def train_summary(D):
    pc = D["costs"]["parameter_counts"]
    out = []
    for r, x in D["train"].items():
        run, s = x["run"], x["run"]["summary"]
        ups = run["updates"]
        check(run["lora"]["trainable_parameters"] == pc["lora_adapter"], f"{r}: LoRA parameter count")
        out.append({"run": r, "draft_label": DRAFT_LABEL[r], "method": run["config"]["method"],
                    "seed": run["config"]["seed"], "updates": s["n_updates"],
                    "skipped_updates": len(s["skipped_updates"]), "skipped_update_indices": s["skipped_updates"],
                    "presentations": s["n_presentations"],
                    "presentations_mathematics": s["presentations_by_category"]["math"],
                    "presentations_short_form": s["presentations_by_category"]["short"],
                    "truncated_presentations": len(s["truncated_presentations"]), "wrap_arounds": s["wrap_arounds"],
                    "scored_tokens": s["scored_total"], "scored_mathematics": s["scored_by_category"]["math"],
                    "scored_short_form": s["scored_by_category"]["short"],
                    "response_tokens_mathematics": s["response_tokens_by_category"]["math"],
                    "response_tokens_short_form": s["response_tokens_by_category"]["short"],
                    "terminations": s["terminations"],
                    "loss_first_10_updates": float(np.mean([u["loss"] for u in ups[:10]])),
                    "loss_last_10_updates": float(np.mean([u["loss"] for u in ups[-10:]])),
                    "final_grad_scale": s["final_scale"], "peak_gpu_memory_bytes": run["peak_gpu_memory_bytes"],
                    "parameters_target": pc["target"], "parameters_draft": pc["draft"],
                    "parameters_lora_adapter": pc["lora_adapter"]})
    return out


def train_costs(D):
    """Seconds per cost component; the full teacher collection is counted for each off-policy run."""
    out = []
    coll = collection_s(D)
    for r, x in D["train"].items():
        t = x["run"]["timing"]
        mt = D["merge"][r]["timing"]
        off = x["run"]["config"]["method"] == "off_policy"
        comp = {"teacher_collection_s": coll if off else 0.0, "student_rollout_s": t["student_rollout_s"],
                "teacher_scoring_s": t["teacher_scoring_s"], "forward_backward_s": t["forward_backward_s"],
                "optimizer_step_s": t["optimizer_step_s"]}
        comp["other_train_loop_s"] = t["train_loop_s"] - sum(v for k, v in comp.items() if k != "teacher_collection_s")
        comp["merging_s"] = mt["merge_s"] + mt["save_s"]
        out.append({"run": r, "draft_label": DRAFT_LABEL[r], **comp, "total_s": sum(comp.values()),
                    "rule": "train_loop_s split into its recorded parts plus the remainder; merging = merge + save; "
                            "model load times excluded; full teacher collection counted for each off-policy run"})
    return out


# ------------------------------------------------------------------------------------------------ task
def standalone_rows(D, boot):
    out, diffs = [], []
    for d in DRAFTS:
        recs = D["standalone"][d]["responses"]
        cells = [("all", lambda r: True)] + [(g, (lambda g: lambda r: r["group"] == g)(g)) for g in GROUPS]
        cells += [(t, (lambda t: lambda r: r["template"] == t)(t)) for t in sorted({r["template"] for r in recs
                                                                              if r["template"]})]
        for name, f in cells:
            rows = [r for r in recs if f(r)]
            items = sorted({r["item_index"] for r in rows})
            per = [np.mean([x["correct"] for x in rows if x["item_index"] == j]) for j in items]
            fm = [r for r in rows if r["format_ok"] is not None]
            mx = [r for r in rows if r["extractable"] is not None]
            out.append({"draft": d, "draft_label": DRAFT_LABEL[d], "cell": name, "n_items": len(items),
                        "n_responses": len(rows), "accuracy": float(np.mean(per)),
                        **{f"accuracy_rep{k}": float(np.mean([x["correct"] for x in rows if x["rep"] == k]))
                           for k in REPS},
                        "format_compliance": float(np.mean([r["format_ok"] for r in fm])) if fm else None,
                        "format_ok_count": int(sum(r["format_ok"] for r in fm)) if fm else None,
                        "truncated": int(sum(r["termination"] == "cap" for r in rows)),
                        "unextractable": int(sum(not r["extractable"] for r in mx)) if mx else None,
                        "with_hash_marker": int(sum(r["has_hash_marker"] for r in mx)) if mx else None})
    for g in ("all", *GROUPS):
        def per_item(d):
            recs = [r for r in D["standalone"][d]["responses"] if g == "all" or r["group"] == g]
            items = sorted({r["item_index"] for r in recs})
            return items, np.array([np.mean([x["correct"] for x in recs if x["item_index"] == j]) for j in items])
        io, ao = per_item("original")
        W = boot.W(len(io))
        for d in RUNS:
            i2, a2 = per_item(d)
            check(i2 == io, f"standalone {d}: items differ from the original draft")
            diff = a2 - ao
            diffs.append(boot_row(float(diff.mean()), interval(W @ diff / len(io)), draft=d, group=g,
                                  comparison=f"{DRAFT_LABEL[d]} minus original", metric="accuracy",
                                  n_items=len(io)))
    return out, diffs


def standalone_templates(D, boot):
    """Post hoc breakdown (AM5): accuracy and format compliance per short-form template family (family index x
    familiar or shifted split), per draft, with prompt-level bootstrap intervals and paired differences against the
    original draft. A breakdown of the committed standalone responses; no new metric."""
    def per_item(d, tpl):
        recs = [r for r in D["standalone"][d]["responses"] if r["template"] == tpl]
        items = sorted({r["item_index"] for r in recs})
        by = {j: [r for r in recs if r["item_index"] == j] for j in items}
        return (items, np.array([np.mean([x["correct"] for x in by[j]]) for j in items]),
                np.array([np.mean([x["format_ok"] for x in by[j]]) for j in items]),
                sum(r["termination"] == "cap" for r in recs), len(recs))
    templates = sorted({r["template"] for r in D["standalone"]["original"]["responses"] if r["template"]})
    out, diffs = [], []
    for tpl in templates:
        fam, split = tpl.split("_")
        io, ao, fo, _, _ = per_item("original", tpl)
        W = boot.W(len(io))
        for d in DRAFTS:
            items, acc, fmt_, trunc, nresp = per_item(d, tpl)
            check(items == io, f"standalone {d} {tpl}: items differ from the original draft")
            out.append(boot_row(float(acc.mean()), interval(W @ acc / len(io)), draft=d, draft_label=DRAFT_LABEL[d],
                                template=tpl, family=int(fam), split=split, metric="accuracy",
                                n_items=len(io), n_responses=nresp,
                                truncated=int(trunc)))
            out.append(boot_row(float(fmt_.mean()), interval(W @ fmt_ / len(io)), draft=d,
                                draft_label=DRAFT_LABEL[d], template=tpl, family=int(fam), split=split,
                                metric="format_compliance", n_items=len(io), n_responses=nresp, truncated=int(trunc)))
            if d != "original":
                for metric, x, y in (("accuracy", acc, ao), ("format_compliance", fmt_, fo)):
                    dif = x - y
                    diffs.append(boot_row(float(dif.mean()), interval(W @ dif / len(io)), draft=d, template=tpl,
                                          comparison=f"{DRAFT_LABEL[d]} minus original", metric=metric,
                                          n_items=len(io)))
    return out, diffs


def deployment(D, P, costs):
    """Distillation cost / measured per-request time saved, per trained draft and gamma; 'none' without saving."""
    out = []
    tot = {r["run"]: r["total_s"] for r in costs}
    for g in GAMMAS:
        o = P[("original", g)]
        for d in RUNS:
            A = P[(d, g)]
            for ref, saving in (("original draft", float(np.mean(o["lat"] - A["lat"]))),
                                ("target-only", float(np.mean(A["lat_t"] - A["lat"])))):
                out.append({"draft": d, "draft_label": DRAFT_LABEL[d], "gamma": g, "against": ref,
                            "distillation_cost_s": tot[d], "saving_per_request_s": saving,
                            "break_even_requests": tot[d] / saving if saving > 0 else "none",
                            "rule": "saving = mean over prompts (repetitions averaged) of reference latency minus "
                                    "the draft's speculative latency, 64-token EOS-aware benchmark"})
    return out


# ------------------------------------------------------------------------------------------------ sampler
def sampler_tables(D):
    s = D["sampler"]
    table = [dict(r, symbols=json.dumps(r["symbols"])) for r in s["table"]]
    chi = [{"sampler": k.rsplit("_", 1)[0], "gamma": int(k.rsplit("gamma", 1)[1]), **v,
            "rejected_at_0_01": v["p_value"] < s["config"]["alpha"]} for k, v in sorted(s["statistics"].items())]
    pre = []
    for nb, p in D["preflight"].items():
        for prec, x in p["precisions"].items():
            for model, comps in x["summary"].items():
                for comp, v in comps.items():
                    pre.append({"notebook": nb, "precision": prec, "model": model, "comparison": comp, **v,
                                "pass": x["passes"].get(f"{model}_{comp}"), "rule": json.dumps(x["rule"])})
            pre.append({"notebook": nb, "precision": prec, "model": "both", "comparison": "cache_lengths",
                        "rows": sum(x["cache_lengths"]["rounds_checked"].values()),
                        "pass": x["cache_lengths"]["pass"], "violations": len(x["cache_lengths"]["violations"])})
    t_only = sum(1 for ph in ("bench_rep1", "bench_rep2", "fixed64") for r in D["bench"][ph]["runs"]
                 if r["kind"] == "target_only")
    extra = {"all_pass": s["all_pass"], "passes": s["passes"], "min_expected_count": s["min_expected_count"],
             "n_sequences": s["config"]["n_sequences"], "test": s["config"]["test"],
             "expected_statistic_incorrect": s["expected_statistic_incorrect"],
             "exact_correct_law_max_abs_diff": s["exact_correct_law_max_abs_diff"],
             "pooled_round_counts": s["pooled_round_counts"],
             "preflight_all_pass": {nb: p["all_pass"] for nb, p in D["preflight"].items()},
             "preflight_id": {nb: p["config"]["preflight_id"] for nb, p in D["preflight"].items()},
             "tests": TESTS, "target_only_reference_runs": t_only,
             "target_only_reference_rule": "every speculative run in the speed benchmark and the fixed-64 diagnostic "
                                           "has an adjacent target-only run on the same prompt and seed"}
    return table, chi, pre, extra


# ------------------------------------------------------------------------------------------------ predictions
def _posthoc(v="", why="", units=(), measured=None, notes=""):
    """Columns of the post hoc (AM5) throughput-ratio verdict; empty for predictions it does not concern."""
    return {"verdict_post_hoc_am5": v, "reason_post_hoc_am5": why,
            "units_post_hoc_am5": json.dumps([[u[0], u[1], u[2], u[3]] for u in units]) if units else "",
            "measured_post_hoc_am5": json.dumps(measured) if measured is not None else "",
            "metric_post_hoc_am5": "throughput ratio" if v else "", "notes_post_hoc_am5": notes}


def verdict(units, sign):
    """units: [(name, point, lo, hi)]; sign +1 predicts > 0, -1 predicts < 0 (protocol Section 5 rule)."""
    def holds(p, lo, hi, s):
        if p is None or lo is None:
            return False
        return (p > 0 and lo > 0) if s > 0 else (p < 0 and hi < 0)
    sup = [holds(p, lo, hi, sign) for _, p, lo, hi in units]
    con = [holds(p, lo, hi, -sign) for _, p, lo, hi in units]
    if all(sup):
        return "supported", ""
    if all(con):
        return "contradicted", ""
    fail = [u[0] for u, s in zip(units, sup) if not s]
    return "inconclusive", "predicted direction with an interval excluding 0 does not hold for: " + ", ".join(fail)


def _bd(T, bank, comp, metric, group="all", bn=PRIMARY_BIN):
    r = next(x for x in T["bank_differences"] if x["bank"] == bank and x["comparison"] == comp
             and x["metric"] == metric and x["group"] == group and x["bin"] == bn)
    return r["point"], r["ci_low"], r["ci_high"]


def p2_contrast(D, boot):
    """Per seed pair and student-produced bank: (on - off on bank b) - (on - off on bank (i)), token-weighted
    within each bank, prompts resampled jointly (paired by prompt)."""
    units, _ = bank_units(D)
    W = boot.W(len(units))
    out = []
    for s, on, off in SEED_PAIRS:
        si, ci = bank_sums(D, "teacher", units, PRIMARY_BIN, "one_minus_tv", drafts=(on, off))
        di = si[:, 0] - si[:, 1]
        base = di.sum() / ci.sum()
        base_b = (W @ di) / (W @ ci)
        for b in STUDENT_BANKS:
            sb, cb = bank_sums(D, b, units, PRIMARY_BIN, "one_minus_tv", drafts=(on, off))
            db = sb[:, 0] - sb[:, 1]
            pt = float(db.sum() / cb.sum() - base)
            out.append(boot_row(pt, interval((W @ db) / (W @ cb) - base_b), training_seed=s, bank=b,
                                on_minus_off_bank=float(db.sum() / cb.sum()), on_minus_off_bank_i=float(base),
                                statistic="(on - off in 1 - TV on bank) - (on - off in 1 - TV on bank (i)), "
                                          "positions 1-64", n_prompts=len(units)))
    return out


def p3_contrast(D, boot):
    """Per trained draft: gain in 1 - TV over the original on familiar minus on shifted prompts, bank (i),
    positions 1-64; the two groups are resampled independently (seed 6304 familiar, 6305 shifted)."""
    units, grp = bank_units(D)
    out = []
    for d in RUNS:
        part = {}
        for g, seed in (("familiar", BOOT_SEED), ("shifted", BOOT_SEED + 1)):
            uu = [u for u in units if grp[u] == g]
            s, c = bank_sums(D, "teacher", uu, PRIMARY_BIN, "one_minus_tv", drafts=(d, "original"))
            dif = s[:, 0] - s[:, 1]
            W = boot.W(len(uu), seed)
            part[g] = (float(dif.sum() / c.sum()), (W @ dif) / (W @ c))
        pt = part["familiar"][0] - part["shifted"][0]
        out.append(boot_row(pt, interval(part["familiar"][1] - part["shifted"][1]), draft=d,
                            gain_familiar=part["familiar"][0], gain_shifted=part["shifted"][0],
                            statistic="gain in 1 - TV over the original: familiar minus shifted, bank (i), "
                                      "positions 1-64, groups resampled independently"))
    return out


def s2_minus_s4(P, boot):
    out = []
    for d in DRAFTS:
        a, b = P[(d, 2)], P[(d, 4)]
        check(np.array_equal(a["items"], b["items"]), f"{d}: items differ between gammas")
        n = len(a["items"])
        W = boot.W(n)
        dif = a["ratio"] - b["ratio"]
        out.append(boot_row(float(dif.mean()), interval(W @ dif / n), draft=d, statistic="S_2 - S_4",
                            S_2=float(a["ratio"].mean()), S_4=float(b["ratio"].mean()), n_prompts=n))
    return out


def s2_minus_s4_throughput(P, boot):
    """Post hoc (AM5): the P7 contrast under the throughput ratio."""
    out = []
    for d in DRAFTS:
        a, b = P[(d, 2)], P[(d, 4)]
        check(np.array_equal(a["items"], b["items"]), f"{d}: items differ between gammas")
        n = len(a["items"])
        W = boot.W(n)
        dif = a["thr"] - b["thr"]
        out.append(boot_row(float(dif.mean()), interval(W @ dif / n), draft=d,
                            statistic="throughput ratio at gamma 2 minus at gamma 4 (post hoc, AM5)",
                            throughput_2=float(a["thr"].mean()), throughput_4=float(b["thr"].mean()), n_prompts=n))
    return out


def p5_verdict(c_ok, s, lo, hi):
    """P5 rule: c >= 0.5 and the original draft's S_4 < 1 (interval of S_4 - 1 below 0); the rival needs c < 0.5
    and S_4 > 1 with the interval above 0."""
    less = s < 1 and hi < 0
    more = s > 1 and lo > 0
    v = "supported" if c_ok and less else ("contradicted" if (not c_ok) and more else "inconclusive")
    return v, ("" if v != "inconclusive" else f"c >= 0.5: {c_ok}; S_4 - 1 interval [{lo}, {hi}]")


def predictions(D, T, boot):
    rows = []

    def add(pid, text, metric, units, sign, measured, notes="", post=None):
        v, why = verdict(units, sign)
        rows.append({"prediction": pid, "protocol_text": text, "metric": metric, "verdict": v,
                     "reason": why, "units": json.dumps([[u[0], u[1], u[2], u[3]] for u in units]),
                     "measured": json.dumps(measured), "notes": notes, **(post or _posthoc())})

    u = []
    for d in RUNS:
        p, lo, hi = _bd(T, "teacher", f"{DRAFT_LABEL[d]} minus original", "forward_kl")
        u.append((f"{d} forward KL", -p, -hi, -lo))
        p, lo, hi = _bd(T, "teacher", f"{DRAFT_LABEL[d]} minus original", "one_minus_tv")
        u.append((f"{d} 1 - TV", p, lo, hi))
    add("P1", "Both distilled drafts have lower forward KL and higher 1 - TV than the original on bank (i).",
        "draft minus original on bank (i), positions 1-64 (forward KL sign flipped so that > 0 is the prediction)",
        u, +1, {x[0]: x[1] for x in u})

    c2 = T["P2_contrast"]
    u = [(f"seed {r['training_seed']} {r['bank']}", r["point"], r["ci_low"], r["ci_high"]) for r in c2]
    add("P2", "The on-policy minus off-policy difference in 1 - TV is larger on student-produced banks than on "
              "bank (i).", "contrast per seed pair and student-produced bank (bank (ii) and the four own-student "
                           "banks), positions 1-64", u, +1, {x[0]: x[1] for x in u})

    c3 = T["P3_contrast"]
    u = [(r["draft"], r["point"], r["ci_low"], r["ci_high"]) for r in c3]
    add("P3", "The gain in 1 - TV over the original is smaller on shifted short-form templates than on familiar ones.",
        "gain familiar minus gain shifted (> 0 is the prediction), bank (i), positions 1-64", u, +1,
        {x[0]: x[1] for x in u})

    u = [(f"{r['draft']} gamma {r['gamma']}", r["point"], r["ci_low"], r["ci_high"]) for r in T["spec_depth_test"]]
    add("P4", "Acceptance at proposal depth >= 2 (given earlier acceptance) exceeds depth-1 acceptance.",
        "acceptance at depth >= 2 minus depth 1, speed benchmark", u, +1,
        {f"{r['draft']} gamma {r['gamma']}": {"difference": r["point"],
                                              "iid_predicted_prefix": r["iid_predicted_mean_accepted_prefix"],
                                              "measured_prefix": r["measured_mean_accepted_prefix"]}
         for r in T["spec_depth_test"]})

    c, _ = cv(D)
    s4 = next(r for r in T["spec_conditions"] if r["draft"] == "original" and r["gamma"] == 4)
    c_ok = c["original"] >= 0.5
    s_lo, s_hi = s4["S_minus_1_ci_low"], s4["S_minus_1_ci_high"]
    v, why = p5_verdict(c_ok, s4["S_measured"], s_lo, s_hi)
    t_lo, t_hi = s4["throughput_ratio_minus_1_ci_low"], s4["throughput_ratio_minus_1_ci_high"]
    vh, whyh = p5_verdict(c_ok, s4["throughput_ratio"], t_lo, t_hi)
    rows.append({"prediction": "P5", "protocol_text": "Measured c >= 0.5 on the T4 at batch 1, and the original "
                                                      "draft's measured S_4 < 1.",
                 "metric": "c (original draft, L = 128, no interval); S_4 - 1 of the original draft",
                 "verdict": v, "reason": why,
                 "units": json.dumps([["c original", c["original"], None, None],
                                      ["S_4 - 1 original", s4["S_measured"] - 1, s_lo, s_hi]]),
                 "measured": json.dumps({"c": c, "S_4_original": s4["S_measured"]}),
                 "notes": "c of every draft reported; c has no interval and is read as measured",
                 **_posthoc(vh, whyh, [["c original", c["original"], None, None],
                                       ["throughput ratio at gamma 4 - 1, original", s4["throughput_ratio"] - 1,
                                        t_lo, t_hi]], {"c": c, "throughput_ratio_4_original": s4["throughput_ratio"]})})

    sp = T["spec_conditions"]
    u = [(f"{r['draft']} gamma {r['gamma']}", r["S_minus_S_hat"], r["S_minus_S_hat_ci_low"],
          r["S_minus_S_hat_ci_high"]) for r in sp]
    rival = {f"{r['draft']} gamma {r['gamma']}": r["abs_rel_gap_S_vs_S_hat"] for r in sp}
    uh = [(f"{r['draft']} gamma {r['gamma']}", r["throughput_ratio_minus_S_hat"],
           r["throughput_ratio_minus_S_hat_ci_low"], r["throughput_ratio_minus_S_hat_ci_high"]) for r in sp]
    rivalh = {f"{r['draft']} gamma {r['gamma']}": r["abs_rel_gap_throughput_vs_S_hat"] for r in sp}
    vh, whyh = verdict(uh, -1)
    add("P6", "Measured S_gamma is below S_hat_gamma for every draft and gamma.",
        "S - S_hat; prompts resampled and both S and S_hat (through alpha_hat) recomputed", u, -1,
        {"S_minus_S_hat": {x[0]: x[1] for x in u}, "abs_rel_gap": rival},
        notes="rival |S - S_hat| / S_hat < 5% holds for " + str(sum(v < 0.05 for v in rival.values()))
              + f" of {len(rival)} conditions",
        post=_posthoc(vh, whyh, uh, {"throughput_ratio_minus_S_hat": {x[0]: x[1] for x in uh},
                                     "abs_rel_gap": rivalh},
                      notes="rival |throughput ratio - S_hat| / S_hat < 5% holds for "
                            + str(sum(v < 0.05 for v in rivalh.values())) + f" of {len(rivalh)} conditions"))

    u = [(r["draft"], r["point"], r["ci_low"], r["ci_high"]) for r in T["P7_s2_minus_s4"]]
    uh = [(r["draft"], r["point"], r["ci_low"], r["ci_high"]) for r in T["P7_throughput_s2_minus_s4"]]
    vh, whyh = verdict(uh, +1)
    add("P7", "For every draft, S_2 >= S_4.", "S_2 - S_4 per draft (paired over prompts)", u, +1,
        {x[0]: x[1] for x in u}, post=_posthoc(vh, whyh, uh, {x[0]: x[1] for x in uh}))
    return rows


# ------------------------------------------------------------------------------------------------ qualitative
def qualitative(D, P, decode):
    a = D["bank"]["teacher"]["a"]
    seq = D["bankseq"]["teacher"]
    models = ("target",) + DRAFTS
    io, ion, ioff = DRAFTS.index("original"), DRAFTS.index("on_policy_6304"), DRAFTS.index("off_policy_6304")
    recs, lines = [], ["Qualitative selections (" + QUAL_RULE + ")", ""]

    def show(i, kind, score):
        pidx, pos = int(a["prompt_index"][i]), int(a["position"][i])
        s = seq[pidx]
        prefix = s["response_token_ids"][: pos - 1]
        r = {"selection": kind, "prompt_id": s["prompt_id"], "group": GROUPS[int(a["group"][i])], "position": pos,
             "score": score, "prompt": s["prompt"], "prefix_text": decode(prefix),
             "sampled_token": decode([int(a["sampled_token_id"][i])]),
             "tv": {d: float(a["tv"][i, k]) for k, d in enumerate(DRAFTS)},
             "top5": {m: [[decode([int(t)]), float(p)] for t, p in zip(a["top5_ids"][i, k], a["top5_probs"][i, k])]
                      for k, m in enumerate(models)}}
        recs.append(r)
        lines.extend([f"== {kind} | {r['prompt_id']} ({GROUP_LABEL[r['group']]}) | position {pos} | score {score:.4f}",
                      f"prompt: {r['prompt']}", f"response prefix: {r['prefix_text']!r}",
                      f"sampled next token (target): {r['sampled_token']!r}",
                      "TV: " + ", ".join(f"{DRAFT_LABEL[d]} {v:.4f}" for d, v in r["tv"].items())])
        for m in models:
            lines.append(f"  top-5 {m if m == 'target' else DRAFT_LABEL[m]}: "
                         + ", ".join(f"{t!r} {p:.3f}" for t, p in r["top5"][m]))
        lines.append("")

    order = np.lexsort((a["position"], a["prompt_index"]))
    for g in GROUPS:
        m = order[a["group"][order] == GROUPS.index(g)]
        for kind, score in (("a: |TV on-policy 6304 - TV off-policy 6304|", np.abs(a["tv"][:, ion] - a["tv"][:, ioff])),
                            ("a: TV original - TV off-policy 6304", a["tv"][:, io] - a["tv"][:, ioff])):
            top = sorted(m, key=lambda i: -score[i])[:2]
            for i in top:
                show(int(i), kind, float(score[i]))

    runs = D["bench"]["bench_rep1"]["runs"]
    o4 = [r for r in runs if r["kind"] == "speculative" and r["draft"] == "original" and r["gamma"] == 4]
    pair = {r["pair_index"]: r for r in runs if r["kind"] == "target_only"}
    for g in GROUPS:
        cand = sorted(((pair[r["pair_index"]]["total_s"] / r["total_s"], r["item_index"], r) for r in o4
                       if r["group"] == g), key=lambda t: (t[0], t[1]))
        for kind, (ratio, j, r) in (("b: median speedup", cand[(len(cand) - 1) // 2]), ("b: lowest speedup", cand[0])):
            lines.append(f"== {kind} | {r['prompt_id']} ({GROUP_LABEL[g]}) | original draft gamma 4 repetition 1 "
                         f"speedup {ratio:.4f}")
            sel = {"selection": kind, "prompt_id": r["prompt_id"], "group": g, "speedup_original_gamma4": ratio,
                   "outputs": {}}
            t = pair[r["pair_index"]]
            sel["outputs"]["target_only"] = {"text": decode(t["output_ids"]), "termination": t["termination"],
                                             "output_tokens": t["output_tokens"], "total_s": t["total_s"]}
            for d in DRAFTS:
                x = next(y for y in runs if y["kind"] == "speculative" and y["draft"] == d and y["gamma"] == 4
                         and y["item_index"] == j)
                tt = pair[x["pair_index"]]
                sel["outputs"][d] = {"text": decode(x["output_ids"]), "termination": x["termination"],
                                     "output_tokens": x["output_tokens"], "accepted": x["accepted"],
                                     "examined": x["examined"], "total_s": x["total_s"],
                                     "speedup": tt["total_s"] / x["total_s"]}
            recs.append(sel)
            for name, o in sel["outputs"].items():
                lab = "target-only" if name == "target_only" else DRAFT_LABEL[name]
                extra = "" if name == "target_only" else (f", accepted/examined {o['accepted']}/{o['examined']}, "
                                                          f"speedup {o['speedup']:.4f}")
                lines.append(f"  [{lab}] {o['output_tokens']} tokens, {o['termination']}, {o['total_s']:.3f} s{extra}")
                lines.append("    " + o["text"].replace("\n", "\n    "))
            lines.append("")
    return recs, "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ building
FIGURE_TABLES = ("train_curve", "bank_cells", "spec_conditions", "fixed64")


def seed_differences(T):
    out = []
    tr = {r["run"]: r for r in T["train_summary"]}
    cost = {r["run"]: r for r in T["train_costs"]}
    sp = {(r["draft"], r["gamma"]): r for r in T["spec_conditions"]}
    st = {(r["draft"], r["cell"]): r for r in T["standalone"]}
    bc = {(r["bank"], r["draft"], r["group"], r["bin"]): r for r in T["bank_cells"]}
    for method in ("off_policy", "on_policy"):
        a, b = f"{method}_6304", f"{method}_6305"
        vals = {"loss_last_10_updates": lambda r: tr[r]["loss_last_10_updates"],
                "skipped_updates": lambda r: tr[r]["skipped_updates"],
                "training_total_s": lambda r: cost[r]["total_s"],
                "bank_i_one_minus_tv_1_64": lambda r: bc[("teacher", r, "all", "1-64")]["one_minus_tv"],
                "bank_i_forward_kl_1_64": lambda r: bc[("teacher", r, "all", "1-64")]["forward_kl"],
                **{f"S_{g}": (lambda g: lambda r: sp[(r, g)]["S_measured"])(g) for g in GAMMAS},
                **{f"throughput_ratio_{g}": (lambda g: lambda r: sp[(r, g)]["throughput_ratio"])(g)
                   for g in GAMMAS},
                **{f"accepted_per_examined_gamma{g}": (lambda g: lambda r: sp[(r, g)]["accepted_per_examined"])(g)
                   for g in GAMMAS},
                **{f"standalone_accuracy_{g}": (lambda g: lambda r: st[(r, g)]["accuracy"])(g)
                   for g in ("math", "familiar", "shifted")}}
        for k, f in vals.items():
            out.append({"method": method, "quantity": k, "seed_6304": f(a), "seed_6305": f(b),
                        "difference_6305_minus_6304": f(b) - f(a)})
    return out


def compute(inp: Inputs, boot=None, full=True) -> dict:
    boot = boot or Boot()
    D = load(inp)
    chk = {**check_bankeval(D), **check_bench(D), **check_standalone(D), **check_train(D), **check_costs(D)}
    P, runs = per_prompt(D, ("bench_rep1", "bench_rep2"))
    T = {"train_curve": train_curve(D), "bank_cells": bank_cells(D)}
    T["spec_conditions"] = flat_ci(spec_rows(D, P, boot))
    T["fixed64"] = fixed64_rows(D, boot)
    depth, depth_test = depth_rows(P, boot)
    T["spec_depth"], T["spec_depth_test"] = depth, depth_test
    if not full:
        return {"D": D, "T": T, "checks": chk, "P": P}
    table, chi, pre, extra = sampler_tables(D)
    T.update({"sampler_joint_table": table, "sampler_chi_squared": chi, "preflight_summary": pre,
              "train_summary": train_summary(D), "train_costs": train_costs(D),
              "bank_differences": bank_diffs(D, boot), "consistency_i_vs_iii": consistency(D, boot),
              "spec_by_workload": flat_ci(spec_rows(D, P, boot, groups=GROUPS)),
              "spec_compare_to_original": spec_compare(P, boot),
              "spec_by_output_length": flat_ci(length_bins(runs, boot)), "unmerged_vs_merged": unmerged_rows(D, boot),
              "merge_logit_error": d20_rows(D), "isolated_costs": cost_rows(D)})
    T["bank_expected_vs_measured"] = [
        {"draft": d, "draft_label": DRAFT_LABEL[d], "gamma": g,
         "bank_i_expected_acceptance_1_64": next(r["one_minus_tv"] for r in T["bank_cells"] if r["bank"] == "teacher"
                                                 and r["draft"] == d and r["group"] == "all" and r["bin"] == "1-64"),
         "measured_accepted_per_examined": next(r["accepted_per_examined"] for r in T["spec_conditions"]
                                                if r["draft"] == d and r["gamma"] == g)}
        for d in DRAFTS for g in GAMMAS]
    sa, sa_d = standalone_rows(D, boot)
    T["standalone"], T["standalone_compare_to_original"] = sa, sa_d
    T["standalone_by_template_family"], T["standalone_by_template_family_compare"] = standalone_templates(D, boot)
    T["deployment_break_even"] = deployment(D, P, T["train_costs"])
    T["seed_differences"] = seed_differences(T)
    T["P2_contrast"] = p2_contrast(D, boot)
    T["P3_contrast"] = p3_contrast(D, boot)
    T["P7_s2_minus_s4"] = s2_minus_s4(P, boot)
    T["P7_throughput_s2_minus_s4"] = s2_minus_s4_throughput(P, boot)
    T["predictions"] = predictions(D, T, boot)
    return {"D": D, "T": T, "checks": chk, "P": P, "sampler_extra": extra}


def data_sources(D):
    b = D["bank"]["teacher"]["run"]
    return {"model_revisions": D["preflight"][2]["model_revisions"],
            "bank_eval_commit": b["meta"]["git_commit"],
            "notebook_commits": sorted({x["run"]["meta"]["git_commit"] for x in D["bench"].values()}
                                       | {D["train"][r]["run"]["meta"]["git_commit"] for r in RUNS})}


def _write_table(out, name, rows):
    write_csv(out / f"{name}.csv", rows)
    write_json_new(out / f"{name}.json", rows)


def build(root, out, require_committed=True, figures=True, decode=None, boot=None):
    inp = Inputs(root)
    R = compute(inp, boot=boot)
    committed = committed_check(list(inp.read)) if require_committed else None
    D, T = R["D"], R["T"]
    if decode is None:
        from task3 import data as TD
        tok = TD.load_tokenizer("model_target")

        def decode(ids):
            return tok.decode([int(t) for t in ids], skip_special_tokens=False)
    qrecs, qtext = qualitative(D, R["P"], decode)
    out.mkdir(parents=True)
    for name, rows in T.items():
        _write_table(out, name, rows)
    write_json_new(out / "sampler_extra.json", R["sampler_extra"])
    with open(out / "qualitative.jsonl", "x", encoding="utf-8") as fh:
        for x in qrecs:
            fh.write(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n")
    with open(out / "qualitative.txt", "x", encoding="utf-8") as fh:
        fh.write(qtext)
    fig_files, info = [], {}
    if figures:
        from task3 import analysis_figures as F
        fig_files = F.make_all(T, out, info)
    summary = {
        "analysis_id": ANALYSIS_ID, "round_rule": ROUND_RULE, "scorer_id": SCORER_ID,
        "bootstrap": {"method": B.METHOD, "resamples": BOOT_RESAMPLES, "seed": BOOT_SEED,
                      "percentiles": list(B.PERCENTILES), "unit": "prompt",
                      "rule": "protocol D18: repetitions averaged (rates, times) or summed (counts) within a prompt; "
                              "token-weighted bank means use per-prompt sums and counts; each training seed separately"},
        "primary_bank_positions": "1-64 (the manual's bank positions); 65-192 reported as the long-response bank",
        "qualitative_rule": QUAL_RULE, "checks": R["checks"], "data_sources": data_sources(D),
        "tables": {k: len(v) for k, v in T.items()},
        "inputs": {str(Path(k).relative_to(Path(root))): v for k, v in sorted(inp.read.items())},
        "inputs_committed": committed, "figures": fig_files, "figure_info": info,
    }
    write_json_new(out / "summary.json", summary)
    return summary, inp


def _cell(v):
    return "" if v is None else (json.dumps(v) if isinstance(v, (list, dict)) else str(v))


def figures_only(results_root, analysis_dir, out, require_committed=True, boot=None):
    from task3 import analysis_figures as F
    inp = Inputs(results_root)
    R = compute(inp, boot=boot, full=False)
    analysis_dir = Path(analysis_dir)
    for name in FIGURE_TABLES:
        with open(analysis_dir / f"{name}.csv", newline="", encoding="utf-8") as fh:
            got = list(csv.DictReader(fh))
        ref = R["T"][name]
        check(len(got) == len(ref), f"{name}: row count differs from the recomputed table")
        for g, r in zip(got, ref):
            check(all(g[k] == _cell(r.get(k)) for k in g), f"{name}: values differ from the recomputed table")
    committed = None
    if require_committed:
        committed = committed_check([*inp.read, *(analysis_dir / f"{n}.csv" for n in FIGURE_TABLES)])
    out.mkdir(parents=True)
    info = {}
    names = F.make_all(R["T"], out, info)
    return names, info["size_inches"], committed


def _staging(out):
    if out.exists():
        sys.exit(f"refusing existing output directory: {out}")
    staging = out.with_name(out.name + ".building")
    if staging.exists():
        sys.exit(f"refusing existing staging directory: {staging}")
    return staging


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="new output directory (refused if it exists)")
    ap.add_argument("--results", default=str(REPO_ROOT / "results" / "task3"), help="results root")
    ap.add_argument("--allow-uncommitted", action="store_true", help="skip the committed-inputs check (tests)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true", help="only rebuild the figures")
    ap.add_argument("--analysis", default=str(REPO_ROOT / "results" / "task3" / "analysis_v3"),
                    help="analysis outputs whose figure tables --figures-only checks")
    return ap.parse_args(argv)


def main(argv=None, decode=None, boot=None):
    a = parse(argv)
    out = Path(a.out)
    staging = _staging(out)
    if a.figures_only:
        names, sizes, committed = figures_only(a.results, a.analysis, staging,
                                               require_committed=not a.allow_uncommitted, boot=boot)
        rec = RunRecorder(staging / "run.json", {"entry_point": "task3.analysis --figures-only", "args": vars(a),
                                                  "analysis_id": ANALYSIS_ID})
        rec.finish("ok", inputs_committed=committed, figures=names, size_inches=sizes)
        staging.rename(out)
        for n in names:
            print(f"{n}: {sizes[n][0]:.2f} x {sizes[n][1]:.2f} in")
        print(f"wrote {out}")
        return out
    summary, inp = build(a.results, staging, require_committed=not a.allow_uncommitted, figures=not a.no_figures,
                         decode=decode, boot=boot)
    rec = RunRecorder(staging / "run.json", {"entry_point": "task3.analysis", "args": vars(a),
                                              "analysis_id": ANALYSIS_ID})
    rec.finish("ok", inputs_committed=summary["inputs_committed"], n_inputs=len(inp.read),
               outputs=sorted(p.name for p in staging.iterdir() if p.name != "run.json"))
    staging.rename(out)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
