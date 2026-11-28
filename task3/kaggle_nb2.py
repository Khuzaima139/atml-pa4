"""Task 3 Kaggle notebook 2: bank evaluation, standalone accuracy, isolated costs and the timing phases (protocol AM4).

python -m task3.kaggle_nb2 locate --input-root /kaggle/input --manifest FILE --out FILE
python -m task3.kaggle_nb2 jobs --stage smoke|eval|timing --jobs-dir DIR --artifacts DIR [--plan FILE] [--results DIR]
       [--status DIR] [--preflight FILE] [test options: --device --dtype --target-path --draft-path --banks-dir
       --merge-dir --train-dir --collection]
python -m task3.kaggle_nb2 smoke-check --jobs-dir DIR
python -m task3.kaggle_nb2 plan --jobs-dir DIR [--budget-h 10.5] [--session-h 11.5] [--elapsed-s S] [--vram-gib 14]
       [--out FILE]
python -m task3.kaggle_nb2 summary|timing|check|final --stages eval timing --jobs-dir DIR ...
python -m task3.kaggle_nb2 zip --out FILE --include PATH ...

Inventory. Evaluation phase on both GPUs (assigned by the plan, longest projected job first to the queue that frees
first): bankeval_<bank> for the 7 banks and standalone_<draft> for the 5 drafts. Timing phase on GPU 0 alone, GPU 1
idle (AM4): costs, bench_rep1, bench_rep2, fixed64, unmerged. Smoke (outputs under /kaggle/tmp/t3_smoke2): bank
evaluation of the longest bank sequence, standalone accuracy of the longest mathematics and longest short-form prompt
(cap 512 / 32), the full isolated-cost measurement, the speed benchmark (repetition 1) on the longest mathematics and
short-form prompts, the fixed-64 diagnostic on the longest fixed-64 prompt and the unmerged phase on the longest
mathematics and short-form prompts. `jobs` refuses every stage unless the preflight JSON passes the FP32 and FP16
rules (AM3).
"""
import argparse
import heapq
import json
import sys
from pathlib import Path

from .kaggle_nb1 import GiB, _load_json, _sha256, _status, _write_new, make_zip

SAFETY = 1.2
JOB_OVERHEAD_S = 60.0
STAGGER_S = 60.0
N_HELDOUT = 120
N_MATH = 60
BANK_NAMES = ("teacher", "original_draft", "exact_spec_original_gamma4", "own_off_policy_6304",
              "own_off_policy_6305", "own_on_policy_6304", "own_on_policy_6305")
DRAFTS = ("original", "off_policy_6304", "off_policy_6305", "on_policy_6304", "on_policy_6305")
TIMING = ("costs", "bench_rep1", "bench_rep2", "fixed64", "unmerged")
STAGES = ("smoke", "eval", "timing")
PREFLIGHT = "results/task3/preflight/nb2_preflight.json"
MANIFEST = "results/task3/nb1_artifacts_manifest.json"
DEFAULTS = {
    "smoke": {"results": "/kaggle/tmp/t3_smoke2", "status": "notes/kaggle_status_smoke",
              "logs": "notes/kaggle_logs_smoke", "prefix": "smoke_"},
    "eval": {"results": "results/task3", "status": "notes/kaggle_status", "logs": "notes/kaggle_logs", "prefix": ""},
    "timing": {"results": "results/task3", "status": "notes/kaggle_status", "logs": "notes/kaggle_logs",
               "prefix": ""},
}
TEST_KEYS = ("device", "dtype", "target_path", "draft_path", "banks_dir", "merge_dir", "train_dir", "collection")
BENCH_RUNS = {"speed": 2 * 5 * 2, "fixed64": 2 * 5 * 2, "unmerged": 2 * 2}  # runs per item and repetition
N_FIXED64 = 24


# ---------------------------------------------------------------------------------------------------------------
# Input artifacts.

def locate(input_root, manifest_path) -> dict:
    """Find the single t3_artifacts directory under input_root and check every manifest file (bytes, sha256)."""
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    cands = sorted(p for p in Path(input_root).glob("**/t3_artifacts") if p.is_dir())
    rec = {"input_root": str(input_root), "manifest": str(manifest_path), "manifest_sha256": _sha256(manifest_path),
           "candidates": [str(p) for p in cands], "path": None, "n_files": len(man["files"]), "problems": [],
           "extra_files": []}
    if len(cands) != 1:
        rec["problems"].append(f"{len(cands)} t3_artifacts directories under {input_root} (exactly one required)")
        return rec
    root = cands[0]
    rec["path"] = str(root)
    for rel, want in sorted(man["files"].items()):
        p = root / rel
        if not p.is_file():
            rec["problems"].append(f"{rel}: missing")
            continue
        if p.stat().st_size != want["bytes"]:
            rec["problems"].append(f"{rel}: {p.stat().st_size} bytes != {want['bytes']}")
            continue
        got = _sha256(p)
        if got != want["sha256"]:
            rec["problems"].append(f"{rel}: sha256 {got} != {want['sha256']}")
    listed = set(man["files"])
    rec["extra_files"] = [p.relative_to(root).as_posix() for p in sorted(root.rglob("*"))
                          if p.is_file() and p.relative_to(root).as_posix() not in listed]
    return rec


# ---------------------------------------------------------------------------------------------------------------
# Smoke items.

def smoke_ids(banks_dir) -> dict:
    """Worst cases from the committed banks: the longest bank sequence (prompt + response tokens), the longest
    templated mathematics and short-form prompts, and the longest templated fixed-64 prompt."""
    from common.io import read_jsonl

    from . import evalsetup as E

    best, plen = None, {}
    for b in BANK_NAMES:
        for r in read_jsonl(Path(banks_dir) / f"{b}.jsonl.gz"):
            if r["record_type"] != "sequence":
                continue
            n = len(r["prompt_token_ids"]) + len(r["response_token_ids"])
            if best is None or n > best[0]:
                best = (n, b, r["prompt_id"])
            plen[r["prompt_id"]] = (len(r["prompt_token_ids"]), r["domain"])
    f64 = set(json.loads(E.FIXED64_FILE.read_text())["ids"])

    def longest(pred):
        return max(sorted(k for k in plen if pred(k)), key=lambda k: plen[k][0])

    return {"bank": best[1], "bank_prompt_id": best[2], "bank_tokens": best[0],
            "math": longest(lambda k: plen[k][1] == "math"), "short": longest(lambda k: plen[k][1] == "short"),
            "fixed64": longest(lambda k: k in f64)}


# ---------------------------------------------------------------------------------------------------------------
# Job lists.

def _flags(d: dict) -> list:
    out = []
    for k, v in d.items():
        if v is not None:
            out += ["--" + k.replace("_", "-"), str(v)]
    return out


def _job(name, kind, cmd, out, expect, **extra):
    return {"name": name, "kind": kind, "cmd": cmd, "out": str(out), "run_json": str(out), "expect": expect,
            "wait_for": [], **extra}


def stage_jobs(stage, artifacts, results=None, preflight=PREFLIGHT, plan=None, test=None,
               python=sys.executable, ids=None) -> list:
    """Job specs with name, kind, stage, queue, gpu, out, run_json, cmd, wait_for, expect."""
    d = DEFAULTS[stage]
    R = Path(results or d["results"])
    t = dict(test or {})
    dev = _flags({"device": t.get("device"), "dtype": t.get("dtype"), "target_path": t.get("target_path"),
                  "draft_path": t.get("draft_path")})
    art = ["--artifacts", str(artifacts), *_flags({"merge_dir": t.get("merge_dir")})]
    tr = _flags({"train_dir": t.get("train_dir")})
    pre = d["prefix"]
    jobs = []

    def bankeval(bank, only=None, n=N_HELDOUT):
        out = R / "bankeval" / f"{bank}.json"
        cmd = [python, "-m", "task3.bankeval", "--bank", bank, "--out", str(out), *art, *dev,
               *_flags({"banks_dir": t.get("banks_dir"), "only_ids": only})]
        return _job(f"{pre}bankeval_{bank}", "bankeval", cmd, out, {"n_sequences": n, "limited": only is not None},
                    bank=bank)

    def standalone(draft, only=None, n_items=N_HELDOUT):
        out = R / "standalone" / f"{draft}.json"
        cmd = [python, "-m", "task3.standalone", "--draft", draft, "--out", str(out), *art, *dev,
               *_flags({"only_ids": only})]
        return _job(f"{pre}standalone_{draft}", "standalone", cmd, out,
                    {"n_responses": 2 * n_items, "limited": only is not None}, draft=draft)

    def costs():
        out = R / "costs" / "costs.json"
        cmd = [python, "-m", "task3.costs", "--out", str(out), *art, *tr, *dev,
               *_flags({"collection": t.get("collection")})]
        return _job(f"{pre}costs", "costs", cmd, out, {"limited": False})

    def bench(name, phase, reps, only=None, n_items=None):
        out = R / "bench" / f"{name}.json"
        cmd = [python, "-m", "task3.bench", "--phase", phase, "--reps", reps, "--out", str(out), *art, *tr, *dev,
               *_flags({"only_ids": only})]
        n_rep = len(reps.split(","))
        return _job(f"{pre}{name}", "bench", cmd, out, {"n_runs": BENCH_RUNS[phase] * n_items * n_rep,
                                                        "limited": only is not None}, phase=phase, reps=reps)

    if stage == "smoke":
        if ids is None:
            raise SystemExit("smoke jobs need the smoke item IDs")
        jobs += [dict(bankeval(ids["bank"], ids["bank_prompt_id"], 1), queue="gpu0"),
                 dict(standalone("on_policy_6304", f"{ids['math']},{ids['short']}", 2), queue="gpu0"),
                 dict(costs(), queue="gpu1"),
                 dict(bench("bench_rep1", "speed", "1", f"{ids['math']},{ids['short']}", 2), queue="gpu1"),
                 dict(bench("fixed64", "fixed64", "1", ids["fixed64"], 1), queue="gpu1"),
                 dict(bench("unmerged", "unmerged", "1", f"{ids['math']},{ids['short']}", 2), queue="gpu1")]
    elif stage == "eval":
        if plan is None:
            raise SystemExit("evaluation jobs need a plan")
        for b in BANK_NAMES:
            jobs.append(bankeval(b))
        for dr in DRAFTS:
            jobs.append(standalone(dr))
        for j in jobs:
            j["queue"] = plan["assignment"][j["name"]]
        order = {q: [n for n in plan["orders"][q]] for q in plan["orders"]}
        jobs.sort(key=lambda j: (j["queue"], order[j["queue"]].index(j["name"])))
    else:
        jobs = [dict(costs(), queue="gpu0"),
                dict(bench("bench_rep1", "speed", "1", n_items=N_HELDOUT), queue="gpu0"),
                dict(bench("bench_rep2", "speed", "2", n_items=N_HELDOUT), queue="gpu0"),
                dict(bench("fixed64", "fixed64", "1,2", n_items=N_FIXED64), queue="gpu0"),
                dict(bench("unmerged", "unmerged", "1,2", n_items=N_HELDOUT), queue="gpu0")]
    for j in jobs:
        j.update(stage=stage, gpu=j["queue"][-1], qname=f"{stage}_{j['queue']}")
    return jobs


def write_jobs(stage, jobs_dir, jobs) -> dict:
    """<stage>_<queue>.json per queue (queue format) and <stage>_meta.json; refuses existing files."""
    jobs_dir = Path(jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for q in sorted({j["queue"] for j in jobs}):
        rows = [{"name": j["name"], "cmd": j["cmd"], "wait_for": j["wait_for"]} for j in jobs if j["queue"] == q]
        paths[q] = jobs_dir / f"{stage}_{q}.json"
        with open(paths[q], "x", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)
            fh.write("\n")
    paths["meta"] = jobs_dir / f"{stage}_meta.json"
    _write_new(paths["meta"], jobs)
    return paths


def load_meta(jobs_dir, stages) -> list:
    out = []
    for s in stages:
        out += json.loads((Path(jobs_dir) / f"{s}_meta.json").read_text(encoding="utf-8"))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Checks.

def _run(j) -> dict:
    return _load_json(j["run_json"]) or {}


def check_job(j, status_dir=None, logs_dir=None) -> list:
    """Problems of one job (exit status, run JSON, output files and counts, log patterns). Never raises."""
    import numpy as np

    from common.io import sha256_file, sha256_gz_content

    n, problems = j["name"], []
    try:
        if status_dir is not None:
            st = _status(status_dir, n)
            if st["exit"] != 0 or not st["done"]:
                problems.append(f"{n}: exit {st['exit']}, done {st['done']}")
        run = _run(j)
        if run.get("status") != "ok":
            problems.append(f"{n}: run status {run.get('status')!r} in {j['run_json']}")
            return problems
        cfg = run.get("config") or {}
        e = j["expect"]
        lim = any(cfg.get(k) is not None for k in ("limit_prompts", "limit_items", "limit_cap", "only_ids"))
        if lim != e["limited"]:
            problems.append(f"{n}: limited run {lim}, expected {e['limited']}")
        stem = Path(j["out"]).with_suffix("")
        if j["kind"] == "bankeval":
            npz = Path(str(stem) + ".npz")
            if run.get("n_sequences") != e["n_sequences"] or cfg.get("bank") != j["bank"]:
                problems.append(f"{n}: {run.get('n_sequences')} sequences of {cfg.get('bank')!r}, expected "
                                f"{e['n_sequences']} of {j['bank']!r}")
            if not npz.is_file() or sha256_file(npz) != (run.get("arrays") or {}).get("sha256"):
                problems.append(f"{n}: arrays {npz} missing or sha256 differs from the run JSON")
            else:
                with np.load(npz, allow_pickle=False) as z:
                    if len(z["position"]) != run.get("n_positions") or z["forward_kl"].shape[1:] != (5,):
                        problems.append(f"{n}: arrays hold {len(z['position'])} positions, run JSON "
                                        f"{run.get('n_positions')}")
                    if not np.isfinite(z["forward_kl"]).all() or not np.isfinite(z["tv"]).all():
                        problems.append(f"{n}: non-finite KL or TV")
        elif j["kind"] == "standalone":
            f = Path(str(stem) + "_responses.jsonl.gz")
            if run.get("n_responses") != e["n_responses"]:
                problems.append(f"{n}: {run.get('n_responses')} responses, expected {e['n_responses']}")
            if not f.is_file() or sha256_gz_content(f) != (run.get("responses_file") or {}).get("content_sha256"):
                problems.append(f"{n}: responses {f} missing or content sha256 differs")
        elif j["kind"] == "costs":
            if len(run.get("costs") or {}) != 7 or not (run.get("ratios") or {}).get("at_ref"):
                problems.append(f"{n}: cost record incomplete")
        else:
            f = Path(str(stem) + "_runs.jsonl.gz")
            g = Path(str(stem) + "_rounds.npz")
            if run.get("n_runs") != e["n_runs"]:
                problems.append(f"{n}: {run.get('n_runs')} runs, expected {e['n_runs']}")
            if not f.is_file() or sha256_gz_content(f) != (run.get("runs_file") or {}).get("content_sha256"):
                problems.append(f"{n}: runs file {f} missing or content sha256 differs")
            if not g.is_file() or sha256_file(g) != (run.get("rounds_file") or {}).get("sha256"):
                problems.append(f"{n}: rounds file {g} missing or sha256 differs")
            if cfg.get("phase") != j["phase"]:
                problems.append(f"{n}: phase {cfg.get('phase')!r} != {j['phase']!r}")
        if logs_dir is not None:
            log = Path(logs_dir) / f"{n}.log"
            text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
            for pat in (f"{n}: exit code 0", done_pattern(j)):
                if pat not in text:
                    problems.append(f"{n}: log line {pat!r} not found in {log}")
    except Exception as exc:
        problems.append(f"{n}: outputs unreadable: {type(exc).__name__}: {exc}")
    return problems


def done_pattern(j) -> str:
    e = j["expect"]
    if j["kind"] == "bankeval":
        return f"bankeval done: {j['bank']}: {e['n_sequences']} sequences, "
    if j["kind"] == "standalone":
        return f"standalone done: {j['draft']}: {e['n_responses']} responses"
    if j["kind"] == "costs":
        return "costs done: 7 models"
    return f"bench done: {j['phase']} reps {j['reps']}: {e['n_runs']} runs"


def check(meta, status_dir, logs_dir) -> list:
    out = []
    for j in meta:
        out += check_job(j, status_dir, logs_dir)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Smoke report and plan.

def _peak(run) -> int:
    vals = list((run.get("peak_vram_allocated_bytes") or {}).values())
    vals.append(run.get("max_reported_peak_bytes") or 0)
    return max(vals or [0])


def _bench_max(runs_file, kind, domain=None):
    """Slowest smoke run of a kind (target_only / speculative), optionally of one domain (math / short)."""
    from common.io import read_jsonl

    v = [r["total_s"] for r in read_jsonl(runs_file) if r["kind"] == kind and
         (domain is None or (r["group"] == "math") == (domain == "math"))]
    return max(v) if v else None


def smoke_lines(meta) -> list:
    L = []
    for j in meta:
        run = _run(j)
        if run.get("status") != "ok":
            L.append(f"{j['name']}: status {run.get('status')!r}")
            continue
        tm = run.get("timing") or {}
        peak = _peak(run) / GiB
        if j["kind"] == "bankeval":
            L.append(f"{j['name']}: load {tm.get('load_s', 0):.1f} s, sequences {tm.get('sequence_s')}, positions "
                     f"{run.get('n_positions')}, peak {peak:.2f} GiB")
        elif j["kind"] == "standalone":
            L.append(f"{j['name']}: load {tm.get('load_s', 0):.1f} s, max response {tm.get('max_response_s', 0):.1f} "
                     f"s, max {tm.get('max_s_per_token', 0) * 1000:.1f} ms per token, peak {peak:.2f} GiB")
        elif j["kind"] == "costs":
            c = (run.get("ratios") or {}).get("at_ref", {}).get("c", {})
            L.append(f"{j['name']}: measured in {tm.get('measure_s', 0):.0f} s; c at L=128 "
                     + ", ".join(f"{k} {v:.3f}" for k, v in c.items()) + f"; peak {peak:.2f} GiB")
        else:
            stem = Path(j["out"]).with_suffix("")
            w = tm.get("warm_setup") or {}
            L.append(f"{j['name']}: warm setup {w.get('total_s', 0):.1f} s, {run.get('n_runs')} runs in "
                     f"{tm.get('timed_s', 0):.1f} s, max speculative "
                     f"{_bench_max(str(stem) + '_runs.jsonl.gz', 'speculative') or 0:.2f} s, max target-only "
                     f"{_bench_max(str(stem) + '_runs.jsonl.gz', 'target_only') or 0:.2f} s, peak {peak:.2f} GiB")
    return L


def _smoke(meta, kind, phase=None):
    for j in meta:
        if j["kind"] == kind and (phase is None or j.get("phase") == phase):
            return j, _run(j)
    raise SystemExit(f"no smoke job of kind {kind} {phase or ''}")


def project_seconds(smoke_meta) -> dict:
    """Projected seconds per main job from the smoke JSONs (before the safety factor), + JOB_OVERHEAD_S each.

    bankeval: load + 120 x the slowest smoke sequence (the longest bank sequence); standalone: load + max seconds
    per token x (60 x 2 x 512 + 60 x 2 x 32) (every response at its cap); costs: smoke elapsed time (full run);
    bench: warm setup + per run the slowest smoke run of its kind and domain (mathematics or short form; a domain
    without smoke runs takes the slowest run of any domain) x the number of runs of that kind and domain."""
    for j in smoke_meta:
        if _run(j).get("status") != "ok":
            raise SystemExit(f"smoke job {j['name']} not finished ok")
    secs = {}
    _, b = _smoke(smoke_meta, "bankeval")
    for bank in BANK_NAMES:
        secs[f"bankeval_{bank}"] = b["timing"]["load_s"] + N_HELDOUT * max(b["timing"]["sequence_s"])
    _, s = _smoke(smoke_meta, "standalone")
    tokens = N_MATH * 2 * 512 + (N_HELDOUT - N_MATH) * 2 * 32
    for dr in DRAFTS:
        secs[f"standalone_{dr}"] = s["timing"]["load_s"] + s["timing"]["max_s_per_token"] * tokens
    _, c = _smoke(smoke_meta, "costs")
    secs["costs"] = c["elapsed_wall_s"]
    per_item = {"speed": (10, 10), "fixed64": (10, 10), "unmerged": (0, 4)}  # (target-only, speculative) per rep
    n_items = {"speed": {"math": N_MATH, "short": N_HELDOUT - N_MATH}, "fixed64": {"math": N_FIXED64, "short": 0},
               "unmerged": {"math": N_MATH, "short": N_HELDOUT - N_MATH}}
    for name, phase, n_rep in (("bench_rep1", "speed", 1), ("bench_rep2", "speed", 1), ("fixed64", "fixed64", 2),
                               ("unmerged", "unmerged", 2)):
        j, r = _smoke(smoke_meta, "bench", phase)
        f = str(Path(j["out"]).with_suffix("")) + "_runs.jsonl.gz"
        n_to, n_sp = per_item[phase]
        total = r["timing"]["warm_setup"]["total_s"]
        for dom, n in n_items[phase].items():
            t_to = _bench_max(f, "target_only", dom) or _bench_max(f, "target_only") or 0.0
            t_sp = _bench_max(f, "speculative", dom) or _bench_max(f, "speculative") or 0.0
            total += n * n_rep * (n_to * t_to + n_sp * t_sp)
        secs[name] = total
    return {k: v + JOB_OVERHEAD_S for k, v in secs.items()}


def balance(job_s: dict, names) -> dict:
    """Longest projected job first to the queue that frees first (GPU 1 starts STAGGER_S later)."""
    heap = [(0.0, "gpu0"), (STAGGER_S, "gpu1")]
    heapq.heapify(heap)
    assignment, orders = {}, {"gpu0": [], "gpu1": []}
    for n in sorted(names, key=lambda n: (-job_s[n], n)):
        t, q = heapq.heappop(heap)
        assignment[n] = q
        orders[q].append(n)
        heapq.heappush(heap, (t + job_s[n], q))
    queue_s = {q: (STAGGER_S if q == "gpu1" else 0.0) + sum(job_s[n] for n in orders[q]) for q in orders}
    return {"assignment": assignment, "orders": orders, "queue_s": queue_s}


def project(jobs_dir, budget_h=10.5, session_h=11.5, elapsed_s=0.0, vram_gib=14.0, safety=SAFETY) -> dict:
    meta = load_meta(jobs_dir, ["smoke"])
    raw = project_seconds(meta)
    job_s = {k: safety * v for k, v in raw.items()}
    ev_names = [f"bankeval_{b}" for b in BANK_NAMES] + [f"standalone_{d}" for d in DRAFTS]
    bal = balance(job_s, ev_names)
    timing_s = sum(job_s[n] for n in TIMING)
    eval_span = max(bal["queue_s"].values())
    peak = max(_peak(_run(j)) for j in meta)
    reasons = []
    for q, s in bal["queue_s"].items():
        if s > budget_h * 3600:
            reasons.append(f"evaluation queue {q} projected {s / 3600:.2f} h above {budget_h} h")
    if timing_s > budget_h * 3600:
        reasons.append(f"timing queue projected {timing_s / 3600:.2f} h above {budget_h} h")
    total = elapsed_s + eval_span + timing_s
    if total > session_h * 3600:
        reasons.append(f"elapsed {elapsed_s / 3600:.2f} h + evaluation {eval_span / 3600:.2f} h + timing "
                       f"{timing_s / 3600:.2f} h above {session_h} h")
    if peak > vram_gib * GiB:
        reasons.append(f"smoke peak {peak / GiB:.2f} GiB above {vram_gib} GiB")
    return {"job_seconds_raw": raw, "job_seconds": job_s, "safety": safety, "job_overhead_s": JOB_OVERHEAD_S,
            "assignment": bal["assignment"], "orders": bal["orders"], "eval_queue_s": bal["queue_s"],
            "eval_queue_h": {q: s / 3600 for q, s in bal["queue_s"].items()}, "eval_makespan_s": eval_span,
            "timing_order": list(TIMING), "timing_s": timing_s, "timing_h": timing_s / 3600,
            "projected_total_s": total, "elapsed_s": elapsed_s, "budget_h": budget_h, "session_h": session_h,
            "peak_bytes": peak, "vram_limit_gib": vram_gib, "over": bool(reasons), "reasons": reasons}


def print_plan(p):
    for q, names in p["orders"].items():
        print(f"evaluation {q}: projected {p['eval_queue_h'][q]:.2f} h: " +
              ", ".join(f"{n} {p['job_seconds'][n] / 60:.0f} min" for n in names))
    print(f"timing gpu0 (gpu1 idle): projected {p['timing_h']:.2f} h: " +
          ", ".join(f"{n} {p['job_seconds'][n] / 60:.0f} min" for n in p["timing_order"]))
    print(f"evaluation makespan {p['eval_makespan_s'] / 3600:.2f} h; elapsed so far {p['elapsed_s'] / 3600:.2f} h; "
          f"projected end {p['projected_total_s'] / 3600:.2f} h; budget {p['budget_h']} h per queue, session "
          f"{p['session_h']} h; safety {p['safety']}; smoke peak {p['peak_bytes'] / GiB:.2f} GiB")
    for x in p["reasons"]:
        print("OVER:", x)
    print("plan: within limits" if not p["over"] else "plan: OVER LIMIT, queues not started")


# ---------------------------------------------------------------------------------------------------------------
# Summary, timing, final.

def summary_lines(meta, max_lines=40) -> list:
    L = []
    for j in meta:
        try:
            run = _run(j)
            if run.get("status") != "ok":
                L.append(f"{j['name']}: status {run.get('status')!r}")
                continue
            tm = run.get("timing") or {}
            if j["kind"] == "bankeval":
                L.append(f"{j['name']}: {run['n_sequences']} sequences, {run['n_positions']} positions, "
                         f"{tm.get('eval_s', 0) / 60:.1f} min")
            elif j["kind"] == "standalone":
                L.append(f"{j['name']}: {run['n_responses']} responses, truncated "
                         f"{run['summary']['all']['truncated']}, generation {tm['generation_s'] / 60:.1f} min")
            elif j["kind"] == "costs":
                c = run["ratios"]["at_ref"]
                L.append(f"{j['name']}: c at L=128 " + ", ".join(f"{k} {v:.3f}" for k, v in c["c"].items()) +
                         "; v " + ", ".join(f"{k} {v:.3f}" for k, v in c["v"].items()))
            else:
                L.append(f"{j['name']}: {run['n_runs']} runs, terminations {run['terminations']}, timed "
                         f"{tm['timed_s'] / 60:.1f} min, max reported peak "
                         f"{(run.get('max_reported_peak_bytes') or 0) / GiB:.2f} GiB")
        except Exception as exc:
            L.append(f"{j['name']}: summary unavailable: {type(exc).__name__}: {exc}")
    return L[:max_lines]


def timing_lines(meta, status_dir, plan=None) -> list:
    L, per_q = [], {}
    job_s = (plan or {}).get("job_seconds") or {}
    for j in meta:
        st = _status(status_dir, j["name"])
        w, proj = st["wall_s"], job_s.get(j["name"])
        per_q[j["qname"]] = per_q.get(j["qname"], 0.0) + (w or 0.0)
        L.append(f"{j['qname']:<12} {j['name']:<40} exit {str(st['exit']):>4}  wall "
                 f"{'-' if w is None else f'{w / 60:.1f}'} min  projected {'-' if proj is None else f'{proj / 60:.1f}'}"
                 f" min")
    proj_q = {**{f"eval_{q}": s for q, s in ((plan or {}).get("eval_queue_s") or {}).items()},
              "timing_gpu0": (plan or {}).get("timing_s")}
    for q, s in per_q.items():
        p = proj_q.get(q)
        L.append(f"{q}: {s / 3600:.2f} h of job wall time; projected {'-' if p is None else f'{p / 3600:.2f}'} h")
    return L


def final(meta, status_dir, check_report, zip_path) -> list:
    reasons = []
    for j in meta:
        st = _status(status_dir, j["name"])
        if st["exit"] != 0 or not st["done"]:
            reasons.append(f"{j['name']}: exit {st['exit']}, done {st['done']}")
    rep = _load_json(check_report)
    if rep is None:
        reasons.append(f"no check report at {check_report}")
    elif rep.get("problems"):
        reasons.append(f"check found {len(rep['problems'])} problems")
    if not Path(zip_path).is_file():
        reasons.append(f"no zip at {zip_path}")
    return reasons


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("locate")
    lo.add_argument("--input-root", default="/kaggle/input")
    lo.add_argument("--manifest", default=MANIFEST)
    lo.add_argument("--out", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--stage", choices=STAGES, required=True)
    j.add_argument("--jobs-dir", required=True)
    j.add_argument("--artifacts", required=True)
    j.add_argument("--plan", default=None)
    j.add_argument("--results", default=None)
    j.add_argument("--preflight", default=PREFLIGHT)
    for k in TEST_KEYS:
        j.add_argument("--" + k.replace("_", "-"), default=None)
    sc = sub.add_parser("smoke-check")
    sc.add_argument("--jobs-dir", required=True)
    sc.add_argument("--status", default=DEFAULTS["smoke"]["status"])
    sc.add_argument("--logs", default=DEFAULTS["smoke"]["logs"])
    p = sub.add_parser("plan")
    p.add_argument("--jobs-dir", required=True)
    p.add_argument("--budget-h", type=float, default=10.5)
    p.add_argument("--session-h", type=float, default=11.5)
    p.add_argument("--elapsed-s", type=float, default=0.0)
    p.add_argument("--vram-gib", type=float, default=14.0)
    p.add_argument("--out", default=None)
    for name in ("summary", "timing", "check", "final"):
        s = sub.add_parser(name)
        s.add_argument("--stages", nargs="+", choices=("eval", "timing"), default=["eval", "timing"])
        s.add_argument("--jobs-dir", required=True)
        s.add_argument("--status", default=DEFAULTS["eval"]["status"])
        s.add_argument("--logs", default=DEFAULTS["eval"]["logs"])
        if name == "check":
            s.add_argument("--out", default=None)
        if name == "timing":
            s.add_argument("--plan", default=None)
        if name == "final":
            s.add_argument("--check-report", required=True)
            s.add_argument("--zip", required=True)
    z = sub.add_parser("zip")
    z.add_argument("--out", required=True)
    z.add_argument("--include", nargs="*", default=[])
    a = ap.parse_args(argv)

    if a.cmd == "locate":
        rec = locate(a.input_root, a.manifest)
        _write_new(a.out, rec)
        print(f"candidates: {rec['candidates']}")
        print(f"artifacts: {rec['path']}; {rec['n_files']} manifest files; problems {len(rec['problems'])}; extra "
              f"files {rec['extra_files']}")
        for x in rec["problems"]:
            print("PROBLEM:", x)
        print("ARTIFACTS OK" if not rec["problems"] else "ARTIFACTS NOT OK")
        return 0 if not rec["problems"] else 1
    if a.cmd == "jobs":
        from .banks import require_preflight

        require_preflight(a.preflight)  # every stage needs the FP32 and FP16 preflight rules to pass (AM3)
        plan = None
        if a.stage == "eval":
            if not a.plan:
                raise SystemExit("evaluation jobs need --plan")
            plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
            if plan.get("over"):
                raise SystemExit(f"plan {a.plan} is over the limits; no jobs written")
        test = {k: getattr(a, k) for k in TEST_KEYS if getattr(a, k) is not None}
        ids = None
        if a.stage == "smoke":
            ids = smoke_ids(a.banks_dir or "results/task3/banks")
            print("smoke items:", ids)
        jobs = stage_jobs(a.stage, a.artifacts, a.results, a.preflight, plan, test, ids=ids)
        paths = write_jobs(a.stage, a.jobs_dir, jobs)
        for q in sorted({x["queue"] for x in jobs}):
            print(f"{a.stage} {q}: " + ", ".join(x["name"] for x in jobs if x["queue"] == q))
        print({k: str(v) for k, v in paths.items()})
        return 0
    if a.cmd == "smoke-check":
        meta = load_meta(a.jobs_dir, ["smoke"])
        for line in smoke_lines(meta):
            print(line)
        problems = check(meta, a.status, a.logs)
        for x in problems:
            print("PROBLEM:", x)
        print(f"smoke-check: {len(meta)} jobs, {len(problems)} problems")
        return 1 if problems else 0
    if a.cmd == "plan":
        pl = project(a.jobs_dir, a.budget_h, a.session_h, a.elapsed_s, a.vram_gib)
        print_plan(pl)
        if a.out:
            _write_new(a.out, pl)
        return 1 if pl["over"] else 0
    if a.cmd == "zip":
        res = make_zip(a.out, a.include)
        for x in res["missing"]:
            print("not in the zip (missing):", x)
        print(f"{res['path']}: {res['n_files']} files, {res['bytes']} bytes, sha256 {res['sha256']}")
        return 0
    meta = load_meta(a.jobs_dir, a.stages)
    if a.cmd == "summary":
        for line in summary_lines(meta):
            print(line)
        return 0
    if a.cmd == "timing":
        for line in timing_lines(meta, a.status, _load_json(a.plan) if a.plan else None):
            print(line)
        return 0
    if a.cmd == "check":
        problems = check(meta, a.status, a.logs)
        bad = [j["name"] for j in meta if any(p.startswith(j["name"] + ":") for p in problems)]
        for x in problems:
            print("FAIL:", x)
        if problems:
            print(f"==== CHECK: FAIL: {len(problems)} problems in {len(bad)} of {len(meta)} jobs ====")
            print("FAILED JOBS: " + ", ".join(bad))
        else:
            print(f"==== CHECK: PASS: {len(meta)} jobs, 0 problems ====")
        if a.out:
            _write_new(a.out, {"n_jobs": len(meta), "problems": problems, "failed_jobs": bad})
        return 1 if problems else 0
    reasons = final(meta, a.status, a.check_report, a.zip)
    for x in reasons:
        print("NOT OK:", x)
    print("notebook complete: every job ok, check clean, zip written" if not reasons else
          f"notebook not complete: {len(reasons)} reasons")
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
