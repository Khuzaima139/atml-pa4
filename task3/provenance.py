"""Attention implementation, models and tokenizer per Task 3 run, from committed files only.

For every committed Task 3 run JSON (a JSON file under results/task3 with a ``meta`` block), the record lists the run
path, meta.git_commit, the attn_implementation values in task3/data.py at that commit (file and line numbers, or
"not applicable" for a run that loads no model), the models the run loads (hub repository and revision; merged drafts
as file sha256 plus the base draft revision from their merge record) and the tokenizer (repository and revision it is
loaded from at that commit, with the loading lines). Everything is read with git from committed blobs: no network,
no model loading.

    python -m task3.provenance --out results/task3/provenance.json
"""
import argparse
import json
import re
import subprocess

from common.paths import REPO_ROOT
from common.runmeta import RunRecorder

PROVENANCE_ID = "t3-provenance-v1"
ENTRY_POINT = "task3.provenance"
RESULTS_PREFIX = "results/task3/"
DATA_FILE = "task3/data.py"
LOCK_FILE = "data_lock/local_source_revisions.json"
NOT_APPLICABLE = "not applicable"

# config id key -> entry module (bankeval configs also carry bank_id, so they are matched first)
MODULE_BY_ID = (
    ("bankeval_id", "task3/bankeval.py"),
    ("bank_id", "task3/banks.py"),
    ("bench_id", "task3/bench.py"),
    ("collection_id", "task3/collect.py"),
    ("costs_id", "task3/costs.py"),
    ("merge_id", "task3/merge.py"),
    ("preflight_id", "task3/preflight.py"),
    ("standalone_id", "task3/standalone.py"),
    ("check_id", "task3/sampler_check.py"),
    ("analysis_id", "task3/analysis.py"),
)
TRAIN_MODULE = "task3/train.py"

ATTN_RE = re.compile(r'attn_implementation\s*=\s*"([^"]+)"')
TOK_CALL_RE = re.compile(r"load_tokenizer\(a\.(\w+)\)")


def git(*args, root=REPO_ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def show(commit, path, root=REPO_ROOT) -> str:
    return git("show", f"{commit}:{path}", root=root)


def grep_lines(text, pattern):
    """[(1-based line number, stripped line)] of lines matching a compiled regex."""
    return [(i, line.strip()) for i, line in enumerate(text.splitlines(), 1) if pattern.search(line)]


def committed_run_paths(rev="HEAD", root=REPO_ROOT):
    """Committed JSON files under results/task3 whose top level holds a meta block (this builder's output excluded)."""
    out = []
    for path in git("ls-tree", "-r", "--name-only", rev, "--", RESULTS_PREFIX, root=root).split():
        if not path.endswith(".json"):
            continue
        rec = json.loads(show(rev, path, root=root))
        if not (isinstance(rec, dict) and "meta" in rec):
            continue
        if (rec.get("config") or {}).get("entry_point") == ENTRY_POINT:
            continue
        out.append((path, rec))
    return out


def entry_module(config):
    for key, module in MODULE_BY_ID:
        if key in config:
            return module
    if "student_path" in config and "teacher_path" in config:
        return TRAIN_MODULE
    raise RuntimeError(f"no entry module for config keys {sorted(config)}")


def attn_record(commit, root=REPO_ROOT):
    text = show(commit, DATA_FILE, root=root)
    sites = [{"file": DATA_FILE, "line": n, "text": line} for n, line in grep_lines(text, ATTN_RE)]
    values = sorted({ATTN_RE.search(s["text"]).group(1) for s in sites})
    if not sites:
        raise RuntimeError(f"{DATA_FILE} at {commit}: no attn_implementation argument")
    return {"values": values, "sites": sites}


def merged_index(rev="HEAD", root=REPO_ROOT):
    """model.safetensors sha256 of each merged draft -> its merge record path and base draft (from merge/*.json)."""
    index = {}
    for path in git("ls-tree", "-r", "--name-only", rev, "--", RESULTS_PREFIX + "merge/", root=root).split():
        if not path.endswith(".json"):
            continue
        rec = json.loads(show(rev, path, root=root))
        sha = rec["merged_files_sha256"]["model.safetensors"]
        base = rec["model_revisions"]["backbone"]
        index[sha] = {"merge_record": path, "merge_git_commit": rec["meta"]["git_commit"],
                      "base_draft": {"repo": base["repo"], "revision": base["revision"]}}
    return index


def model_records(run, merged):
    out = []
    for name, mr in sorted((run.get("model_revisions") or {}).items()):
        if mr.get("source") == "hub":
            rec = {"name": name, "source": "hub", "repo": mr["repo"], "revision": mr["revision"]}
            if "wrapper" in mr:
                rec["wrapper"] = mr["wrapper"]
                rec["adapter_dir"] = mr.get("adapter_dir")
            out.append(rec)
        elif mr.get("source") == "local":
            files = mr["file_sha256"]
            m = merged.get(files.get("model.safetensors"))
            if m is None:
                raise RuntimeError(f"model {name}: model.safetensors sha256 matches no committed merge record")
            out.append({"name": name, "source": "local merged draft", "file_sha256": files, **m})
        else:
            raise RuntimeError(f"model {name}: unknown source {mr.get('source')}")
    return out


def tokenizer_record(commit, module, config, root=REPO_ROOT):
    mod_text = show(commit, module, root=root)
    calls = grep_lines(mod_text, TOK_CALL_RE)
    if len(calls) != 1:
        raise RuntimeError(f"{module} at {commit}: {len(calls)} load_tokenizer calls")
    n, line = calls[0]
    arg = TOK_CALL_RE.search(line).group(1)
    if arg in config:
        value, value_from = config[arg], f"config.{arg}"
    else:
        flag = "--" + arg.replace("_", "-")
        m = re.search(rf'add_argument\("{re.escape(flag)}",\s*default="([^"]+)"', mod_text)
        if m is None:
            raise RuntimeError(f"{module} at {commit}: {arg} not in config and no default for {flag}")
        value, value_from = m.group(1), f"{module} default of {flag}"
    data_text = show(commit, DATA_FILE, root=root)
    lines = [{"file": module, "line": n, "text": line}]
    lock = json.loads(show(commit, LOCK_FILE, root=root))
    if value in ("model_target", "model_draft"):
        hub = grep_lines(data_text, re.compile(r'AutoTokenizer\.from_pretrained\(rv\["repo"\], revision=rv\["revision"\]\)'))
        lines += [{"file": DATA_FILE, "line": k, "text": t} for k, t in hub]
        return {"argument": arg, "value": value, "value_from": value_from, "source": "hub",
                "repo": lock["repos"][value], "revision": lock["revisions"][value], "lock_file": LOCK_FILE,
                "loading_lines": lines}
    local = grep_lines(data_text, re.compile(r"AutoTokenizer\.from_pretrained\(Path\(key_or_path\)\)"))
    lines += [{"file": DATA_FILE, "line": k, "text": t} for k, t in local]
    return {"argument": arg, "value": value, "value_from": value_from, "source": "local", "loading_lines": lines}


def run_record(path, run, merged, root=REPO_ROOT):
    commit = run["meta"]["git_commit"]
    config = run.get("config") or {}
    module = entry_module(config)
    models = model_records(run, merged)
    rec = {"path": path, "git_commit": commit, "git_dirty": run["meta"].get("git_dirty"), "entry_module": module,
           "loads_models": bool(models)}
    if models:
        rec["attn_implementation"] = attn_record(commit, root=root)
        rec["models"] = models
        rec["tokenizer"] = tokenizer_record(commit, module, config, root=root)
        lock = json.loads(show(commit, LOCK_FILE, root=root))
        locked = {lock["repos"][k]: lock["revisions"][k] for k in lock["repos"]}
        for m in models:
            ref = m if m["source"] == "hub" else m["base_draft"]
            m["revision_matches_lock"] = locked.get(ref["repo"]) == ref["revision"]
    else:
        rec["attn_implementation"] = NOT_APPLICABLE
        rec["models"] = NOT_APPLICABLE
        rec["tokenizer"] = NOT_APPLICABLE
    return rec


def build(rev="HEAD", root=REPO_ROOT):
    runs = committed_run_paths(rev, root=root)
    merged = merged_index(rev, root=root)
    records = [run_record(path, run, merged, root=root) for path, run in runs]
    values = sorted({v for r in records if r["loads_models"] for v in r["attn_implementation"]["values"]})
    tokenizers = sorted({(r["tokenizer"]["repo"], r["tokenizer"]["revision"]) for r in records
                         if r["loads_models"] and r["tokenizer"]["source"] == "hub"})
    return {
        "provenance_id": PROVENANCE_ID,
        "source_rev": git("rev-parse", rev, root=root).strip(),
        "n_runs": len(records),
        "n_runs_loading_models": sum(r["loads_models"] for r in records),
        "attn_implementation_values": values,
        "tokenizers": [{"repo": a, "revision": b} for a, b in tokenizers],
        "runs": records,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output JSON (must not exist)")
    ap.add_argument("--rev", default="HEAD", help="git revision whose committed results are read")
    ap.add_argument("--expect-runs", type=int, default=None, help="fail unless this many run JSONs are found")
    a = ap.parse_args(argv)
    body = build(a.rev)
    if a.expect_runs is not None and body["n_runs"] != a.expect_runs:
        raise SystemExit(f"found {body['n_runs']} run JSONs, expected {a.expect_runs}")
    rec = RunRecorder(a.out, {"entry_point": ENTRY_POINT, "args": vars(a), "provenance_id": PROVENANCE_ID})
    rec.finish("ok", **body)
    print(f"{a.out}: {body['n_runs']} runs, {body['n_runs_loading_models']} load models, "
          f"attn_implementation {body['attn_implementation_values']}, tokenizers {body['tokenizers']}")


if __name__ == "__main__":
    main()
