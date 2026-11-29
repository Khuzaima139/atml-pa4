"""Task 3 provenance builder on a small temporary git repository."""
import json
import subprocess

import pytest

from task3 import provenance as P

DATA_PY = '''from pathlib import Path


def load_model(key_or_path):
    if key_or_path in ("model_target", "model_draft"):
        model = AutoModelForCausalLM.from_pretrained(rv["repo"], revision=rv["revision"],
                                                     attn_implementation="sdpa")
    else:
        model = AutoModelForCausalLM.from_pretrained(path, attn_implementation="sdpa")


def load_tokenizer(key_or_path):
    if key_or_path in ("model_target", "model_draft"):
        rv = revisions()[key_or_path]
        return AutoTokenizer.from_pretrained(rv["repo"], revision=rv["revision"])
    return AutoTokenizer.from_pretrained(Path(key_or_path))
'''
BENCH_PY = 'def main(a):\n    x = 1\n    tok = D.load_tokenizer(a.target_path)\n'
MERGE_PY = ('def parse(ap):\n    ap.add_argument("--tokenizer-path", default="model_target")\n\n\n'
            'def main(a):\n    tok = D.load_tokenizer(a.tokenizer_path)\n')
LOCK = {"repos": {"model_target": "org/target", "model_draft": "org/draft"},
        "revisions": {"model_target": "t" * 40, "model_draft": "d" * 40}}
HUB_T = {"source": "hub", "repo": "org/target", "revision": "t" * 40}
HUB_D = {"source": "hub", "repo": "org/draft", "revision": "d" * 40}


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def _write(root, rel, obj):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj))


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.invalid")
    _git(root, "config", "user.name", "t")
    _write(root, "task3/data.py", DATA_PY)
    _write(root, "task3/bench.py", BENCH_PY)
    _write(root, "task3/merge.py", MERGE_PY)
    _write(root, "data_lock/local_source_revisions.json", LOCK)
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "code")
    code = _git(root, "rev-parse", "HEAD")
    meta = {"git_commit": code, "git_dirty": False}
    _write(root, "results/task3/merge/m1.json", {
        "meta": meta, "config": {"merge_id": "x", "backbone_path": "model_draft"},
        "merged_files_sha256": {"model.safetensors": "a" * 64}, "model_revisions": {"backbone": HUB_D}})
    _write(root, "results/task3/bench/b.json", {
        "meta": meta, "config": {"bench_id": "x", "target_path": "model_target"},
        "model_revisions": {"target": HUB_T,
                            "m1": {"source": "local", "path": "/x", "file_sha256": {"model.safetensors": "a" * 64}}}})
    _write(root, "results/task3/sampler_check.json", {"meta": meta, "config": {"check_id": "x"}})
    _write(root, "results/task3/summary.json", {"rows": []})
    _write(root, "results/task3/provenance_old.json", {"meta": meta, "config": {"entry_point": P.ENTRY_POINT}})
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "results")
    return root, code


def test_build_records_attention_models_and_tokenizer(repo):
    root, code = repo
    body = P.build("HEAD", root=root)
    assert body["n_runs"] == 3 and body["n_runs_loading_models"] == 2
    assert body["attn_implementation_values"] == ["sdpa"]
    assert body["tokenizers"] == [{"repo": "org/target", "revision": "t" * 40}]
    runs = {r["path"]: r for r in body["runs"]}
    assert set(runs) == {"results/task3/merge/m1.json", "results/task3/bench/b.json",
                         "results/task3/sampler_check.json"}

    b = runs["results/task3/bench/b.json"]
    assert b["git_commit"] == code and b["entry_module"] == "task3/bench.py"
    assert [(s["file"], s["line"]) for s in b["attn_implementation"]["sites"]] == [
        ("task3/data.py", 7), ("task3/data.py", 9)]
    tok = b["tokenizer"]
    assert (tok["repo"], tok["revision"], tok["value_from"]) == ("org/target", "t" * 40, "config.target_path")
    assert [(x["file"], x["line"]) for x in tok["loading_lines"]] == [("task3/bench.py", 3), ("task3/data.py", 15)]
    models = {m["name"]: m for m in b["models"]}
    assert models["target"]["revision"] == "t" * 40 and models["target"]["revision_matches_lock"]
    assert models["m1"]["source"] == "local merged draft"
    assert models["m1"]["base_draft"] == {"repo": "org/draft", "revision": "d" * 40}
    assert models["m1"]["merge_record"] == "results/task3/merge/m1.json" and models["m1"]["revision_matches_lock"]

    m = runs["results/task3/merge/m1.json"]
    assert m["tokenizer"]["value_from"] == "task3/merge.py default of --tokenizer-path"
    assert m["tokenizer"]["loading_lines"][0]["line"] == 6

    s = runs["results/task3/sampler_check.json"]
    assert s["attn_implementation"] == s["models"] == s["tokenizer"] == P.NOT_APPLICABLE


def test_unknown_merged_draft_fails(repo):
    root, _ = repo
    p = root / "results/task3/bench/b.json"
    rec = json.loads(p.read_text())
    rec["model_revisions"]["m1"]["file_sha256"]["model.safetensors"] = "b" * 64
    p.write_text(json.dumps(rec))
    _git(root, "commit", "-q", "-am", "change")
    with pytest.raises(RuntimeError, match="matches no committed merge record"):
        P.build("HEAD", root=root)


def test_main_checks_count_and_refuses_existing_output(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "build", lambda rev: {"n_runs": 2, "n_runs_loading_models": 0,
                                                 "attn_implementation_values": [], "tokenizers": [], "runs": []})
    with pytest.raises(SystemExit, match="expected 3"):
        P.main(["--out", str(tmp_path / "a.json"), "--expect-runs", "3"])
    assert not (tmp_path / "a.json").exists()
    P.main(["--out", str(tmp_path / "b.json"), "--expect-runs", "2"])
    rec = json.loads((tmp_path / "b.json").read_text())
    assert rec["status"] == "ok" and rec["config"]["entry_point"] == P.ENTRY_POINT and "meta" in rec
    with pytest.raises(FileExistsError):
        P.main(["--out", str(tmp_path / "b.json")])
