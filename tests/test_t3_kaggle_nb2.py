"""Task 3 notebook 2 helper: artifact location and sha256 check, the smoke stage through the real queue runner on CPU
with tiny random models, the smoke check, the plan, the evaluation and timing job lists, the preflight gate and the
failure path (success, nonzero exit, kill) through wait-all, check, summary, timing, zip and final."""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from t3_eval_fixtures import BANK_NAMES, build_env

from common import kaggle_queue as Q
from common.paths import REPO_ROOT
from task3 import kaggle_nb2 as K
from task3 import preflight as P


def _run_queues(jobs_dir, stage, status, logs, names, timeout=1800, out=None):
    procs = []
    for q in ("gpu0", "gpu1"):
        f = Path(jobs_dir) / f"{stage}_{q}.json"
        if f.is_file():
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "common.kaggle_queue", "--name", f"{stage}_{q}", "--gpu", q[-1], "--jobs",
                 str(f), "--logs", str(logs), "--status", str(status), "--poll", "1"],
                cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
    rc = Q.wait_all(status, names, logs, poll=1, report=600, timeout=timeout, out=out)
    for p in procs:
        p.wait(timeout=60)
    return rc


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    e = build_env(tmp_path_factory.mktemp("t3_nb2"))
    pf = e["root"] / "preflight.json"
    assert P.main(["--out", str(pf), "--target-path", str(e["target"]), "--draft-path", str(e["draft"]),
                   "--device", "cpu", "--cap", "12"]) == 0
    e["preflight"] = pf
    e["jobs"] = e["root"] / "jobs"
    return e


def _test_args(env):
    return ["--device", "cpu", "--dtype", "float32", "--target-path", str(env["target"]), "--draft-path",
            str(env["draft"]), "--preflight", str(env["preflight"]), "--banks-dir", str(env["banks"]),
            "--merge-dir", str(env["merge"]), "--train-dir", str(env["train"]), "--collection",
            str(env["collection"]), "--artifacts", str(env["art"])]


# ---------------------------------------------------------------------------------------------------------------

def _manifest(root: Path, out: Path):
    from task3.kaggle_nb1 import _sha256

    files = {p.relative_to(root).as_posix(): {"sha256": _sha256(p), "bytes": p.stat().st_size}
             for p in sorted(root.rglob("*")) if p.is_file()}
    out.write_text(json.dumps({"root": "/kaggle/working/t3_artifacts", "files": files}))


def test_locate_pass_and_refusals(env, tmp_path):
    man = tmp_path / "manifest.json"
    _manifest(env["art"], man)
    inp = tmp_path / "input"
    shutil.copytree(env["art"], inp / "atml-pa4-t3-nb1" / "t3_artifacts")
    out = tmp_path / "loc.json"
    assert K.main(["locate", "--input-root", str(inp), "--manifest", str(man), "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["path"] == str(inp / "atml-pa4-t3-nb1" / "t3_artifacts") and rec["problems"] == []
    assert rec["n_files"] == len(json.loads(man.read_text())["files"]) and rec["extra_files"] == []
    f = inp / "atml-pa4-t3-nb1" / "t3_artifacts" / "merged" / "off_policy_6305" / "model.safetensors"
    b = bytearray(f.read_bytes())
    b[100] ^= 1
    f.write_bytes(bytes(b))
    assert K.main(["locate", "--input-root", str(inp), "--manifest", str(man), "--out", str(tmp_path / "l2.json")]) \
        == 1
    rec = json.loads((tmp_path / "l2.json").read_text())
    assert len(rec["problems"]) == 1 and "merged/off_policy_6305/model.safetensors: sha256" in rec["problems"][0]
    shutil.copytree(env["art"], inp / "other" / "t3_artifacts")
    assert K.main(["locate", "--input-root", str(inp), "--manifest", str(man), "--out", str(tmp_path / "l3.json")]) \
        == 1
    assert "exactly one" in json.loads((tmp_path / "l3.json").read_text())["problems"][0]


def test_smoke_ids(env):
    from common.io import read_jsonl

    seqs = [(len(r["prompt_token_ids"]) + len(r["response_token_ids"]), b, r["prompt_id"])
            for b in BANK_NAMES for r in read_jsonl(env["banks"] / f"{b}.jsonl.gz") if r["record_type"] == "sequence"]
    best = max(seqs, key=lambda x: x[0])
    plen = {r["prompt_id"]: len(r["prompt_token_ids"]) for r in read_jsonl(env["banks"] / "teacher.jsonl.gz")
            if r["record_type"] == "sequence"}
    ids = K.smoke_ids(env["banks"])
    assert (ids["bank_tokens"], ids["bank"], ids["bank_prompt_id"]) == best
    assert ids["math"] == ids["fixed64"] == "GSM8K-0000"
    shorts = [k for k in plen if not k.startswith("GSM8K")]
    assert ids["short"] == max(sorted(shorts), key=lambda k: plen[k])


@pytest.mark.parametrize("break_dtype", ["float32", "float16"])
def test_jobs_refuse_failing_preflight(env, break_dtype, tmp_path):
    d = json.loads(Path(env["preflight"]).read_text())
    d["precisions"][break_dtype]["summary"]["target"]["split_prefill"]["max_tv"] = 0.5
    d.update(P.evaluate_record(d["precisions"]))
    bad = tmp_path / "pf_bad.json"
    bad.write_text(json.dumps(d))
    for stage in K.STAGES:
        args = ["jobs", "--stage", stage, "--jobs-dir", str(tmp_path / "jobs"), "--results", str(tmp_path / "r"),
                *[a if a != str(env["preflight"]) else str(bad) for a in _test_args(env)]]
        if stage == "eval":
            args += ["--plan", str(tmp_path / "no_plan.json")]
        with pytest.raises(SystemExit, match="preflight"):
            K.main(args)
    assert not (tmp_path / "jobs").exists()


@pytest.fixture(scope="module")
def smoke(env):
    r = env["root"]
    st, lg = r / "status_smoke", r / "logs_smoke"
    assert K.main(["jobs", "--stage", "smoke", "--jobs-dir", str(env["jobs"]), "--results", str(r / "smoke"),
                   *_test_args(env)]) == 0
    meta = K.load_meta(env["jobs"], ["smoke"])
    rc = _run_queues(env["jobs"], "smoke", st, lg, [j["name"] for j in meta])
    return {"meta": meta, "rc": rc, "status": st, "logs": lg}


def test_smoke_jobs_and_check(env, smoke, capsys):
    names = [j["name"] for j in smoke["meta"]]
    ids = K.smoke_ids(env["banks"])
    assert names == [f"smoke_bankeval_{ids['bank']}", "smoke_standalone_on_policy_6304", "smoke_costs",
                     "smoke_bench_rep1", "smoke_fixed64", "smoke_unmerged"]
    assert smoke["rc"] == 0
    by = {j["name"]: j for j in smoke["meta"]}
    assert by["smoke_bench_rep1"]["queue"] == "gpu1" and by[names[0]]["queue"] == "gpu0"
    be = by[names[0]]["cmd"]
    assert be[be.index("--only-ids") + 1] == ids["bank_prompt_id"]
    sa = by["smoke_standalone_on_policy_6304"]["cmd"]
    assert sa[sa.index("--only-ids") + 1] == f"{ids['math']},{ids['short']}"
    rc = K.main(["smoke-check", "--jobs-dir", str(env["jobs"]), "--status", str(smoke["status"]), "--logs",
                 str(smoke["logs"])])
    out = capsys.readouterr().out
    assert rc == 0 and "smoke-check: 6 jobs, 0 problems" in out
    sa_run = json.loads(Path(by["smoke_standalone_on_policy_6304"]["run_json"]).read_text())
    assert any(x == 512 for x in [sa_run["config"]["caps"]["math"]])


@pytest.fixture(scope="module")
def plan(env, smoke):
    out = env["root"] / "plan.json"
    assert K.main(["plan", "--jobs-dir", str(env["jobs"]), "--elapsed-s", "0", "--out", str(out)]) == 0
    return json.loads(out.read_text())


def test_plan_bench_projection_per_domain(smoke, plan):
    from common.io import read_jsonl

    j = next(x for x in smoke["meta"] if x["name"] == "smoke_bench_rep1")
    run = json.loads(Path(j["run_json"]).read_text())
    runs = read_jsonl(Path(j["out"]).with_name("bench_rep1_runs.jsonl.gz"))
    assert {r["group"] == "math" for r in runs} == {True, False}

    def mx(kind, math):
        return max(r["total_s"] for r in runs if r["kind"] == kind and (r["group"] == "math") == math)

    want = run["timing"]["warm_setup"]["total_s"] + K.JOB_OVERHEAD_S + 60 * (
        10 * mx("target_only", True) + 10 * mx("speculative", True)) + 60 * (
        10 * mx("target_only", False) + 10 * mx("speculative", False))
    assert abs(plan["job_seconds_raw"]["bench_rep1"] - want) < 1e-6
    u = next(x for x in smoke["meta"] if x["name"] == "smoke_unmerged")
    assert u["expect"]["n_runs"] == 8 and len(u["cmd"][u["cmd"].index("--only-ids") + 1].split(",")) == 2


def test_plan(plan, capsys):
    ev = {f"bankeval_{b}" for b in BANK_NAMES} | {f"standalone_{d}" for d in K.DRAFTS}
    assert set(plan["assignment"]) == ev and not plan["over"]
    assert set(plan["job_seconds"]) == ev | set(K.TIMING)
    assert all(v >= K.JOB_OVERHEAD_S for v in plan["job_seconds_raw"].values())
    assert sorted(plan["orders"]["gpu0"] + plan["orders"]["gpu1"]) == sorted(ev)
    assert abs(plan["timing_s"] - sum(plan["job_seconds"][n] for n in K.TIMING)) < 1e-6
    assert plan["eval_makespan_s"] == max(plan["eval_queue_s"].values())
    K.print_plan(plan)
    assert "plan: within limits" in capsys.readouterr().out
    print("synthetic CPU plan (placeholder): " + ", ".join(f"eval {q} {h:.3f} h" for q, h in
                                                           plan["eval_queue_h"].items())
          + f", timing {plan['timing_h']:.3f} h")


def test_plan_over_limit(env, smoke):
    p = K.project(env["jobs"], budget_h=1e-6)
    assert p["over"] and any("above" in x for x in p["reasons"])
    out = env["root"] / "plan_over.json"
    K._write_new(out, p)
    with pytest.raises(SystemExit, match="over the limits"):
        K.main(["jobs", "--stage", "eval", "--jobs-dir", str(env["root"] / "jobs_over"), "--plan", str(out),
                *_test_args(env)])
    p2 = K.project(env["jobs"], session_h=1e-6)
    assert p2["over"] and any("session" not in x and "elapsed" in x for x in p2["reasons"])


def test_balance():
    js = {"a": 100.0, "b": 90.0, "c": 50.0, "d": 40.0}
    bal = K.balance(js, list(js))
    # GPU 1 starts 60 s later: a -> gpu0 (frees at 100), b -> gpu1 (150), c -> gpu0 (150), d -> gpu0 on the tie
    assert bal["assignment"] == {"a": "gpu0", "b": "gpu1", "c": "gpu0", "d": "gpu0"}
    assert bal["queue_s"] == {"gpu0": 190.0, "gpu1": 150.0}
    assert bal["orders"] == {"gpu0": ["a", "c", "d"], "gpu1": ["b"]}


@pytest.fixture(scope="module")
def main_jobs(env, plan):
    r = env["root"]
    jd = r / "jobs_main"
    for stage in ("eval", "timing"):
        args = ["jobs", "--stage", stage, "--jobs-dir", str(jd), "--results", str(r / "results"), *_test_args(env)]
        if stage == "eval":
            args += ["--plan", str(r / "plan.json")]
        assert K.main(args) == 0
    return {"dir": jd, "meta": K.load_meta(jd, ["eval", "timing"])}


def test_main_job_lists(env, plan, main_jobs):
    meta = main_jobs["meta"]
    ev = [j for j in meta if j["stage"] == "eval"]
    tm = [j for j in meta if j["stage"] == "timing"]
    assert {j["name"] for j in ev} == set(plan["assignment"]) and len(ev) == 12
    for q in ("gpu0", "gpu1"):
        assert [j["name"] for j in ev if j["queue"] == q] == plan["orders"][q]
        rows = Q.load_jobs(main_jobs["dir"] / f"eval_{q}.json")
        assert [x["name"] for x in rows] == plan["orders"][q]
    assert [j["name"] for j in tm] == list(K.TIMING) and all(j["queue"] == "gpu0" for j in tm)
    assert not (main_jobs["dir"] / "timing_gpu1.json").exists()
    assert [x["name"] for x in Q.load_jobs(main_jobs["dir"] / "timing_gpu0.json")] == list(K.TIMING)
    exp = {"bench_rep1": 2400, "bench_rep2": 2400, "fixed64": 960, "unmerged": 960}
    for j in meta:
        assert not any(str(c).startswith("--limit") or c == "--only-ids" for c in j["cmd"])
        assert j["cmd"][j["cmd"].index("--artifacts") + 1] == str(env["art"])
        assert j["expect"]["limited"] is False and j["wait_for"] == []
        if j["name"] in exp:
            assert j["expect"]["n_runs"] == exp[j["name"]]
        if j["kind"] == "bankeval":
            assert j["expect"]["n_sequences"] == 120
        if j["kind"] == "standalone":
            assert j["expect"]["n_responses"] == 240
    reps = {j["name"]: j["cmd"][j["cmd"].index("--reps") + 1] for j in tm if j["kind"] == "bench"}
    assert reps == {"bench_rep1": "1", "bench_rep2": "2", "fixed64": "1,2", "unmerged": "1,2"}


def test_failure_path(env, plan, main_jobs, capsys):
    """Success, nonzero exit and kill in the evaluation phase; the timing phase runs anyway; every later step
    reports without raising."""
    r = env["root"]
    jd = r / "jobs_fail"
    st, lg = r / "status_fail", r / "logs_fail"
    py = sys.executable
    ev = K.stage_jobs("eval", env["art"], r / "fres", plan=plan, test={"device": "cpu"})
    tm = K.stage_jobs("timing", env["art"], r / "fres", test={"device": "cpu"})
    for j in ev + tm:
        if j["name"] == "standalone_on_policy_6304":
            j["cmd"] = [py, "-c", "import sys; print('failing'); sys.exit(3)"]
        elif j["name"] == "bankeval_teacher":
            j["cmd"] = [py, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"]
        else:
            j["cmd"] = [py, "-c", "print('ok')"]
    K.write_jobs("eval", jd, ev)
    K.write_jobs("timing", jd, tm)
    rc = _run_queues(jd, "eval", st, lg, [j["name"] for j in ev], timeout=600, out=r / "wait_eval.json")
    assert rc == 1
    table = {x["name"]: x for x in json.loads((r / "wait_eval.json").read_text())["jobs"]}
    assert table["standalone_on_policy_6304"]["exit"] == 3 and table["bankeval_teacher"]["exit"] == -9
    assert table["bankeval_original_draft"]["state"] == "ok"
    rc = _run_queues(jd, "timing", st, lg, [j["name"] for j in tm], timeout=600, out=r / "wait_timing.json")
    assert rc == 0
    common = ["--jobs-dir", str(jd), "--status", str(st), "--logs", str(lg)]
    assert K.main(["summary", *common]) == 0
    assert K.main(["timing", *common, "--plan", str(r / "plan.json")]) == 0
    assert K.main(["check", *common, "--out", str(r / "check_fail.json")]) == 1
    rep = json.loads((r / "check_fail.json").read_text())
    assert set(rep["failed_jobs"]) == {j["name"] for j in ev + tm}
    assert any("standalone_on_policy_6304: exit 3" in p for p in rep["problems"])
    assert any("bankeval_teacher: exit -9" in p for p in rep["problems"])
    z = r / "fail.zip"
    (lg / "smoke_x.log").write_text("x")
    assert K.main(["zip", "--out", str(z), "--include", str(lg), str(st), str(jd), str(r / "fres")]) == 0
    with zipfile.ZipFile(z) as zf:
        got = zf.namelist()
    assert any(n.endswith("bankeval_teacher.log") for n in got) and not any("smoke" in n for n in got)
    assert K.main(["final", *common, "--check-report", str(r / "check_fail.json"), "--zip", str(z)]) == 1
    out = capsys.readouterr().out
    assert "==== CHECK: FAIL" in out and "notebook not complete" in out
