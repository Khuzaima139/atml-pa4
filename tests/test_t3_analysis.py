"""task3.analysis on a synthetic results tree: every output file, recomputation from the per-example files
(tampered stored values refused), bootstrap points, the verdict rule, the speedup model, figure sizes and fonts,
--figures-only; plus a reduced-resample compute on the committed results."""
import csv
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from common.io import read_jsonl
from common.paths import REPO_ROOT
from task1.analysis import AnalysisError
from task3 import analysis as A
from task3 import analysis_figures as F
from tests.t3_analysis_fixtures import make_results

N_BOOT = 200
TABLES = {"train_curve", "bank_cells", "spec_conditions", "spec_depth", "spec_depth_test", "sampler_joint_table",
          "sampler_chi_squared", "preflight_summary", "train_summary", "train_costs", "bank_differences",
          "consistency_i_vs_iii", "spec_by_workload", "spec_compare_to_original", "spec_by_output_length", "fixed64",
          "unmerged_vs_merged", "merge_logit_error", "isolated_costs", "bank_expected_vs_measured", "standalone",
          "standalone_compare_to_original", "deployment_break_even", "seed_differences", "P2_contrast",
          "P3_contrast", "P7_s2_minus_s4", "P7_throughput_s2_minus_s4", "predictions",
          "standalone_by_template_family", "standalone_by_template_family_compare"}
OUTPUTS = ({f"{t}.{e}" for t in TABLES for e in ("csv", "json")} | set(F.FIGURE_FILES)
           | {"qualitative.jsonl", "qualitative.txt", "summary.json", "sampler_extra.json", "run.json"})


def decode(ids):
    return " ".join(str(int(t)) for t in ids)


def rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("t3res") / "task3"
    make_results(root)
    return root


@pytest.fixture(scope="module")
def out(tree):
    d = tree.parent / "analysis"
    A.main(["--allow-uncommitted", "--results", str(tree), "--out", str(d)], decode=decode, boot=A.Boot(N_BOOT))
    return d


def test_outputs(out):
    assert {p.name for p in out.iterdir()} == OUTPUTS
    s = json.loads((out / "summary.json").read_text())
    assert s["analysis_id"] == A.ANALYSIS_ID and s["tables"]["spec_conditions"] == 10
    assert s["tables"]["predictions"] == 7 and s["tables"]["bank_cells"] == 7 * 5 * 4 * 6
    assert {r["prediction"] for r in rows(out / "predictions.csv")} == {f"P{i}" for i in range(1, 8)}
    pred = rows(out / "predictions.csv")
    assert all(r["verdict"] in ("supported", "contradicted", "inconclusive") for r in pred)
    for r in pred:
        if r["prediction"] in ("P5", "P6", "P7"):
            assert r["verdict_post_hoc_am5"] in ("supported", "contradicted", "inconclusive")
            assert r["metric_post_hoc_am5"] == "throughput ratio"
        else:
            assert r["verdict_post_hoc_am5"] == "" and r["units_post_hoc_am5"] == ""
    sc = rows(out / "spec_conditions.csv")
    assert all(float(r["throughput_ratio_ci_low"]) <= float(r["throughput_ratio"]) <= float(r["throughput_ratio_ci_high"])
               and float(r["pooled_tps_ratio"]) > 0 for r in sc)
    assert len(rows(out / "standalone_by_template_family.csv")) == 6 * 5 * 2
    assert len(rows(out / "standalone_by_template_family_compare.csv")) == 6 * 4 * 2
    assert len(rows(out / "fixed64.csv")) == 10 and "throughput_ratio_ci_low" in rows(out / "fixed64.csv")[0]
    for name in TABLES:
        assert json.loads((out / f"{name}.json").read_text()) is not None
    q = (out / "qualitative.txt").read_text()
    assert q.count("== a:") == 12 and q.count("== b:") == 6


def test_p2_contrast_keeps_training_seeds(out):
    r = rows(out / "P2_contrast.csv")
    assert [x["training_seed"] for x in r] == ["6304"] * 5 + ["6305"] * 5
    assert all(x["seed"] == str(A.BOOT_SEED) for x in r)
    p2 = next(x for x in rows(out / "predictions.csv") if x["prediction"] == "P2")
    names = [u[0] for u in json.loads(p2["units"])]
    assert len(set(names)) == 10 and sum(n.startswith("seed 6305") for n in names) == 5
    with pytest.raises(ValueError, match="reserved"):
        A.boot_row(0.0, [0.0, 0.0], seed=1)


def test_speedup_recomputed_from_run_files(tree, out):
    """S, alpha_hat and S_hat of one condition recomputed directly from the run records."""
    recs = read_jsonl(tree / "bench" / "bench_rep1_runs.jsonl.gz") + read_jsonl(tree / "bench" / "bench_rep2_runs.jsonl.gz")
    t = {(r["rep"], r["pair_index"]): r for r in recs if r["kind"] == "target_only"}
    spec = [r for r in recs if r["kind"] == "speculative" and r["draft"] == "on_policy_6305" and r["gamma"] == 4]
    per = {}
    for r in spec:
        per.setdefault(r["item_index"], []).append(t[(r["rep"], r["pair_index"])]["total_s"] / r["total_s"])
    S = np.mean([np.mean(v) for v in per.values()])
    alpha = sum(r["accepted"] for r in spec) / sum(r["examined"] for r in spec)
    costs = json.loads((tree / "costs" / "costs.json").read_text())
    c = costs["costs"]["on_policy_6305"]["128"]["step"]["median_s"] / costs["costs"]["target"]["128"]["step"]["median_s"]
    v = costs["costs"]["target"]["128"]["verify_gamma4"]["median_s"] / costs["costs"]["target"]["128"]["step"]["median_s"]
    shat = (1 + sum(alpha ** j for j in range(1, 5))) / (4 * c + v)
    row = next(x for x in rows(out / "spec_conditions.csv") if x["draft"] == "on_policy_6305" and x["gamma"] == "4")
    assert float(row["S_measured"]) == pytest.approx(S, rel=1e-12)
    assert float(row["alpha_hat"]) == pytest.approx(alpha, rel=1e-12)
    assert float(row["S_hat"]) == pytest.approx(shat, rel=1e-12)
    assert float(row["S_ci_low"]) <= S <= float(row["S_ci_high"])


def test_bank_differences_point_and_cells(tree, out):
    z = np.load(tree / "bankeval" / "teacher.npz")
    m = np.isin(z["bin"], (0, 1, 2))
    d = z["one_minus_tv"][m]
    direct = d[:, 3].mean() - d[:, 0].mean()
    row = next(x for x in rows(out / "bank_differences.csv") if x["bank"] == "teacher" and x["group"] == "all"
               and x["bin"] == "1-64" and x["metric"] == "one_minus_tv" and x["b"] == "on_policy_6304"
               and x["a"] == "original")
    assert float(row["point"]) == pytest.approx(direct, rel=1e-9)
    assert int(row["n_positions"]) == int(m.sum())
    cell = next(x for x in rows(out / "bank_cells.csv") if x["bank"] == "teacher" and x["draft"] == "original"
                and x["group"] == "all" and x["bin"] == "1-64")
    assert float(cell["one_minus_tv"]) == pytest.approx(d[:, 0].mean(), rel=1e-9)
    empty = [x for x in rows(out / "bank_cells.csv") if x["n_positions"] == "0"]
    assert empty and all(x["tv"] == "" for x in empty)


def test_standalone_and_depth_tables(tree, out):
    recs = read_jsonl(tree / "standalone" / "off_policy_6305_responses.jsonl.gz")
    items = sorted({r["item_index"] for r in recs})
    acc = np.mean([np.mean([r["correct"] for r in recs if r["item_index"] == j]) for j in items])
    row = next(x for x in rows(out / "standalone.csv") if x["draft"] == "off_policy_6305" and x["cell"] == "all")
    assert float(row["accuracy"]) == pytest.approx(acc)
    for r in rows(out / "spec_depth.csv"):
        assert int(r["accepted"]) <= int(r["examined"])
    d1 = [r for r in rows(out / "spec_depth.csv") if r["depth"] == "1"]
    for r in d1:
        cond = next(x for x in rows(out / "spec_conditions.csv") if x["draft"] == r["draft"] and x["gamma"] == r["gamma"])
        passes = round(float(cond["target_passes_per_output_token"]) * int(cond["output_tokens"]))
        assert int(r["examined"]) == passes


@pytest.mark.parametrize("rel,edit,msg", [
    ("bench/bench_rep1.json", lambda d: d["summary"]["original|gamma2"].__setitem__("accepted", 1), "stored summary"),
    ("bankeval/teacher.json", lambda d: d["means"]["drafts"]["original"]["all"]["all"].__setitem__("tv", 0.5),
     "stored means"),
    ("standalone/original.json", lambda d: d["summary"]["all"].__setitem__("truncated", -1), "stored summary"),
    ("train/on_policy_6304/run.json", lambda d: d["summary"].__setitem__("scored_total", 1), "scored tokens"),
    ("costs/costs.json", lambda d: d["ratios"]["at_ref"]["c"].__setitem__("original", 0.1), "stored ratios"),
])
def test_tampered_stored_values_refused(tree, tmp_path, rel, edit, msg):
    root = tmp_path / "task3"
    shutil.copytree(tree, root)
    p = root / rel
    d = json.loads(p.read_text())
    edit(d)
    p.write_text(json.dumps(d))
    with pytest.raises(AnalysisError, match=msg):
        A.compute(A.Inputs(root), boot=A.Boot(20), full=False)


def test_tampered_response_score_refused(tree, tmp_path):
    root = tmp_path / "task3"
    shutil.copytree(tree, root)
    p = root / "standalone" / "original_responses.jsonl.gz"
    recs = read_jsonl(p)
    recs[0]["correct"] = not recs[0]["correct"]
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    with pytest.raises(AnalysisError, match="rescoring"):
        A.compute(A.Inputs(root), boot=A.Boot(20), full=False)


def test_verdict_rule():
    assert A.verdict([("a", 1.0, 0.5, 1.5), ("b", 0.2, 0.1, 0.3)], +1)[0] == "supported"
    assert A.verdict([("a", -1.0, -1.5, -0.5), ("b", -0.2, -0.3, -0.1)], +1)[0] == "contradicted"
    v, why = A.verdict([("a", 1.0, 0.5, 1.5), ("b", 0.2, -0.1, 0.3)], +1)
    assert v == "inconclusive" and "b" in why
    assert A.verdict([("a", -1.0, -1.5, -0.5)], -1)[0] == "supported"
    assert A.verdict([("a", None, None, None)], +1)[0] == "inconclusive"


def test_speedup_model_and_break_even():
    assert A.shat(1.0, 4, 0.0, 1.0) == pytest.approx(5.0)
    assert A.shat(0.5, 2, 0.5, 1.0) == pytest.approx(1.75 / 2.0)
    be = A.break_even(2, 0.5, 1.0)
    assert 1 + be + be ** 2 == pytest.approx(2.0, abs=1e-9)
    assert A.break_even(2, 1.0, 1.0) is None
    assert A.break_even(4, 0.0, 0.5) == 0.0


def test_depth_counts():
    prop = np.array([4, 4, 2, 4])
    acc = np.array([4, 1, 2, 0])
    ex, ac = A.depth_counts((prop, acc), 4)
    assert ex.tolist() == [4, 3, 1, 1] and ac.tolist() == [3, 2, 1, 1]


def test_boot_counts_match_common_draws():
    from common import bootstrap as B
    W = A.Boot(50).W(7)
    idx = np.concatenate(list(B._draws(7, 50, B.DEFAULT_SEED)))
    assert W.shape == (50, 7) and np.array_equal(W.sum(1), np.full(50, 7.0))
    x = np.arange(7.0)
    assert np.allclose(W @ x / 7, x[idx].mean(1))


def test_figure_sizes_and_fonts(out):
    info = json.loads((out / "summary.json").read_text())["figure_info"]["size_inches"]
    for n in F.FIGURE_FILES:
        w, h = info[n]
        assert w <= 5.5 + 1e-6 and h <= 4.0
        if n == "T3_bank_vs_measured_acceptance.pdf":
            assert w <= 2.7 + 1e-6


def test_figures_only(tree, out, tmp_path):
    d = tmp_path / "figs"
    A.main(["--allow-uncommitted", "--figures-only", "--results", str(tree), "--analysis", str(out), "--out", str(d)],
           boot=A.Boot(N_BOOT))
    assert {p.name for p in d.iterdir()} == set(F.FIGURE_FILES) | {"run.json"}
    bad = tmp_path / "bad"
    shutil.copytree(out, bad)
    p = bad / "spec_conditions.csv"
    p.write_text(p.read_text().replace("on_policy_6305", "on_policy_6304", 1))
    with pytest.raises(AnalysisError):
        A.main(["--allow-uncommitted", "--figures-only", "--results", str(tree), "--analysis", str(bad), "--out",
                str(tmp_path / "f2")], boot=A.Boot(N_BOOT))


def test_refuses_existing_output(tree, tmp_path):
    d = tmp_path / "exists"
    d.mkdir()
    with pytest.raises(SystemExit):
        A.main(["--allow-uncommitted", "--results", str(tree), "--out", str(d)], decode=decode, boot=A.Boot(20))


def test_committed_results_compute():
    """The committed Task 3 results pass every recomputation check (reduced resamples, no files written)."""
    root = REPO_ROOT / "results" / "task3"
    if not (root / "bench" / "bench_rep1.json").exists():
        pytest.skip("notebook 2 results not present")
    R = A.compute(A.Inputs(root), boot=A.Boot(100))
    assert len(R["T"]["predictions"]) == 7 and len(R["T"]["spec_conditions"]) == 10
    assert {"bankeval", "bench", "standalone", "train", "costs"} <= set(R["checks"])
    assert Path(root).exists()


def _pair_records(specs):
    """specs: [(item, spec_tokens, spec_s, target_tokens, target_s)] -> run records and rounds of one gamma-2 phase."""
    recs, rows_ = [], {c: [] for c in A.ROUND_COLS}
    mem = {"reported_peak_bytes": 1}
    for i, (item, tok, ts, tok_t, tt) in enumerate(specs):
        recs.append({"kind": "target_only", "rep": 1, "pair_index": i, "paired_draft": "original", "paired_gamma": 2,
                     "seed": i, "item_index": item, "order_index": 2 * i, "total_s": tt, "output_tokens": tok_t,
                     "termination": "cap", "prefill_s": 0.0, "memory": mem})
        recs.append({"kind": "speculative", "rep": 1, "pair_index": i, "draft": "original", "gamma": 2, "seed": i,
                     "item_index": item, "order_index": 2 * i + 1, "group": "math", "prompt_id": f"p{item}",
                     "total_s": ts, "output_tokens": tok, "termination": "eos" if tok < 64 else "cap",
                     "accepted": 1, "examined": 2, "proposed": 2, "target_verification_passes": 1,
                     "draft_forward_calls": 2, "prefill_target_s": 0.0, "prefill_draft_s": 0.0, "host_s": 0.0,
                     "memory": mem, "n_rounds": 1, **{f"{c}_s_total": 0.0 for c in ("draft", "verify", "accept", "cache")}})
        for c in A.ROUND_COLS:
            rows_[c].append(2 * i + 1 if c == "run_index" else (2 if c in ("proposed", "examined") else
                                                                  (1 if c == "accepted" else 0)))
    rounds = {c: np.array(v) for c, v in rows_.items()}
    return {"runs": recs, "rounds": rounds}


def test_throughput_ratio_differs_from_time_ratio_for_unequal_lengths():
    """Pair 1: the speculative run stops at EOS after 16 tokens in 1 s; the target-only run returns 64 tokens in
    6.4 s. Pair 2: both return 64 tokens, 5.12 s against 6.4 s."""
    D = {"bench": {"x": _pair_records([(0, 16, 1.0, 64, 6.4), (1, 64, 5.12, 64, 6.4)])}}
    P, runs = A.per_prompt(D, ("x",))
    a = P[("original", 2)]
    assert a["ratio"].tolist() == pytest.approx([6.4, 1.25])
    assert a["thr"].tolist() == pytest.approx([1.6, 1.25])
    assert a["ratio"].mean() == pytest.approx(3.825) and a["thr"].mean() == pytest.approx(1.425)
    pooled = A._pooled_tps_ratio(a["tokens"].sum(), a["lat_sum"].sum(), a["tok_t"].sum(), a["lat_t_sum"].sum())
    assert pooled == pytest.approx((80 / 6.12) / (128 / 12.8))
    assert [r["thr"] for r in runs] == pytest.approx([1.6, 1.25])


def test_length_bins_time_and_throughput_ratio():
    D = {"bench": {"x": _pair_records([(0, 16, 1.0, 64, 6.4), (1, 64, 5.12, 64, 6.4), (2, 16, 2.0, 64, 6.4),
                                       (3, 64, 6.4, 64, 6.4)])}}
    P, runs = A.per_prompt(D, ("x",))
    cells = {c["output_tokens_bin"]: c for c in A.length_bins(runs, A.Boot(200))
             if c["draft"] == "original" and c["gamma"] == 2}
    short = cells["1-16"]
    assert short["n_runs"] == 2 and short["mean_time_ratio"] == pytest.approx((6.4 + 3.2) / 2)
    assert short["mean_throughput_ratio"] == pytest.approx((1.6 + 0.8) / 2)
    assert short["mean_throughput_ratio_ci_low"] <= short["mean_throughput_ratio"] <= short["mean_throughput_ratio_ci_high"]
    full = cells["64"]
    assert full["mean_time_ratio"] == pytest.approx(full["mean_throughput_ratio"])
    assert cells["17-32"]["n_runs"] == 0 and cells["17-32"]["mean_throughput_ratio"] is None


def test_p5_verdict_rule():
    assert A.p5_verdict(True, 0.9, -0.2, -0.05)[0] == "supported"
    assert A.p5_verdict(False, 1.1, 0.05, 0.2)[0] == "contradicted"
    assert A.p5_verdict(True, 0.99, -0.1, 0.05)[0] == "inconclusive"


def test_throughput_p7_and_per_template_tables(tree, out):
    sc = {(r["draft"], r["gamma"]): r for r in rows(out / "spec_conditions.csv")}
    p7 = {r["draft"]: r for r in rows(out / "P7_throughput_s2_minus_s4.csv")}
    for d, r in p7.items():
        assert float(r["point"]) == pytest.approx(float(sc[(d, "2")]["throughput_ratio"])
                                                  - float(sc[(d, "4")]["throughput_ratio"]))
    recs = read_jsonl(tree / "standalone" / "original_responses.jsonl.gz")
    tpl = "0_familiar"
    items = sorted({r["item_index"] for r in recs if r["template"] == tpl})
    fo = np.mean([np.mean([r["format_ok"] for r in recs if r["item_index"] == j]) for j in items])
    row = next(x for x in rows(out / "standalone_by_template_family.csv")
               if x["draft"] == "original" and x["template"] == tpl and x["metric"] == "format_compliance")
    assert float(row["point"]) == pytest.approx(fo) and int(row["n_items"]) == len(items)
