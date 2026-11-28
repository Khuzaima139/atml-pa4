"""Task 3 evaluation entry points (bank evaluation, timing phases, isolated costs, standalone accuracy): unit tests of
the AM4 seeds, order and memory rules, and end-to-end CPU runs through the real entry points with tiny random Qwen2
models (real tokenizer and vocabulary size), tiny bank, collection and artifact fixtures."""
import json
import shutil

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from common.io import read_jsonl, sha256_gz_content, write_jsonl_gz
from common.paths import RESULTS_DIR
from task3 import bankeval as BE
from task3 import bench as BN
from task3 import costs as C
from task3 import data as D
from task3 import distill as T
from task3 import evalsetup as E
from task3 import standalone as S
from task3.banks import select_positions
from task3.lm import MarkovLM, hf_full_logits
from task3.sampling import EOS_IDS, VOCAB_SIZE
from task3.scorer import gold_math, score_math, score_short


def _save_tiny(d, seed, layers, hidden, tok=None):
    torch.manual_seed(seed)
    cfg = Qwen2Config(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      intermediate_size=2 * hidden, vocab_size=VOCAB_SIZE, tie_word_embeddings=True,
                      max_position_embeddings=4096, initializer_range=0.2)
    Qwen2ForCausalLM(cfg).to(torch.float32).save_pretrained(d)
    if tok is not None:
        tok.save_pretrained(d)
    return d


def _make_adapter_and_merged(draft_dir, adapter_dir, merged_dir, seed):
    from peft import PeftModel

    model, _ = D.load_model(str(draft_dir), "cpu", "float32")
    model = T.add_lora(model, seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
    model.save_pretrained(str(adapter_dir))
    base, _ = D.load_model(str(draft_dir), "cpu", "float32")
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    rv = D.revisions()["model_target"]
    tok = AutoTokenizer.from_pretrained(rv["repo"], revision=rv["revision"], local_files_only=True)
    root = tmp_path_factory.mktemp("t3_eval")
    e = {"root": root, "tok": tok, "target": _save_tiny(root / "target", 6304, 2, 64, tok),
         "draft": _save_tiny(root / "draft", 6305, 1, 32, tok)}
    art, res = root / "art", root / "res"
    for i, run in enumerate(E.RUNS):
        (art / "adapters").mkdir(parents=True, exist_ok=True)
        (art / "merged").mkdir(parents=True, exist_ok=True)
        _make_adapter_and_merged(e["draft"], art / "adapters" / run, art / "merged" / run, 7000 + i)
        (res / "train" / run).mkdir(parents=True)
        (res / "merge").mkdir(parents=True, exist_ok=True)
        (res / "train" / run / "run.json").write_text(json.dumps(
            {"status": "ok", "adapter_sha256": T.dir_sha256(art / "adapters" / run), "meta": {"git_commit": "x"}}))
        (res / "merge" / f"{run}.json").write_text(json.dumps(
            {"status": "ok", "merged_files_sha256": T.dir_sha256(art / "merged" / run), "meta": {"git_commit": "x"}}))
    e.update(art=art, merge=res / "merge", train=res / "train")
    # Tiny bank: one math, one familiar and one shifted item; random responses of 70 tokens (bins 1-16 to 65-192).
    items, _ = E.heldout_items()
    g = torch.Generator().manual_seed(1)
    recs = []
    for j in (0, 60, 90):
        it = items[j]
        seq = torch.randint(0, 150000, (70,), generator=g).tolist()
        pos = select_positions(it["prompt_id"], "teacher", len(seq))
        ids = D.chat_ids(tok, it["prompt"])
        recs.append({"record_type": "sequence", "prompt_id": it["prompt_id"], "bank": "teacher", "prompt_index": j,
                     "prompt_token_ids": ids, "response_token_ids": seq, "positions": pos})
        recs += [{"record_type": "position", "prompt_id": it["prompt_id"], "bank": "teacher", "position": p,
                  "response_prefix_token_ids": seq[: p - 1], "sampled_token_id": seq[p - 1]} for p in pos]
    bdir = root / "banks"
    write_jsonl_gz(bdir / "teacher.jsonl.gz", recs)
    (bdir / "teacher.json").write_text(json.dumps({"status": "ok", "meta": {"git_commit": "x"},
                                                   "output_content_sha256": sha256_gz_content(
                                                       bdir / "teacher.jsonl.gz")}))
    e["banks"] = bdir
    # Tiny collection: mathematics responses of 192 tokens and one short-form response.
    crec = []
    for k, (sid, cat, n) in enumerate([("GSM8K-train-0000", "math", 192), ("x-short", "short", 20),
                                       ("GSM8K-train-0001", "math", 192), ("GSM8K-train-0002", "math", 192)]):
        crec.append({"source_id": sid, "category": cat, "k": 0,
                     "response_token_ids": torch.randint(0, 150000, (n,), generator=g).tolist()})
    cpath = root / "coll" / "teacher_collection.jsonl.gz"
    write_jsonl_gz(cpath, crec)
    (root / "coll" / "teacher_collection.json").write_text(json.dumps(
        {"status": "ok", "output_content_sha256": sha256_gz_content(cpath)}))
    e["collection"] = cpath
    return e


def _common(env):
    return ["--artifacts", str(env["art"]), "--merge-dir", str(env["merge"]), "--target-path", str(env["target"]),
            "--draft-path", str(env["draft"]), "--device", "cpu", "--dtype", "float32"]


# ---------------------------------------------------------------------------------------------------------------
# AM4 seeds, order, memory and EOS rules.

def test_seeds_gamma_order_latin_square():
    assert E.am4_seed("speed", 0, 1) == 6304 + 2001 and E.am4_seed("unmerged", 3, 2) == 6304 + 3 * 10007 + 2002
    assert E.am4_seed("fixed64", 5, 1) == 6304 + 5 * 10007 + 3001
    assert E.am4_seed("standalone", 119, 2) == 6304 + 119 * 10007 + 4002
    with pytest.raises(ValueError):
        E.am4_seed("speed", 0, 3)
    assert E.gamma_order(0, 2) == (2, 4) and E.gamma_order(0, 1) == (4, 2) and E.gamma_order(1, 1) == (2, 4)
    rows = [E.latin_row(i) for i in range(5)]
    assert rows[0] == E.DRAFTS == ("original", "off_policy_6304", "off_policy_6305", "on_policy_6304",
                                   "on_policy_6305")
    for i in range(5):
        assert rows[i] == tuple(E.DRAFTS[(i + k) % 5] for k in range(5))
        assert sorted(rows[i]) == sorted(E.DRAFTS)
    for k in range(5):
        assert sorted(r[k] for r in rows) == sorted(E.DRAFTS)
    assert E.latin_row(7) == rows[2]


def _items(idx):
    return [{"index": j, "prompt_id": f"P{j}", "group": "math"} for j in idx]


def test_schedule_order_and_adjacency():
    specs = BN.schedule("speed", _items([0, 1, 62]), (1, 2))
    assert len(specs) == 2 * 3 * 2 * 5 * 2
    assert [s["order_index"] for s in specs] == list(range(len(specs)))
    pos = 0
    for r in (1, 2):
        for j in (0, 1, 62):
            for g in ((2, 4) if (j + r) % 2 == 0 else (4, 2)):
                for k in range(5):
                    d = E.DRAFTS[(j % 5 + k) % 5]
                    a, b = specs[pos], specs[pos + 1]
                    first, second = (a, b)
                    tonly, spec = (first, second) if r == 1 else (second, first)
                    assert tonly["kind"] == "target_only" and spec["kind"] == "speculative"
                    assert spec["draft"] == d and spec["gamma"] == g and spec["rep"] == r
                    assert tonly["paired_draft"] == d and tonly["paired_gamma"] == g
                    assert tonly["pair_index"] == spec["pair_index"]
                    assert tonly["seed"] == spec["seed"] == 6304 + 10007 * j + 2000 + r
                    pos += 2
    f = BN.schedule("fixed64", _items([4]), (1, 2))
    assert {s["seed"] for s in f if s["rep"] == 1} == {6304 + 4 * 10007 + 3001}
    assert [s["kind"] for s in f[:2]] == ["target_only", "speculative"]
    assert [s["kind"] for s in f if s["rep"] == 2][:2] == ["speculative", "target_only"]
    u = BN.schedule("unmerged", _items([0, 1]), (1, 2))
    assert all(s["kind"] == "speculative" for s in u) and len(u) == 2 * 2 * 2 * 2
    for r in (1, 2):
        for j in (0, 1):
            mine = [s for s in u if s["rep"] == r and s["item_index"] == j]
            first = E.UNMERGED_RUN if (j + r) % 2 == 0 else BN.UNMERGED_NAME
            assert [s["draft"] for s in mine[:2]][0] == first and mine[0]["gamma"] == mine[1]["gamma"]
            assert [s["gamma"] for s in mine[::2]] == list(E.gamma_order(j, r))
            assert {s["seed"] for s in mine} == {6304 + 10007 * j + 2000 + r}


def test_eos_ignored_only_in_fixed64():
    """Markov toy target and draft over symbols {0, 1, 2}, EOS = 2 with high probability."""
    assert BN.phase_eos("fixed64") == () and BN.phase_eos("speed") == tuple(EOS_IDS)
    assert BN.phase_eos("unmerged") == tuple(EOS_IDS)
    init = [0.3, 0.3, 0.4]
    trans = [[0.3, 0.3, 0.4], [0.3, 0.3, 0.4], [0.3, 0.3, 0.4]]
    tgt, dr = MarkovLM(init, trans), MarkovLM([0.4, 0.3, 0.3], trans)
    items = _items([0, 1, 2, 3])
    ids = {it["index"]: [3] for it in items}
    pb = {"target": 10, **{d: 1 for d in E.DRAFTS}}
    specs = BN.schedule("speed", items, (1,))
    speed, _ = BN.execute(specs, tgt, {d: dr for d in E.DRAFTS}, ids, 20, (2,), "cpu", pb)
    assert any(r["termination"] == "eos" and r["output_ids"][-1] == 2 for r in speed)
    for r in speed:
        if r["termination"] == "eos":
            assert r["output_ids"].count(2) == 1 and r["output_ids"][-1] == 2
    f64, cols = BN.execute(specs, tgt, {d: dr for d in E.DRAFTS}, ids, 20, (), "cpu", pb)
    assert all(r["output_tokens"] == 20 and r["termination"] == "cap" for r in f64)
    assert any(2 in r["output_ids"][:-1] for r in f64)
    for r in f64:
        assert r["memory"]["param_bytes_used"] == (10 if r["kind"] == "target_only" else 11)
        assert r["memory"]["peak_allocated_bytes"] is None and r["memory"]["reported_peak_bytes"] is None
    arr = BN.round_arrays(cols)
    assert set(arr) == set(BN.ROUND_COLS) and len(arr["run_index"]) == sum(
        r["n_rounds"] for r in f64 if r["kind"] == "speculative")


def test_memory_probe_cpu():
    p = E.MemoryProbe("cpu")
    m = p.stop(p.start(), 123)
    assert m == {"allocated_before_bytes": None, "peak_allocated_bytes": None, "param_bytes_used": 123,
                 "reported_peak_bytes": None}


def test_fixed64_items_manifest_order():
    items, _ = E.heldout_items()
    f = E.fixed64_items(items)
    ids = json.loads(E.FIXED64_FILE.read_text())["ids"]
    assert len(f) == 24 and {x["prompt_id"] for x in f} == set(ids)
    assert [x["index"] for x in f] == sorted(x["index"] for x in f) and all(x["group"] == "math" for x in f)


def test_heldout_items_gold():
    items, _ = E.heldout_items()
    assert len(items) == 120 and [x["index"] for x in items] == list(range(120))
    assert all(score_math(gold_math(x["gold"]), gold_math(x["gold"]))["correct"] for x in items[:60])
    for x in items[60:]:
        s = score_short(x["gold"], x["gold"], x["family"], x["split"])
        assert s["correct"] and s["format_ok"]
    lim, _ = E.heldout_items(2)
    assert [x["index"] for x in lim] == [0, 1, 60, 61, 90, 91]


# ---------------------------------------------------------------------------------------------------------------
# End to end through the real entry points.

def test_bankeval_end_to_end(env, tmp_path):
    out = tmp_path / "teacher.json"
    assert BE.main(["--bank", "teacher", "--out", str(out), "--banks-dir", str(env["banks"]), *_common(env)]) == 0
    run = json.loads(out.read_text())
    assert run["status"] == "ok" and run["n_sequences"] == 3
    cfg = run["config"]
    assert cfg["models"] == ["target", *E.DRAFTS] and cfg["code_maps"]["group"] == ["math", "familiar", "shifted"]
    assert cfg["code_maps"]["bin"] == ["1-16", "17-32", "33-64", "65-192"]
    assert set(cfg["artifacts"]) == set(E.RUNS)
    for key in ("git_commit", "git_dirty", "package_versions"):
        assert key in run["meta"]
    with np.load(tmp_path / "teacher.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    n = run["n_positions"]
    assert set(a) == {"prompt_index", "position", "bin", "group", "sampled_token_id", "target_entropy",
                      *BE.METRICS, "top5_ids", "top5_probs"}
    assert all(v.dtype != object for v in a.values())
    assert a["forward_kl"].shape == (n, 5) and a["top5_ids"].shape == (n, 6, 5)
    assert set(a["group"].tolist()) == {0, 1, 2} and set(a["bin"].tolist()) == {0, 1, 2, 3}
    assert np.allclose(a["one_minus_tv"], 1 - a["tv"]) and (a["tv"] >= 0).all() and (a["tv"] <= 1).all()
    assert (a["forward_kl"] > -1e-9).all() and (a["reverse_kl"] > -1e-9).all()
    assert set(np.unique(a["greedy_agreement"]).tolist()) <= {0, 1}
    # cross-check one position of one draft against an independent full forward
    bank = {r["prompt_id"]: r for r in read_jsonl(env["banks"] / "teacher.jsonl.gz") if r["record_type"] == "sequence"}
    s = bank["GSM8K-0000"]
    p = s["positions"][3]
    ids = s["prompt_token_ids"] + s["response_token_ids"][: p - 1]
    tm, _ = D.load_model(str(env["target"]), "cpu", "float32")
    dm, _ = D.load_model(str(env["art"] / "merged" / "on_policy_6304"), "cpu", "float32")
    with torch.no_grad():
        lt = torch.log_softmax(hf_full_logits(tm, ids)[-1], -1).double()
        ld = torch.log_softmax(hf_full_logits(dm, ids)[-1], -1).double()
    row = int(np.flatnonzero((a["prompt_index"] == 0) & (a["position"] == p))[0])
    di = E.DRAFTS.index("on_policy_6304")
    assert abs(float((lt.exp() * (lt - ld)).sum()) - a["forward_kl"][row, di]) < 1e-4
    assert abs(float(0.5 * (lt.exp() - ld.exp()).abs().sum()) - a["tv"][row, di]) < 1e-5
    assert a["top5_ids"][row, 0].tolist() == torch.topk(lt, 5).indices.tolist()
    assert a["sampled_token_id"][row] == s["response_token_ids"][p - 1]
    m = run["means"]["drafts"]
    assert set(m) == set(E.DRAFTS)
    assert m["original"]["all"]["all"]["n"] == n
    assert sum(m["original"][g]["all"]["n"] for g in E.GROUPS) == n
    assert sum(m["original"]["all"][b]["n"] for b in BE.BIN_NAMES) == n
    assert abs(m["original"]["all"]["all"]["tv"] - a["tv"][:, 0].mean()) < 1e-12
    assert run["arrays"]["shapes"]["top5_probs"] == [n, 6, 5]
    with pytest.raises(SystemExit):
        BE.main(["--bank", "teacher", "--out", str(out), "--banks-dir", str(env["banks"]), *_common(env)])


def _bench(env, out, phase, reps, extra=()):
    return BN.main(["--phase", phase, "--reps", reps, "--out", str(out), "--train-dir", str(env["train"]),
                    "--limit-items", "1", "--limit-cap", "8", *_common(env), *extra])


@pytest.fixture(scope="module")
def bench_runs(env, tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    out = {}
    for name, phase, reps in (("bench_rep1", "speed", "1"), ("bench_rep2", "speed", "2"),
                              ("fixed64", "fixed64", "1,2"), ("unmerged", "unmerged", "1,2")):
        assert _bench(env, d / f"{name}.json", phase, reps) == 0
        out[name] = {"run": json.loads((d / f"{name}.json").read_text()),
                     "runs": read_jsonl(d / f"{name}_runs.jsonl.gz"),
                     "rounds": dict(np.load(d / f"{name}_rounds.npz", allow_pickle=False)), "json": d / f"{name}.json"}
    return out


RUN_KEYS_SPEC = {"phase", "rep", "item_index", "prompt_id", "group", "seed", "kind", "draft", "gamma", "pair_index",
                 "order_index", "cap", "eos_ids", "memory", "output_ids", "termination", "output_tokens",
                 "prompt_tokens", "residual", "prefill_target_s", "prefill_draft_s", "decode_s", "total_s",
                 "host_s", "proposed", "accepted", "examined", "target_verification_passes", "draft_forward_calls",
                 "draft_tokens_fed", "target_tokens_fed", "discarded", "n_rounds", "residual_fallbacks",
                 "bonus_tokens", "bonus_skipped_cap", "draft_s_total", "verify_s_total", "accept_s_total",
                 "cache_s_total", "mean_accepted_prefix_per_verification", "target_passes_per_output_token",
                 "accepted_per_examined", "accepted_per_proposed"}
RUN_KEYS_TONLY = {"phase", "rep", "item_index", "prompt_id", "group", "seed", "kind", "draft", "gamma",
                  "paired_draft", "paired_gamma", "pair_index", "order_index", "cap", "eos_ids", "memory",
                  "output_ids", "termination", "output_tokens", "prompt_tokens", "target_forward_calls", "prefill_s",
                  "step_forward_s", "step_sample_s", "decode_s", "total_s", "host_s", "target_cache_len_end"}


def test_bench_speed_end_to_end(env, bench_runs):
    for name, r in (("bench_rep1", 1), ("bench_rep2", 2)):
        b = bench_runs[name]
        run, runs = b["run"], b["runs"]
        assert run["status"] == "ok" and run["config"]["reps"] == [r] and run["config"]["eos_ids"] == list(EOS_IDS)
        assert len(run["config"]["item_ids"]) == 3 and run["config"]["item_ids"][0] == "GSM8K-0000"
        assert len(runs) == 3 * 2 * 5 * 2 == run["n_runs"]
        pb = run["param_bytes"]
        k = 0
        for j in (0, 60, 90):
            for g in E.gamma_order(j, r):
                for kk in range(5):
                    d = E.DRAFTS[(j % 5 + kk) % 5]
                    pair = runs[k:k + 2]
                    tonly, spec = pair if r == 1 else pair[::-1]
                    assert (tonly["kind"], spec["kind"]) == ("target_only", "speculative")
                    assert spec["item_index"] == tonly["item_index"] == j and spec["draft"] == d and spec["gamma"] == g
                    assert spec["seed"] == tonly["seed"] == 6304 + 10007 * j + 2000 + r
                    assert set(spec) == RUN_KEYS_SPEC and set(tonly) == RUN_KEYS_TONLY
                    assert spec["memory"]["param_bytes_used"] == pb["target"] + pb[d]
                    assert tonly["memory"]["param_bytes_used"] == pb["target"]
                    for x in pair:
                        assert set(x["memory"]) == {"allocated_before_bytes", "peak_allocated_bytes",
                                                    "param_bytes_used", "reported_peak_bytes"}
                        assert x["cap"] == 8 and x["eos_ids"] == list(EOS_IDS) and 1 <= x["output_tokens"] <= 8
                    assert spec["accepted"] <= spec["examined"] <= spec["proposed"]
                    k += 2
        # same seed: every target-only run of an item and repetition gives the same output
        for j in (0, 60, 90):
            outs = {tuple(x["output_ids"]) for x in runs if x["kind"] == "target_only" and x["item_index"] == j}
            assert len(outs) == 1
        rd = b["rounds"]
        assert set(rd) == set(BN.ROUND_COLS)
        assert len(rd["run_index"]) == sum(x["n_rounds"] for x in runs if x["kind"] == "speculative")
        for x in runs:
            if x["kind"] == "speculative":
                m = rd["run_index"] == x["order_index"]
                assert int(rd["accepted"][m].sum()) == x["accepted"] and int(rd["proposed"][m].sum()) == x["proposed"]
                assert abs(rd["draft_s"][m].sum() - x["draft_s_total"]) < 1e-9
        w = run["timing"]["warm_setup"]
        assert len(w["warmup"]["target_only_s"]) == 3 and set(w["warmup"]["speculative_s"]) == set(E.DRAFTS)
        assert all(len(v) == 3 for v in w["warmup"]["speculative_s"].values()) and w["load_s"] > 0
        assert run["config"]["warmup"]["items"] == ["GSM8K-train-0000", "GSM8K-train-0001", "GSM8K-train-0002"]
        assert run["runs_file"]["content_sha256"] == sha256_gz_content(b["json"].with_name(f"{name}_runs.jsonl.gz"))
        assert set(run["summary"]) == {f"{d}|gamma{g}" for d in E.DRAFTS for g in E.GAMMAS}
        for key in ("git_commit", "git_dirty", "package_versions"):
            assert key in run["meta"]
    with pytest.raises(SystemExit):
        _bench(env, bench_runs["bench_rep1"]["json"], "speed", "1")


def test_bench_fixed64_end_to_end(bench_runs):
    b = bench_runs["fixed64"]
    assert b["run"]["config"]["eos_ids"] == [] and b["run"]["config"]["eos_is_stop"] is False
    assert all(x["output_tokens"] == 8 and x["termination"] == "cap" and x["eos_ids"] == [] for x in b["runs"])
    assert {x["seed"] for x in b["runs"]} == {6304 + 3001, 6304 + 3002}
    assert [x["kind"] for x in b["runs"][:2]] == ["target_only", "speculative"]


def test_bench_unmerged_end_to_end(bench_runs):
    b = bench_runs["unmerged"]
    run, runs = b["run"], b["runs"]
    assert run["config"]["drafts"] == [E.UNMERGED_RUN, BN.UNMERGED_NAME]
    assert set(run["config"]["artifacts"]) == {E.UNMERGED_RUN} and "adapter_sha256" in run["config"]["artifacts"][
        E.UNMERGED_RUN]
    pv = run["model_revisions"][BN.UNMERGED_NAME]
    assert pv["wrapper"] == "peft.PeftModel" and pv["adapter_dtype"] == ["float32"] and pv["lora_parameters"] > 0
    assert all(x["kind"] == "speculative" for x in runs) and len(runs) == 3 * 2 * 2 * 2
    i = 0
    for r in (1, 2):
        for j in (0, 60, 90):
            for g in E.gamma_order(j, r):
                first = E.UNMERGED_RUN if (j + r) % 2 == 0 else BN.UNMERGED_NAME
                assert runs[i]["draft"] == first and runs[i + 1]["draft"] != first
                assert runs[i]["gamma"] == runs[i + 1]["gamma"] == g
                assert runs[i]["seed"] == runs[i + 1]["seed"] == 6304 + 10007 * j + 2000 + r
                i += 2
    pb = run["param_bytes"]
    assert pb[BN.UNMERGED_NAME] > pb[E.UNMERGED_RUN]


def test_costs_end_to_end(env, tmp_path):
    out = tmp_path / "costs.json"
    assert C.main(["--out", str(out), "--train-dir", str(env["train"]), "--collection", str(env["collection"]),
                   *_common(env)]) == 0
    run = json.loads(out.read_text())
    assert run["status"] == "ok"
    names = ["target", *E.DRAFTS, BN.UNMERGED_NAME]
    assert set(run["costs"]) == set(names) and run["config"]["models"] == names
    for n in names:
        assert set(run["costs"][n]) == {"64", "128", "256", "512"}
        for L, cell in run["costs"][n].items():
            assert set(cell) == {"step", "verify_gamma2", "verify_gamma4"}
            assert len(cell["step"]["times_s"]) == 20 and cell["verify_gamma4"]["tokens_fed"] == 5
            assert cell["step"]["median_s"] > 0
    rat = run["ratios"]
    assert rat["at_ref"]["length"] == 128 and set(rat["at_ref"]["c"]) == set(names[1:])
    t = run["costs"]["target"]["128"]
    assert abs(rat["at_ref"]["v"]["gamma4"] - t["verify_gamma4"]["median_s"] / t["step"]["median_s"]) < 1e-12
    pc = run["parameter_counts"]
    lora = 1 * 8 * ((32 + 32) + (32 + 16) + (32 + 16) + (32 + 32))  # one layer, head_dim 8, 2 KV heads
    assert pc["lora_adapter"] == lora and pc["per_model"][BN.UNMERGED_NAME] == pc["draft"] + lora
    assert pc["target"] > pc["draft"] > 0
    ctx = run["config"]["context"]
    assert ctx["first_item"] == "GSM8K-train-0000" and ctx["responses_used"][:2] == ["GSM8K-train-0000#0",
                                                                                   "GSM8K-train-0001#0"]
    assert run["config"]["context_tokens"] == 517


def test_standalone_end_to_end(env, tmp_path):
    out = tmp_path / "on.json"
    assert S.main(["--draft", "on_policy_6304", "--out", str(out), "--limit-items", "1", *_common(env)]) == 0
    run = json.loads(out.read_text())
    recs = read_jsonl(tmp_path / "on_responses.jsonl.gz")
    assert run["status"] == "ok" and run["n_responses"] == len(recs) == 6
    assert run["config"]["scorer_id"] == "t3-scorer-v1" and run["config"]["caps"] == {"math": 512, "short": 32}
    items = {x["index"]: x for x in E.heldout_items()[0]}
    tok = env["tok"]
    for x in recs:
        it = items[x["item_index"]]
        assert x["seed"] == 6304 + 10007 * x["item_index"] + 4000 + x["rep"]
        assert x["cap"] == (512 if it["domain"] == "math" else 32) and x["output_tokens"] <= x["cap"]
        assert x["text"] == tok.decode(x["output_ids"], skip_special_tokens=True)
        assert x["termination"] in ("eos", "cap") and x["scorer_id"] == "t3-scorer-v1"
        if it["domain"] == "math":
            s = score_math(x["text"], gold_math(it["gold"]))
            assert (x["extracted"], x["correct"], x["format_ok"]) == (s["prediction"], s["correct"], None)
        else:
            s = score_short(x["text"], it["gold"], it["family"], it["split"])
            assert (x["extracted"], x["correct"], x["format_ok"]) == (s["prediction"], s["correct"], s["format_ok"])
    assert set(run["summary"]) == {"math", "familiar", "shifted", "all"}
    assert run["summary"]["all"]["n_responses"] == 6
    # the original draft needs no artifacts; same seeds give the same responses on a second run
    o1, o2 = tmp_path / "o1.json", tmp_path / "o2.json"
    base = ["--draft", "original", "--limit-items", "1", "--target-path", str(env["target"]), "--draft-path",
            str(env["draft"]), "--device", "cpu", "--dtype", "float32"]
    assert S.main([*base, "--out", str(o1)]) == 0 and S.main([*base, "--out", str(o2)]) == 0
    a1 = [x["output_ids"] for x in read_jsonl(tmp_path / "o1_responses.jsonl.gz")]
    assert a1 == [x["output_ids"] for x in read_jsonl(tmp_path / "o2_responses.jsonl.gz")]
    with pytest.raises(SystemExit):
        S.main([*base, "--out", str(o1)])


def _flip_last_byte(path):
    b = bytearray(path.read_bytes())
    b[-1] ^= 1
    path.write_bytes(bytes(b))


@pytest.mark.parametrize("what", ["merged", "adapter"])
def test_wrong_artifact_sha256_refused(env, tmp_path, what):
    art = tmp_path / "art"
    shutil.copytree(env["art"], art)
    if what == "merged":
        _flip_last_byte(art / "merged" / "on_policy_6305" / "model.safetensors")
    else:
        _flip_last_byte(art / "adapters" / E.UNMERGED_RUN / "adapter_model.safetensors")
    common = [a if a != str(env["art"]) else str(art) for a in _common(env)]
    calls = []
    if what == "merged":
        calls += [(BE.main, ["--bank", "teacher", "--out", str(tmp_path / "be.json"), "--banks-dir",
                             str(env["banks"]), *common]),
                  (BN.main, ["--phase", "speed", "--reps", "1", "--out", str(tmp_path / "bn.json"), "--limit-items",
                             "1", *common]),
                  (S.main, ["--draft", "on_policy_6305", "--out", str(tmp_path / "s.json"), "--limit-items", "1",
                            *common])]
    else:
        calls.append((BN.main, ["--phase", "unmerged", "--reps", "1", "--out", str(tmp_path / "bu.json"),
                                "--train-dir", str(env["train"]), "--limit-items", "1", *common]))
    calls += [(C.main, ["--out", str(tmp_path / "c.json"), "--train-dir", str(env["train"]), "--collection",
                        str(env["collection"]), *common])]
    for fn, args in calls:
        with pytest.raises(SystemExit, match="sha256"):
            fn(args)
    assert not list(tmp_path.glob("*.json")) and not list(tmp_path.glob("*.npz"))


def test_limits_refused_under_results(env):
    out = RESULTS_DIR / "task3" / "bench" / "never_written.json"
    with pytest.raises(SystemExit, match="refused"):
        _bench(env, out, "speed", "1")
    with pytest.raises(SystemExit, match="refused"):
        S.main(["--draft", "original", "--out", str(RESULTS_DIR / "task3" / "standalone" / "never.json"),
                "--limit-items", "1", *_common(env)])
    assert not out.exists() and not out.parent.exists()
    with pytest.raises(SystemExit, match="reps"):
        _bench(env, env["root"] / "x.json", "speed", "2,1")


def test_only_ids_selects_and_is_refused_under_results(env, tmp_path):
    items, _ = E.heldout_items()
    assert [x["index"] for x in E.select_ids(items,
                                             f"{items[90]['prompt_id']},{items[3]['prompt_id']}")] == [3, 90]
    with pytest.raises(SystemExit, match="not found"):
        E.select_ids(items, "no-such-id")
    out = tmp_path / "be.json"
    assert BE.main(["--bank", "teacher", "--out", str(out), "--banks-dir", str(env["banks"]), "--only-ids",
                    items[60]["prompt_id"], *_common(env)]) == 0
    run = json.loads(out.read_text())
    assert run["n_sequences"] == 1 and run["config"]["only_ids"] == items[60]["prompt_id"]
    under = RESULTS_DIR / "task3" / "bankeval" / "never.json"
    with pytest.raises(SystemExit, match="refused"):
        BE.main(["--bank", "teacher", "--out", str(under), "--banks-dir", str(env["banks"]), "--only-ids",
                 items[60]["prompt_id"], *_common(env)])
    assert not under.parent.exists()
