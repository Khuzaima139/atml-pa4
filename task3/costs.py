"""Isolated decode costs and parameter counts (protocol Section 3, AM4).

Context: the first GSM8K training item's templated tokens followed by the response tokens of the teacher
collection's mathematics responses in collection order, truncated to L in {64, 128, 256, 512}. Per model and L: the
cache is filled with the first L context tokens; a one-token step (the next context token) and verification passes
of gamma + 1 tokens (gamma 2 and 4) are each timed after 5 warm-up repetitions over 20 repetitions (CUDA-synchronised,
the cache cropped back to L after every call); medians reported. Models: the target, the original draft, the four
merged drafts and the unmerged off_policy_6304 adapter (peft wrapper). c = draft step / target step and
v_gamma = target verification / target step at L = 128; every length is reported.

    python -m task3.costs --artifacts DIR --out results/task3/costs/costs.json
"""
import argparse
import statistics
import time

from common.runmeta import RunRecorder
from common.seeding import seed_everything

from . import data as D
from . import distill as T
from . import evalsetup as E
from .bench import UNMERGED_NAME
from .lm import HFCachedLM
from .sampling import VOCAB_SIZE, Timer

COSTS_ID = "t3-costs-v1"
LENGTHS = (64, 128, 256, 512)
REF_LENGTH = 128
N_WARMUP = 5
N_TIMED = 20
COLLECTION = E.RESULTS_DIR / "task3" / "collection" / "teacher_collection.jsonl.gz"
DONE = "costs done: "


def cost_context(tok, collection_path, need: int):
    """(ids, provenance): first training item's templated tokens + mathematics responses in collection order."""
    first = D.training_items(limit_math=1, limit_short=0)[0][0]
    ids = D.chat_ids(tok, first["prompt"])
    coll = T.load_collection(collection_path)
    used = []
    for r in coll["records"].values():
        if len(ids) >= need:
            break
        if r["category"] == "math":
            ids += r["response_token_ids"]
            used.append(f"{r['source_id']}#{r['k']}")
    if len(ids) < need:
        raise SystemExit(f"cost context has {len(ids)} tokens, {need} needed")
    return ids[:need], {"first_item": first["prompt_id"], "collection_content_sha256": coll["content_sha256"],
                        "responses_used": used}


def time_call(lm, ctx, L, n_feed, timer, n_warmup=N_WARMUP, n_timed=N_TIMED) -> dict:
    """Times forward(ctx[L:L+n_feed]) with L tokens in the cache; the cache is cropped back to L after each call."""
    lm.reset()
    lm.forward(ctx[:L])
    if lm.length != L:
        raise RuntimeError(f"cache length {lm.length} != {L}")
    feed = ctx[L:L + n_feed]
    times = []
    for i in range(n_warmup + n_timed):
        a = timer.now()
        lm.forward(feed)
        b = timer.now()
        lm.crop(L)
        if i >= n_warmup:
            times.append(b - a)
    return {"median_s": statistics.median(times), "times_s": times, "tokens_fed": n_feed}


def measure(lms: dict, ctx, timer, lengths=LENGTHS, gammas=E.GAMMAS, **kw) -> dict:
    """{model: {L: {"step": .., "verify_gamma2": .., "verify_gamma4": ..}}}."""
    import torch

    out = {}
    with torch.inference_mode():
        for name, lm in lms.items():
            out[name] = {}
            for L in lengths:
                cell = {"step": time_call(lm, ctx, L, 1, timer, **kw)}
                for g in gammas:
                    cell[f"verify_gamma{g}"] = time_call(lm, ctx, L, g + 1, timer, **kw)
                out[name][str(L)] = cell
            lm.reset()
    return out


def ratios(meas, ref=REF_LENGTH) -> dict:
    """c per draft and v_gamma of the target at every length; 'at_ref' holds the L = 128 values used for S_hat."""
    out = {"c": {}, "v": {}}
    for L in meas["target"]:
        t_step = meas["target"][L]["step"]["median_s"]
        out["v"][L] = {f"gamma{g}": meas["target"][L][f"verify_gamma{g}"]["median_s"] / t_step for g in E.GAMMAS}
        for d in meas:
            if d != "target":
                out["c"].setdefault(d, {})[L] = meas[d][L]["step"]["median_s"] / t_step
    out["at_ref"] = {"length": ref, "c": {d: v[str(ref)] for d, v in out["c"].items()}, "v": out["v"][str(ref)]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="run JSON (.json, must not exist)")
    ap.add_argument("--artifacts", required=True, help="directory with merged/<run>/ and adapters/<run>/")
    ap.add_argument("--merge-dir", default=str(E.MERGE_DIR))
    ap.add_argument("--train-dir", default=str(E.TRAIN_DIR))
    ap.add_argument("--collection", default=str(COLLECTION))
    ap.add_argument("--target-path", default="model_target")
    ap.add_argument("--draft-path", default="model_draft")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args(argv)

    paths = E.outputs_for(a.out, ())
    E.refuse_existing(paths, False)
    checked = E.check_artifacts(a.artifacts, merge_dir=a.merge_dir)
    checked_u = E.check_artifacts(a.artifacts, runs=(E.UNMERGED_RUN,), merge_dir=a.merge_dir,
                                  train_dir=a.train_dir, adapters=True)
    seed_everything(E.SEED_BASE)
    tok = D.load_tokenizer(a.target_path)
    need = max(LENGTHS) + max(E.GAMMAS) + 1
    ctx, ctx_prov = cost_context(tok, a.collection, need)
    config = {"costs_id": COSTS_ID, "eval_id": E.EVAL_ID, "lengths": list(LENGTHS), "ref_length": REF_LENGTH,
              "gammas": list(E.GAMMAS), "n_warmup": N_WARMUP, "n_timed": N_TIMED, "statistic": "median",
              "context": ctx_prov, "context_tokens": len(ctx),
              "rule": "cache filled with the first L context tokens; one-token step and gamma + 1 token "
                      "verification passes timed with CUDA synchronisation; cache cropped back to L after each call",
              "models": ["target", *E.DRAFTS, UNMERGED_NAME], "device": a.device, "dtype": a.dtype,
              "target_path": a.target_path, "draft_path": a.draft_path,
              "artifacts": {**checked, E.UNMERGED_RUN: checked_u[E.UNMERGED_RUN]}}
    rec = RunRecorder(paths["json"], config)
    t0 = time.perf_counter()
    target_m, target_pv = D.load_model(a.target_path, a.device, a.dtype)
    dm = E.load_drafts(E.DRAFTS, a.draft_path, checked, a.device, a.dtype)
    dm[UNMERGED_NAME] = E.load_unmerged(a.draft_path, checked_u[E.UNMERGED_RUN]["adapter_dir"], a.device, a.dtype)
    load_s = time.perf_counter() - t0
    for name, (_, pv) in [("target", (target_m, target_pv)), *dm.items()]:
        if pv["vocab_size"] != VOCAB_SIZE:
            raise SystemExit(f"{name}: vocabulary {pv['vocab_size']} != {VOCAB_SIZE}")
    params = {"target": E.param_count(target_m), "draft": E.param_count(dm["original"][0]),
              "lora_adapter": E.lora_param_count(dm[UNMERGED_NAME][0]),
              "per_model": {"target": E.param_count(target_m), **{n: E.param_count(m) for n, (m, _) in dm.items()}},
              "bytes": {"target": E.param_bytes(target_m), **{n: E.param_bytes(m) for n, (m, _) in dm.items()}}}
    rec.update(model_revisions={"target": target_pv, **{n: pv for n, (_, pv) in dm.items()}},
               parameter_counts=params, timing={"load_s": load_s})
    lms = {"target": HFCachedLM(target_m, expect_vocab=VOCAB_SIZE),
           **{n: HFCachedLM(m, expect_vocab=VOCAB_SIZE) for n, (m, _) in dm.items()}}
    t1 = time.perf_counter()
    meas = measure(lms, ctx, Timer(a.device))
    rat = ratios(meas)
    rec.finish("ok", costs=meas, ratios=rat, parameter_counts=params,
               timing={"load_s": load_s, "measure_s": time.perf_counter() - t1})
    print(f"{DONE}{len(lms)} models x {len(LENGTHS)} lengths; c at L={REF_LENGTH}: "
          + ", ".join(f"{d} {v:.3f}" for d, v in rat["at_ref"]["c"].items()) + f" -> {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
