"""Standalone draft accuracy (protocol D17, AM4): one draft alone on the 120 held-out prompts.

D3 sampling, caps 512 (mathematics) and 32 (short form), EOS-aware, two repetitions with seed
6304 + 10007*j + 4000 + r shared across drafts; scored with t3-scorer-v1 on the decoded text (special tokens
skipped). Truncated and unextractable responses stay in every count.

Outputs (--out FILE.json, the run JSON): FILE_responses.jsonl.gz, one record per response (token IDs, text,
termination, extracted answer, correctness, format compliance).

    python -m task3.standalone --draft on_policy_6304 --artifacts DIR --out results/task3/standalone/on_policy_6304.json
"""
import argparse
import time

from common.io import sha256_gz_content, write_jsonl_gz
from common.runmeta import RunRecorder
from common.seeding import seed_everything

from . import data as D
from . import evalsetup as E
from .lm import HFCachedLM
from .sampling import EOS_IDS, GENERATION_SETTINGS, SAMPLER_ID, VOCAB_SIZE, make_generator
from .scorer import SCORER_ID, SCORER_SPEC, gold_math, score_math, score_short
from .spec import target_only_generate

STANDALONE_ID = "t3-standalone-v1"
CAPS = {"math": 512, "short": 32}
DONE = "standalone done: "


def score(item, text) -> dict:
    if item["domain"] == "math":
        s = score_math(text, gold_math(item["gold"]))
        return {"extracted": s["prediction"], "gold": s["gold"], "correct": s["correct"],
                "extractable": s["extractable"], "has_hash_marker": s["has_hash_marker"], "format_ok": None,
                "template": None, "scorer_id": s["scorer_id"]}
    s = score_short(text, item["gold"], item["family"], item["split"])
    return {"extracted": s["prediction"], "gold": s["gold"], "correct": s["correct"], "extractable": None,
            "has_hash_marker": None, "format_ok": s["format_ok"], "template": s["template"],
            "scorer_id": s["scorer_id"]}


def summarize(records) -> dict:
    """Per group (and all) and per repetition (and the repetition mean of per-item accuracy)."""
    out = {}
    for g in (*E.GROUPS, "all"):
        rows = [r for r in records if g in ("all", r["group"])]
        cell = {"n_responses": len(rows)}
        for rep in E.REPS:
            rr = [r for r in rows if r["rep"] == rep]
            cell[f"accuracy_rep{rep}"] = (sum(r["correct"] for r in rr) / len(rr)) if rr else None
        items = sorted({r["item_index"] for r in rows})
        per_item = [sum(r["correct"] for r in rows if r["item_index"] == j) /
                    sum(1 for r in rows if r["item_index"] == j) for j in items]
        cell["accuracy_mean_over_reps"] = (sum(per_item) / len(per_item)) if per_item else None
        cell["truncated"] = sum(r["termination"] == "cap" for r in rows)
        fm = [r for r in rows if r["format_ok"] is not None]
        cell["format_ok_rate"] = (sum(r["format_ok"] for r in fm) / len(fm)) if fm else None
        mx = [r for r in rows if r["extractable"] is not None]
        cell["unextractable"] = sum(not r["extractable"] for r in mx) if mx else None
        out[g] = cell
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draft", required=True, choices=E.DRAFTS)
    ap.add_argument("--out", required=True, help="run JSON (.json, must not exist)")
    ap.add_argument("--artifacts", default=None, help="directory with merged/<run>/ (not needed for original)")
    ap.add_argument("--merge-dir", default=str(E.MERGE_DIR))
    ap.add_argument("--target-path", default="model_target", help="tokenizer source")
    ap.add_argument("--draft-path", default="model_draft")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--limit-items", type=int, default=None, help="tests only: first n items per group")
    ap.add_argument("--only-ids", default=None, help="tests and smoke only: comma-separated prompt IDs")
    a = ap.parse_args(argv)

    paths = E.outputs_for(a.out, ("_responses.jsonl.gz",))
    E.refuse_existing(paths, a.limit_items is not None or a.only_ids is not None)
    checked = {}
    if a.draft != "original":
        if a.artifacts is None:
            raise SystemExit("--artifacts is needed for a merged draft")
        checked = E.check_artifacts(a.artifacts, runs=(a.draft,), merge_dir=a.merge_dir)
    items, prov = E.heldout_items(a.limit_items)
    items = E.select_ids(items, a.only_ids)
    seed_everything(E.SEED_BASE)
    config = {"standalone_id": STANDALONE_ID, "eval_id": E.EVAL_ID, "sampler_id": SAMPLER_ID,
              "scorer_id": SCORER_ID, "scorer": SCORER_SPEC, "draft": a.draft, "caps": CAPS,
              "eos_ids": list(EOS_IDS), "reps": list(E.REPS), "seed_rule": "6304 + 10007*j + 4000 + r",
              "decode": "tokenizer.decode(output_ids, skip_special_tokens=True)", "n_items": len(items),
              "item_ids": [it["prompt_id"] for it in items], "limit_items": a.limit_items, "only_ids": a.only_ids,
              "device": a.device,
              "dtype": a.dtype, "target_path": a.target_path, "draft_path": a.draft_path, "artifacts": checked,
              "generation_settings": GENERATION_SETTINGS, "data_provenance": prov}
    rec = RunRecorder(paths["json"], config)
    t0 = time.perf_counter()
    tok = D.load_tokenizer(a.target_path)
    model, pv = E.load_drafts((a.draft,), a.draft_path, checked, a.device, a.dtype)[a.draft]
    if pv["vocab_size"] != VOCAB_SIZE:
        raise SystemExit(f"vocabulary {pv['vocab_size']} != {VOCAB_SIZE}")
    lm = HFCachedLM(model, expect_vocab=VOCAB_SIZE)
    load_s = time.perf_counter() - t0
    rec.update(model_revisions={a.draft: pv}, timing={"load_s": load_s})
    records, resp_s = [], []
    for r in E.REPS:
        for it in items:
            seed = E.am4_seed("standalone", it["index"], r)
            ids = D.chat_ids(tok, it["prompt"])
            cap = CAPS[it["domain"]]
            res = target_only_generate(lm, ids, cap, EOS_IDS, make_generator(seed, a.device))
            text = tok.decode(res["output_ids"], skip_special_tokens=True)
            records.append({"draft": a.draft, "rep": r, "item_index": it["index"], "prompt_id": it["prompt_id"],
                            "domain": it["domain"], "group": it["group"], "seed": seed, "cap": cap,
                            "output_ids": res["output_ids"], "text": text, "termination": res["termination"],
                            "output_tokens": res["output_tokens"], "total_s": res["total_s"], **score(it, text)})
            resp_s.append(res["total_s"])
            rec.update(progress={"responses_done": len(records), "n_responses": len(E.REPS) * len(items)},
                       timing={"load_s": load_s, "max_response_s": max(resp_s),
                               "generation_s": sum(resp_s)})
    write_jsonl_gz(paths["_responses.jsonl.gz"], records)
    summ = summarize(records)
    rec.finish("ok", n_responses=len(records), summary=summ,
               responses_file={"path": str(paths["_responses.jsonl.gz"]),
                               "content_sha256": sha256_gz_content(paths["_responses.jsonl.gz"])},
               timing={"load_s": load_s, "generation_s": sum(resp_s), "max_response_s": max(resp_s),
                       "max_s_per_token": max(x["total_s"] / max(1, x["output_tokens"]) for x in records),
                       "max_math_response_s": max((x["total_s"] for x in records if x["domain"] == "math"),
                                                  default=None)})
    print(f"{DONE}{a.draft}: {len(records)} responses -> {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
