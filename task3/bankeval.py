"""Bank evaluation (protocol D14, AM4): the target and all five drafts on one prefix bank at identical positions.

Per bank and model one forward (no cache) over the templated prompt and the full saved response; at each saved
position p the next-token logits after seq[:p-1] (row len(prompt) + p - 2); FP32 log-softmax over all 151,936 rows;
per draft against the target: forward KL(p_target || q_draft), reverse KL(q_draft || p_target), TV, 1 - TV and greedy
agreement; the target entropy; top-5 token IDs and probabilities of all six models.

Outputs (--out FILE.json, the run JSON): FILE.npz (numeric arrays only, loadable with allow_pickle=False; code maps in
the run JSON) and the run JSON with token-weighted means per draft x group x bin.

    python -m task3.bankeval --bank teacher --artifacts /kaggle/input/.../t3_artifacts \
        --out results/task3/bankeval/teacher.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common.io import read_jsonl, sha256_file, sha256_gz_content
from common.paths import RESULTS_DIR
from common.runmeta import RunRecorder
from common.seeding import seed_everything

from . import data as D
from . import evalsetup as E
from .banks import BANK_ID, BINS, OWN_RUNS
from .sampling import VOCAB_SIZE

BANKEVAL_ID = "t3-bankeval-v1"
BANKS = ("teacher", "original_draft", "exact_spec_original_gamma4") + tuple(f"own_{r}" for r in OWN_RUNS)
MODELS = ("target",) + E.DRAFTS
BIN_NAMES = tuple(f"{lo}-{hi}" for lo, hi, _ in BINS)
AGG_BINS = {**{b: (i,) for i, b in enumerate(BIN_NAMES)}, "1-64": (0, 1, 2), "all": (0, 1, 2, 3)}
METRICS = ("forward_kl", "reverse_kl", "tv", "one_minus_tv", "greedy_agreement")
TOPK = 5
DONE = "bankeval done: "
BANKS_DIR = RESULTS_DIR / "task3" / "banks"


def bin_index(p: int) -> int:
    for i, (lo, hi, _) in enumerate(BINS):
        if lo <= p <= hi:
            return i
    raise ValueError(f"position {p} outside every bin")


def load_bank(banks_dir, bank) -> dict:
    """Bank records grouped per sequence, checked against the bank run JSON (status ok, content sha256)."""
    path = Path(banks_dir) / f"{bank}.jsonl.gz"
    run = json.loads((Path(banks_dir) / f"{bank}.json").read_text())
    if run.get("status") != "ok":
        raise SystemExit(f"bank {bank}: run status {run.get('status')!r}")
    sha = sha256_gz_content(path)
    if sha != run.get("output_content_sha256"):
        raise SystemExit(f"bank {path}: content sha256 {sha} != run JSON {run.get('output_content_sha256')}")
    seqs, pos = [], {}
    for r in read_jsonl(path):
        if r["bank"] != bank:
            raise SystemExit(f"bank {path} holds a record of bank {r['bank']!r}")
        if r["record_type"] == "sequence":
            seqs.append(r)
        else:
            pos.setdefault(r["prompt_id"], []).append(r)
    for s in seqs:
        mine = pos.get(s["prompt_id"], [])
        if [p["position"] for p in mine] != s["positions"]:
            raise SystemExit(f"bank {bank}, {s['prompt_id']}: position records differ from the sequence record")
        for p in mine:
            if p["response_prefix_token_ids"] != s["response_token_ids"][: p["position"] - 1]:
                raise SystemExit(f"bank {bank}, {s['prompt_id']}: stored prefix differs from the response")
    return {"sequences": seqs, "run": run, "content_sha256": sha, "path": str(path),
            "run_json_sha256": sha256_file(Path(banks_dir) / f"{bank}.json")}


def selected_logprobs(model, ids, rows) -> torch.Tensor:
    """FP32 log-softmax of the logits at the given rows of one full forward (no cache): [len(rows), V]."""
    device = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    keep = torch.tensor(rows, dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=inp, use_cache=False, logits_to_keep=keep).logits[0]
    if logits.shape != (len(rows), VOCAB_SIZE):
        raise RuntimeError(f"logit shape {tuple(logits.shape)} != ({len(rows)}, {VOCAB_SIZE})")
    return torch.log_softmax(logits.float(), dim=-1)


def _plogp_ratio(logp, logq):
    """sum_x p(x) (log p(x) - log q(x)) with 0 log 0 = 0; computed in FP64 from FP32 log-probabilities."""
    lp, lq = logp.double(), logq.double()
    p = lp.exp()
    term = torch.where(p > 0, p * (lp - lq), torch.zeros_like(p))
    return term.sum(-1)


def position_metrics(lp_t, lp_d) -> dict:
    """Per-row metrics of one draft against the target (both [N, V] FP32 log-probabilities)."""
    p, q = lp_t.double().exp(), lp_d.double().exp()
    tv = 0.5 * (p - q).abs().sum(-1)
    return {"forward_kl": _plogp_ratio(lp_t, lp_d), "reverse_kl": _plogp_ratio(lp_d, lp_t), "tv": tv,
            "one_minus_tv": 1.0 - tv, "greedy_agreement": (lp_t.argmax(-1) == lp_d.argmax(-1)).double()}


def entropy(lp) -> torch.Tensor:
    lpd = lp.double()
    p = lpd.exp()
    return -torch.where(p > 0, p * lpd, torch.zeros_like(p)).sum(-1)


def cell_means(arrays, groups_codes, bins_codes) -> dict:
    """Token-weighted means: {draft: {group: {bin: {"n": n, metric: mean or None}}}}; group/bin 'all' included."""
    out = {}
    gsel = {**{g: (i,) for i, g in enumerate(E.GROUPS)}, "all": tuple(range(len(E.GROUPS)))}
    for di, d in enumerate(E.DRAFTS):
        out[d] = {}
        for g, gi in gsel.items():
            out[d][g] = {}
            for b, bi in AGG_BINS.items():
                m = np.isin(groups_codes, gi) & np.isin(bins_codes, bi)
                n = int(m.sum())
                cell = {"n": n}
                for k in METRICS:
                    cell[k] = float(arrays[k][m, di].mean()) if n else None
                out[d][g][b] = cell
    ent = {}
    for g, gi in gsel.items():
        ent[g] = {}
        for b, bi in AGG_BINS.items():
            m = np.isin(groups_codes, gi) & np.isin(bins_codes, bi)
            ent[g][b] = {"n": int(m.sum()), "target_entropy": float(arrays["target_entropy"][m].mean())
                         if m.any() else None}
    return {"drafts": out, "target_entropy": ent}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", required=True, choices=BANKS)
    ap.add_argument("--out", required=True, help="run JSON (.json, must not exist); arrays in the sibling .npz")
    ap.add_argument("--artifacts", required=True, help="directory with merged/<run>/ (notebook 1 output)")
    ap.add_argument("--banks-dir", default=str(BANKS_DIR))
    ap.add_argument("--merge-dir", default=str(E.MERGE_DIR))
    ap.add_argument("--target-path", default="model_target")
    ap.add_argument("--draft-path", default="model_draft")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--limit-prompts", type=int, default=None, help="tests only; refused under results/")
    ap.add_argument("--only-ids", default=None, help="tests and smoke only: comma-separated prompt IDs")
    a = ap.parse_args(argv)

    paths = E.outputs_for(a.out, (".npz",))
    E.refuse_existing(paths, a.limit_prompts is not None or a.only_ids is not None)
    checked = E.check_artifacts(a.artifacts, merge_dir=a.merge_dir)
    bank = load_bank(a.banks_dir, a.bank)
    seqs = bank["sequences"]
    seqs = E.select_ids(seqs, a.only_ids)
    if a.limit_prompts is not None:
        seqs = seqs[: a.limit_prompts]
    items, prov = E.heldout_items()
    by_id = {it["prompt_id"]: it for it in items}
    seed_everything(E.SEED_BASE)

    config = {"bankeval_id": BANKEVAL_ID, "eval_id": E.EVAL_ID, "bank": a.bank, "bank_id": BANK_ID,
              "bank_file": bank["path"], "bank_content_sha256": bank["content_sha256"],
              "bank_run_json_sha256": bank["run_json_sha256"], "bank_git_commit": bank["run"]["meta"]["git_commit"],
              "models": list(MODELS), "drafts": list(E.DRAFTS), "metrics": list(METRICS), "topk": TOPK,
              "rule": "one forward per model over prompt + full saved response, no cache; row len(prompt) + p - 2 "
                      "at saved position p; FP32 log-softmax over all rows; KL, TV in FP64 from the FP32 "
                      "log-probabilities; forward KL = KL(p_target || q_draft)",
              "vocab_rows": VOCAB_SIZE, "device": a.device, "dtype": a.dtype, "target_path": a.target_path,
              "draft_path": a.draft_path, "artifacts": checked, "limit_prompts": a.limit_prompts,
              "only_ids": a.only_ids,
              "n_sequences": len(seqs), "data_provenance": prov,
              "code_maps": {"model": list(MODELS), "draft": list(E.DRAFTS), "group": list(E.GROUPS),
                            "bin": list(BIN_NAMES), "prompt_index": "held-out index j (manifest order)"}}
    rec = RunRecorder(paths["json"], config)
    t0 = time.perf_counter()
    tok = D.load_tokenizer(a.target_path)
    models = {"target": D.load_model(a.target_path, a.device, a.dtype)}
    models.update(E.load_drafts(E.DRAFTS, a.draft_path, checked, a.device, a.dtype))
    for name, (_, pv) in models.items():
        if pv["vocab_size"] != VOCAB_SIZE:
            raise SystemExit(f"{name}: vocabulary {pv['vocab_size']} != {VOCAB_SIZE}")
    load_s = time.perf_counter() - t0
    rec.update(model_revisions={k: pv for k, (_, pv) in models.items()}, timing={"load_s": load_s})

    cols = {k: [] for k in ("prompt_index", "position", "bin", "group", "sampled_token_id", "target_entropy",
                            *METRICS, "top5_ids", "top5_probs")}
    seq_s = []
    for si, s in enumerate(seqs):
        ts = time.perf_counter()
        it = by_id[s["prompt_id"]]
        prompt_ids = D.chat_ids(tok, it["prompt"])
        if prompt_ids != s["prompt_token_ids"]:
            raise SystemExit(f"{s['prompt_id']}: templated prompt differs from the bank record")
        resp = s["response_token_ids"]
        ids = prompt_ids + resp
        positions = s["positions"]
        if not positions:
            continue
        rows = [len(prompt_ids) + p - 2 for p in positions]
        lps = {m: selected_logprobs(models[m][0], ids, rows) for m in MODELS}
        n = len(positions)
        cols["prompt_index"].append(np.full(n, it["index"], np.int32))
        cols["position"].append(np.asarray(positions, np.int32))
        cols["bin"].append(np.asarray([bin_index(p) for p in positions], np.int8))
        cols["group"].append(np.full(n, E.GROUPS.index(it["group"]), np.int8))
        cols["sampled_token_id"].append(np.asarray([resp[p - 1] for p in positions], np.int32))
        cols["target_entropy"].append(entropy(lps["target"]).cpu().numpy())
        per = {d: position_metrics(lps["target"], lps[d]) for d in E.DRAFTS}
        for k in METRICS:
            cols[k].append(torch.stack([per[d][k] for d in E.DRAFTS], dim=1).cpu().numpy())
        tops = [torch.topk(lps[m].exp(), TOPK, dim=-1) for m in MODELS]
        cols["top5_ids"].append(torch.stack([t.indices for t in tops], dim=1).cpu().numpy().astype(np.int32))
        cols["top5_probs"].append(torch.stack([t.values for t in tops], dim=1).cpu().numpy().astype(np.float32))
        seq_s.append(time.perf_counter() - ts)
        rec.update(timing={"load_s": load_s, "sequence_s": seq_s},
                   progress={"sequences_done": si + 1, "positions": int(sum(len(x) for x in cols["position"]))})
    arrays = {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in cols.items()}
    arrays["greedy_agreement"] = arrays["greedy_agreement"].astype(np.int8)
    np.savez_compressed(paths[".npz"], **arrays)
    with np.load(paths[".npz"], allow_pickle=False) as z:
        shapes = {k: list(z[k].shape) for k in z.files}
        dtypes = {k: str(z[k].dtype) for k in z.files}
    means = cell_means(arrays, arrays["group"], arrays["bin"]) if len(arrays["position"]) else {}
    rec.finish("ok", n_sequences=len(seqs), n_positions=int(len(arrays["position"])), means=means,
               arrays={"file": str(paths[".npz"]), "sha256": sha256_file(paths[".npz"]), "shapes": shapes,
                       "dtypes": dtypes},
               timing={"load_s": load_s, "sequence_s": seq_s, "eval_s": sum(seq_s)})
    print(f"{DONE}{a.bank}: {len(seqs)} sequences, {len(arrays['position'])} positions -> {paths['.npz']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
