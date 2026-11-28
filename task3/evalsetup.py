"""Shared pieces of the Task 3 evaluation entry points (protocol AM4): the five drafts, held-out items with gold
answers, artifact checks against the imported run JSONs, model loading, AM4 seeds and benchmark order, parameter and
memory accounting, and output-path rules."""
import json
from pathlib import Path

from common.io import read_jsonl
from common.paths import RESULTS_DIR

from . import data as D
from . import distill as T

EVAL_ID = "t3-eval-v1"
RUNS = ("off_policy_6304", "off_policy_6305", "on_policy_6304", "on_policy_6305")
DRAFTS = ("original",) + RUNS
UNMERGED_RUN = "off_policy_6304"
SEED_BASE = 6304
SEED_STRIDE = 10007
SEED_OFFSETS = {"speed": 2000, "unmerged": 2000, "fixed64": 3000, "standalone": 4000}
REPS = (1, 2)
GAMMAS = (2, 4)
BENCH_CAP = 64
WARMUP_N = 3
WARMUP_GAMMA = 4
GROUPS = ("math", "familiar", "shifted")
MERGE_DIR = RESULTS_DIR / "task3" / "merge"
TRAIN_DIR = RESULTS_DIR / "task3" / "train"
SAFETENSORS_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}
FIXED64_FILE = Path(__file__).resolve().parent / "fixed64_ids.json"


# ---------------------------------------------------------------------------------------------------------------
# Seeds and order (AM4).

def am4_seed(phase: str, j: int, r: int) -> int:
    """6304 + 10007*j + offset + r; offset 2000 (speed, unmerged), 3000 (fixed64), 4000 (standalone)."""
    if r not in REPS:
        raise ValueError(f"repetition {r} not in {REPS}")
    return SEED_BASE + SEED_STRIDE * int(j) + SEED_OFFSETS[phase] + int(r)


def gamma_order(j: int, r: int) -> tuple:
    return (2, 4) if (int(j) + int(r)) % 2 == 0 else (4, 2)


def latin_row(j: int) -> tuple:
    """Row j mod 5 of L[i][k] = (i + k) mod 5 over DRAFTS."""
    i = int(j) % len(DRAFTS)
    return tuple(DRAFTS[(i + k) % len(DRAFTS)] for k in range(len(DRAFTS)))


def merged_first(j: int, r: int) -> bool:
    return (int(j) + int(r)) % 2 == 0


# ---------------------------------------------------------------------------------------------------------------
# Held-out items.

def heldout_items(limit_per_group=None):
    """The 120 held-out prompts in manifest order with index j, group and gold answer.

    Mathematics gold is the GSM8K test solution, short form the release answer with family and split.
    limit_per_group keeps the first n items of each group (tests only). Returns (items, provenance)."""
    prompts, prov = D.heldout_prompts()
    locked = {f"GSM8K-{r['order']:04d}": r["example"] for r in read_jsonl(D.GSM8K_TEST_LOCKED)}
    short = {x["id"]: x for x in read_jsonl(D.SHORT_TEST)}
    items = []
    for j, p in enumerate(prompts):
        it = dict(p, index=j)
        if p["domain"] == "math":
            ex = locked[p["prompt_id"]]
            if ex["question"] != p["prompt"]:
                raise RuntimeError(f"{p['prompt_id']}: question differs between files")
            it.update(gold=ex["answer"], family=None, split=None)
        else:
            x = short[p["prompt_id"]]
            if x["input"] != p["prompt"]:
                raise RuntimeError(f"{p['prompt_id']}: input differs between files")
            it.update(gold=x["answer"], family=x["family"], split=x["split"])
        items.append(it)
    if [it["group"] for it in items] != ["math"] * 60 + ["familiar"] * 30 + ["shifted"] * 30:
        raise RuntimeError("held-out groups are not 60 math, 30 familiar, 30 shifted in manifest order")
    if limit_per_group is not None:
        items = [it for g in GROUPS for it in [x for x in items if x["group"] == g][:limit_per_group]]
    return items, prov


def select_ids(items, only_ids, key="prompt_id") -> list:
    """Keep the items whose prompt ID is listed (tests and smoke only), in their original order."""
    if only_ids is None:
        return items
    want = [x for x in only_ids.split(",") if x]
    have = {it[key] for it in items}
    missing = [x for x in want if x not in have]
    if missing or not want:
        raise SystemExit(f"--only-ids: not found {missing or want}")
    return [it for it in items if it[key] in set(want)]


def fixed64_items(items) -> list:
    """The held-out items listed in task3/fixed64_ids.json, in manifest order."""
    ids = set(json.loads(FIXED64_FILE.read_text())["ids"])
    if len(ids) != 24:
        raise RuntimeError("fixed-64 file must list 24 IDs")
    return [it for it in items if it["prompt_id"] in ids]


# ---------------------------------------------------------------------------------------------------------------
# Artifacts.

def check_artifacts(artifacts, runs=RUNS, merge_dir=MERGE_DIR, train_dir=TRAIN_DIR, adapters=False) -> dict:
    """Every merged draft (and adapter, if asked) under `artifacts` must match the file sha256 recorded in the
    imported merge and training run JSONs; refuses before any model is loaded. Returns the paths and hashes."""
    A = Path(artifacts)
    out = {}
    for run in runs:
        mj = json.loads((Path(merge_dir) / f"{run}.json").read_text())
        if mj.get("status") != "ok":
            raise SystemExit(f"merge record of {run} has status {mj.get('status')!r}")
        md = A / "merged" / run
        if not md.is_dir():
            raise SystemExit(f"merged draft directory {md} missing")
        got = T.dir_sha256(md)
        if got != mj.get("merged_files_sha256"):
            raise SystemExit(f"merged draft {md}: file sha256 differ from {Path(merge_dir) / (run + '.json')}")
        rec = {"merged_dir": str(md), "merged_files_sha256": got, "merge_json_commit": mj["meta"]["git_commit"]}
        if adapters:
            tj = json.loads((Path(train_dir) / run / "run.json").read_text())
            if tj.get("status") != "ok":
                raise SystemExit(f"training record of {run} has status {tj.get('status')!r}")
            ad = A / "adapters" / run
            if not ad.is_dir():
                raise SystemExit(f"adapter directory {ad} missing")
            got_a = T.dir_sha256(ad)
            if got_a != tj.get("adapter_sha256"):
                raise SystemExit(f"adapter {ad}: file sha256 differ from {Path(train_dir) / run / 'run.json'}")
            rec.update(adapter_dir=str(ad), adapter_sha256=got_a)
        out[run] = rec
    return out


def load_drafts(names, draft_path, checked, device, dtype) -> dict:
    """{name: (model, provenance)} for the original draft (draft_path) and merged drafts (checked directories)."""
    out = {}
    for n in names:
        src = draft_path if n == "original" else checked[n]["merged_dir"]
        out[n] = D.load_model(src, device, dtype)
    return out


def load_unmerged(draft_path, adapter_dir, device, dtype):
    """FP16 base with the saved adapter through the peft wrapper, eval mode, adapter in its saved dtype."""
    from peft import PeftModel
    from safetensors import safe_open

    base, prov = D.load_model(draft_path, device, dtype)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with safe_open(str(Path(adapter_dir) / "adapter_model.safetensors"), framework="pt") as fh:
        saved = {str(fh.get_slice(k).get_dtype()) for k in fh.keys()}
    loaded = {str(p.dtype).replace("torch.", "") for n, p in model.named_parameters() if "lora_" in n}
    saved_n = {SAFETENSORS_DTYPES.get(s, s) for s in saved}
    if loaded != saved_n:
        raise SystemExit(f"adapter dtype after loading {loaded} != saved {saved_n}")
    prov = dict(prov, adapter_dir=str(adapter_dir), adapter_dtype=sorted(loaded), wrapper="peft.PeftModel",
                lora_parameters=lora_param_count(model))
    return model, prov


# ---------------------------------------------------------------------------------------------------------------
# Parameters and memory.

def param_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def param_bytes(model) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


def lora_param_count(model) -> int:
    return int(sum(p.numel() for n, p in model.named_parameters() if "lora_" in n))


class MemoryProbe:
    """AM4 memory record of one timed run: peak counter reset before the run; allocated before, peak during,
    parameter bytes of the models used; reported = parameter bytes + (peak - allocated before). CPU: counters None."""

    def __init__(self, device):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"

    def start(self):
        if self.cuda:
            self.torch.cuda.synchronize(self.device)
            self.torch.cuda.reset_peak_memory_stats(self.device)
            return int(self.torch.cuda.memory_allocated(self.device))
        return None

    def stop(self, before, param_bytes_used) -> dict:
        peak = None
        if self.cuda:
            self.torch.cuda.synchronize(self.device)
            peak = int(self.torch.cuda.max_memory_allocated(self.device))
        reported = None if peak is None else int(param_bytes_used + (peak - before))
        return {"allocated_before_bytes": before, "peak_allocated_bytes": peak,
                "param_bytes_used": int(param_bytes_used), "reported_peak_bytes": reported}


# ---------------------------------------------------------------------------------------------------------------
# Output paths.

def outputs_for(out_json, suffixes) -> dict:
    """{'json': out, suffix: sibling path}; --out must end with .json."""
    out = Path(out_json)
    if not out.name.endswith(".json"):
        raise SystemExit("--out must end with .json")
    stem = out.name[: -len(".json")]
    paths = {"json": out}
    for s in suffixes:
        paths[s] = out.with_name(stem + s)
    return paths


def refuse_existing(paths: dict, limited: bool):
    for p in paths.values():
        if Path(p).exists():
            raise SystemExit(f"refusing to overwrite {p}")
    if limited and T.under_results(paths["json"]):
        raise SystemExit("--limit-* options are refused under results/")
