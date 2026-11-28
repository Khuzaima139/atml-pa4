"""Shared tiny fixtures of the Task 3 evaluation tests: tiny random Qwen2 target and draft (real tokenizer and
vocabulary size), four LoRA adapters with their merged drafts, imported-style training and merge records, the seven
prefix banks (three held-out items each) and a tiny teacher collection."""
import json

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from common.io import sha256_gz_content, write_jsonl_gz
from task3 import data as D
from task3 import distill as T
from task3 import evalsetup as E
from task3.banks import select_positions
from task3.sampling import VOCAB_SIZE

BANK_NAMES = ("teacher", "original_draft", "exact_spec_original_gamma4", "own_off_policy_6304",
              "own_off_policy_6305", "own_on_policy_6304", "own_on_policy_6305")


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


def build_env(root):
    """Writes every fixture under root and returns the paths (and the tokenizer)."""
    rv = D.revisions()["model_target"]
    tok = AutoTokenizer.from_pretrained(rv["repo"], revision=rv["revision"], local_files_only=True)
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
    # Tiny banks: one math, one familiar and one shifted item each; random responses (bins 1-16 to 65-192).
    items, _ = E.heldout_items()
    g = torch.Generator().manual_seed(1)
    bdir = root / "banks"
    for bi, bank in enumerate(BANK_NAMES):
        recs = []
        for j in (0, 60, 90):
            it = items[j]
            seq = torch.randint(0, 150000, (70 + bi + (j == 90),), generator=g).tolist()
            pos = select_positions(it["prompt_id"], bank, len(seq))
            ids = D.chat_ids(tok, it["prompt"])
            recs.append({"record_type": "sequence", "prompt_id": it["prompt_id"], "bank": bank, "prompt_index": j,
                         "domain": it["domain"], "group": it["group"], "prompt_token_ids": ids,
                         "response_token_ids": seq, "positions": pos})
            recs += [{"record_type": "position", "prompt_id": it["prompt_id"], "bank": bank, "position": p,
                      "response_prefix_token_ids": seq[: p - 1], "sampled_token_id": seq[p - 1]} for p in pos]
        write_jsonl_gz(bdir / f"{bank}.jsonl.gz", recs)
        (bdir / f"{bank}.json").write_text(json.dumps({"status": "ok", "meta": {"git_commit": "x"},
                                                       "n_positions": sum(r["record_type"] == "position"
                                                                          for r in recs),
                                                       "output_content_sha256": sha256_gz_content(
                                                           bdir / f"{bank}.jsonl.gz")}))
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


