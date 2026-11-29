"""Every forward call of the speculative sampler and the target-only path carries no padding.

Tiny random Qwen2 target and draft (CPU, fp32), the same setup as test_t3_spec_qwen.py. A forward pre-hook on each
model records input_ids, attention_mask, position_ids, cache_position and the cache length before the call. Checks
per call: batch size 1, no pad token id among input_ids, attention_mask absent or all ones, positions contiguous with
the cache length, and every fed id is a prompt token at its own position or a token the sampler drew.
"""
import pytest
import torch

import task3.spec as spec
from task3.lm import HFCachedLM
from task3.sampling import EOS_IDS, make_generator
from tests.test_t3_spec_qwen import PROMPT, _tiny


@pytest.fixture(scope="module")
def models():
    return _tiny(6304, 2, 64), _tiny(6305, 1, 32)


class CallLog:
    """Forward pre-hook recording every call of one model."""

    def __init__(self, model):
        self.calls = []
        self.handle = model.register_forward_pre_hook(self, with_kwargs=True)

    def __call__(self, module, args, kwargs):
        assert not args, "positional model inputs"
        cache = kwargs.get("past_key_values")
        ids = kwargs["input_ids"]
        mask = kwargs.get("attention_mask")
        pos = kwargs.get("position_ids")
        cpos = kwargs.get("cache_position")
        self.calls.append({
            "input_ids": ids.detach().cpu().clone(),
            "attention_mask": None if mask is None else mask.detach().cpu().clone(),
            "position_ids": None if pos is None else pos.detach().cpu().clone(),
            "cache_position": None if cpos is None else cpos.detach().cpu().clone(),
            "cache_len": 0 if cache is None else int(cache.get_seq_length()),
        })

    def remove(self):
        self.handle.remove()


@pytest.fixture
def drawn(monkeypatch):
    """Record every token the sampler draws (proposals, residual and bonus tokens, target-only tokens)."""
    out = []
    orig_w, orig_t = spec.sample_from_weights, spec.sample_token

    def rec_w(weights, generator):
        tok = orig_w(weights, generator)
        out.append(tok)
        return tok

    def rec_t(logits, generator):
        tok = orig_t(logits, generator)
        out.append(tok)
        return tok

    monkeypatch.setattr(spec, "sample_from_weights", rec_w)
    monkeypatch.setattr(spec, "sample_token", rec_t)
    return out


def _check_calls(calls, pad_id, drawn_tokens):
    assert calls
    drawn_set = set(drawn_tokens)
    fed = []
    for i, c in enumerate(calls):
        ids = c["input_ids"]
        assert ids.dim() == 2 and ids.shape[0] == 1, f"call {i}: batch shape {tuple(ids.shape)}"
        row = [int(t) for t in ids[0]]
        n, start = len(row), c["cache_len"]
        if pad_id is not None:
            assert pad_id not in row, f"call {i}: pad id {pad_id} in input_ids"
        mask = c["attention_mask"]
        assert mask is None or bool((mask == 1).all()), f"call {i}: attention_mask not all ones"
        want = torch.arange(start, start + n)
        assert c["cache_position"] is not None and torch.equal(c["cache_position"], want), \
            f"call {i}: cache_position {c['cache_position']} with cache length {start}"
        if c["position_ids"] is not None:
            assert torch.equal(c["position_ids"].reshape(-1), want), f"call {i}: position_ids not contiguous"
        assert start <= len(fed), f"call {i}: cache length {start} beyond the {len(fed)} fed positions"
        fed = fed[:start] + row
        for p in range(start, start + n):
            tok = fed[p]
            if p < len(PROMPT):
                assert tok == PROMPT[p], f"call {i}: position {p} holds {tok}, prompt has {PROMPT[p]}"
            else:
                assert tok in drawn_set, f"call {i}: position {p} holds {tok}, never drawn by the sampler"


@pytest.mark.parametrize("gamma", [2, 4])
def test_speculative_calls_carry_no_padding(models, drawn, real_tokenizer, gamma):
    target_model, draft_model = models
    pad_id = real_tokenizer.pad_token_id
    assert pad_id is not None
    logs = CallLog(target_model), CallLog(draft_model)
    try:
        res = spec.speculative_generate(HFCachedLM(target_model), HFCachedLM(draft_model), PROMPT, gamma, 24,
                                        EOS_IDS, make_generator(40 + gamma, "cpu"))
    finally:
        for log in logs:
            log.remove()
    t_log, d_log = logs
    assert len(t_log.calls) == 1 + res["n_rounds"]
    assert len(d_log.calls) == 1 + res["draft_forward_calls"]
    lengths = {len(c["input_ids"][0]) for c in t_log.calls[1:]} | {len(c["input_ids"][0]) for c in d_log.calls[1:]}
    assert len(lengths) > 1, "every call fed the same number of tokens"
    _check_calls(t_log.calls, pad_id, drawn)
    _check_calls(d_log.calls, pad_id, drawn)


@pytest.mark.parametrize("seed", [52, 54])
def test_target_only_calls_carry_no_padding(models, drawn, real_tokenizer, seed):
    target_model, _ = models
    pad_id = real_tokenizer.pad_token_id
    log = CallLog(target_model)
    try:
        res = spec.target_only_generate(HFCachedLM(target_model), PROMPT, 12, EOS_IDS,
                                        make_generator(seed, "cpu"))
    finally:
        log.remove()
    assert len(log.calls) == 1 + res["output_tokens"]
    assert all(len(c["input_ids"][0]) == 1 for c in log.calls[1:])
    _check_calls(log.calls, pad_id, drawn)
