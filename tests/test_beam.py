"""Beam search: finished hypotheses are frozen, never duplicated, ranked by the
length-normalised score, and decoding stops at EOS."""
import math

import pytest
import torch

from matformer.inference.generation import generate, length_penalty
from matformer.utils.tokenization import TokenizerWrapper

PAD, BOS, EOS, A, B, C = 0, 1, 2, 3, 4, 5


class Tok:
    bos_token_id, eos_token_id, pad_token_id, vocab_size = BOS, EOS, PAD, 6


def dist(prefix):
    """Mock LM. BOS→A (.99); A→EOS .6 / B .3 / C .1; B→EOS .9 / C .1; C→EOS .5 / A .5.
    After EOS the distribution is untrained garbage (what the old search kept extending)."""
    p = torch.full((6,), 1e-4)
    last = prefix[-1]
    if EOS in prefix[1:]:
        p[EOS], p[C], p[A] = .4, .3, .3
    elif last == BOS:
        p[A] = .99
    elif last == A:
        p[EOS], p[B], p[C] = .6, .3, .1
    elif last == B:
        p[EOS], p[C] = .9, .1
    elif last == C:
        p[EOS], p[A] = .5, .5
    return (p / p.sum()).log()


def step(tgt, mem, past_key_values=None, use_cache=True):
    return torch.stack([dist(r.tolist()) for r in tgt])[:, None, :], None


def logp(tokens):
    seq, total = [BOS], 0.0
    for t in tokens:
        total += dist(seq)[t].item()
        seq.append(t)
    return total


def hyp(row):
    row = row.tolist()[1:]
    return tuple(row[:row.index(EOS) + 1]) if EOS in row else tuple(row)


def run(**kw):
    kw = {"num_beams": 4, "max_len": 8, "device": "cpu", **kw}
    return generate(step, torch.zeros(1, 1, 1), Tok(), **kw)


def test_finished_beams_are_frozen_and_unique():
    seqs, scores = run(length_penalty_alpha=0.0)
    hyps = [hyp(r) for r in seqs[0]]
    assert len(set(hyps)) == len(hyps)                         # no duplicated hypothesis
    for r in seqs[0].tolist():                                 # nothing but PAD after EOS
        if EOS in r[1:]:
            assert set(r[r.index(EOS, 1) + 1:]) <= {PAD}
    # scores are exact sequence log-probs (post-EOS steps add nothing)
    for h, sc in zip(hyps, scores[0].tolist()):
        assert sc == pytest.approx(logp(h), abs=1e-4)
    assert hyps[0] == (A, EOS) and hyps[1] == (A, B, EOS)


def test_ranking_uses_length_penalty():
    alpha = 0.7
    seqs, scores = run(length_penalty_alpha=alpha)
    hyps = [hyp(r) for r in seqs[0]]
    expected = [logp(h) / length_penalty(torch.tensor(float(len(h))), alpha).item() for h in hyps]
    assert scores[0].tolist() == pytest.approx(expected, abs=1e-4)
    assert scores[0].tolist() == sorted(scores[0].tolist(), reverse=True)


def test_more_beams_than_vocabulary():
    seqs, scores = run(num_beams=10, max_len=6, length_penalty_alpha=0.0)
    finite = torch.isfinite(scores[0])
    assert finite.sum() >= 4 and scores[0, 0] == pytest.approx(math.log(.99 * .6 / (1 + 5e-4)), abs=1e-2)
    hyps = [hyp(r) for r, f in zip(seqs[0], finite) if f]
    assert len(set(hyps)) == len(hyps)


def test_kv_cache_path_matches_full_recompute():
    """A decode fn that returns a KV cache must give identical results to one that doesn't."""
    def cached_step(tgt, mem, past_key_values=None, use_cache=True):
        hist = tgt if past_key_values is None else torch.cat([past_key_values[0][0], tgt], dim=1)
        logits = torch.stack([dist(r.tolist()) for r in hist])[:, None, :]
        return logits, None, [(hist, hist)]
    a = run(length_penalty_alpha=0.7)
    b = generate(cached_step, torch.zeros(1, 1, 1), Tok(), num_beams=4, max_len=8, device="cpu")
    assert torch.equal(a[0], b[0]) and torch.allclose(a[1], b[1])


def test_batched_items_are_independent():
    seqs, scores = generate(step, torch.zeros(3, 1, 1), Tok(), num_beams=4, max_len=8, device="cpu")
    assert torch.equal(seqs[0], seqs[2]) and torch.allclose(scores[0], scores[1])


class _HFStub:
    """Minimal HF-like tokenizer: ids → letters, specials dropped when asked."""
    bos_token_id, eos_token_id, pad_token_id, vocab_size = BOS, EOS, PAD, 6
    letters = {A: "C", B: "O", C: "N"}

    def batch_decode(self, seqs, skip_special_tokens=True):
        return ["".join(self.letters.get(t, "") for t in s) for s in seqs]


def test_decode_truncates_at_first_eos():
    tok = TokenizerWrapper(_HFStub())
    out = tok.batch_decode(torch.tensor([[BOS, A, B, EOS, C, A, PAD], [BOS, A, A, A, A, A, A]]))
    assert out == ["CO", "CCCCCC"]
