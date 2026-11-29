import torch
import torch.nn.functional as F
from typing import Any, Optional, Union, Protocol, List, Tuple

from ..utils.tokenization import APETokenizer

# typing definitions

class DecodeStepCallable(Protocol):
    def __call__(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        ...


def length_penalty(lengths: torch.Tensor, alpha: float) -> torch.Tensor:
    """GNMT length penalty ((5 + |y|) / 6) ** alpha; alpha = 0 disables normalisation."""
    return ((5.0 + lengths) / 6.0) ** alpha


@torch.no_grad()
def generate(
    decode_step_fn: DecodeStepCallable,
    memory: torch.Tensor,
    tokenizer: Any,
    do_sample: bool = False,
    num_beams: int = 10,
    max_len: int = 100,
    temperature: float = 1.0,
    length_penalty_alpha: float = 0.7,
    device: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Beam search (optionally with multinomial sampling of the beam candidates).

    Strategies:
        - greedy decoding -> ``num_beams=1``, ``do_sample=False``
        - multinomial sampling -> ``num_beams=1``, ``do_sample=True``
        - beam search -> ``num_beams>1``, ``do_sample=False``
        - beam-search multinomial sampling -> ``num_beams>1``, ``do_sample=True``

    Finished hypotheses are frozen: once a beam emits EOS it may only be extended by PAD
    at zero cost, so its score never changes, it occupies exactly one beam slot (no
    duplicates of the same finished hypothesis) and nothing is appended after EOS.
    Search ranks by summed log-probability; the returned hypotheses are re-ranked by the
    length-normalised score (GNMT penalty, ``length_penalty_alpha``). The search starts
    from ``num_beams`` copies of BOS with all but one masked, so ``num_beams`` may exceed
    the vocabulary size; slots that never received a valid hypothesis keep score -inf and
    rank last.

    Returns
    -------
        final_sequences: [B, num_beams, L] token ids (BOS ... EOS PAD ...)
        final_scores:    [B, num_beams] length-normalised log-probabilities, descending
    """
    device = memory.device if device is None else device
    B, K, V = memory.shape[0], num_beams, tokenizer.vocab_size
    bos, eos, pad = int(tokenizer.bos_token_id), int(tokenizer.eos_token_id), int(tokenizer.pad_token_id)
    neg_inf = float("-inf")

    sequences = torch.full((B * K, 1), bos, dtype=torch.long, device=device)
    scores = torch.full((B, K), neg_inf, device=device)
    scores[:, 0] = 0.0                                       # identical BOS copies: keep one live
    finished = torch.zeros(B, K, dtype=torch.bool, device=device)
    lengths = torch.zeros(B, K, device=device)               # tokens generated incl. EOS

    expanded_memory = memory.repeat_interleave(K, dim=0)     # [B*K, P, D]
    past_key_values = None
    # continuation of a finished beam: PAD at 0 log-prob, every other token impossible
    frozen_row = torch.full((V,), neg_inf, device=device)
    frozen_row[pad] = 0.0

    for _ in range(max_len - 1):
        decode_input = sequences[:, -1:] if past_key_values is not None else sequences
        result = decode_step_fn(decode_input, expanded_memory,
                                past_key_values=past_key_values, use_cache=True)
        if len(result) == 3:
            logits, _, new_past_kvs = result
        else:
            logits, _ = result
            new_past_kvs = None
        log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1).view(B, K, V)
        log_probs = torch.where(finished.unsqueeze(-1), frozen_row, log_probs)

        candidates = (scores.unsqueeze(-1) + log_probs).view(B, K * V)
        if do_sample:
            probs = F.softmax(candidates / temperature, dim=-1)
            n_live = int((probs > 0).sum(-1).min())
            if n_live >= K:
                top_idx = torch.multinomial(probs, num_samples=K, replacement=False)
                top_scores = candidates.gather(1, top_idx)
                top_scores, order = top_scores.sort(dim=-1, descending=True)
                top_idx = top_idx.gather(1, order)
            else:  # fewer candidates than beams (first steps): deterministic
                top_scores, top_idx = candidates.topk(K, dim=-1)
        else:
            top_scores, top_idx = candidates.topk(K, dim=-1)

        parent = top_idx // V                                # [B, K] parent beam
        token = top_idx % V                                  # [B, K] appended token
        global_parent = (torch.arange(B, device=device).unsqueeze(1) * K + parent).view(-1)

        sequences = torch.cat([sequences.index_select(0, global_parent), token.view(-1, 1)], dim=1)
        parent_finished = finished.gather(1, parent)
        lengths = lengths.gather(1, parent) + (~parent_finished).float()
        finished = parent_finished | (token == eos)
        scores = top_scores

        if new_past_kvs is not None and all(lkv is not None for lkv in new_past_kvs):
            past_key_values = [tuple(kv.index_select(0, global_parent) for kv in layer_kv)
                               for layer_kv in new_past_kvs]

        # stop when every live beam has finished (-inf placeholder slots are ignored)
        if (finished | torch.isinf(scores)).all():
            break

    normalized = scores / length_penalty(lengths.clamp(min=1.0), length_penalty_alpha)
    normalized = torch.where(torch.isinf(scores), scores, normalized)
    final_scores, order = normalized.sort(dim=-1, descending=True)
    global_order = (torch.arange(B, device=device).unsqueeze(1) * K + order).view(-1)
    final_sequences = sequences.index_select(0, global_order)
    return final_sequences.view(B, K, -1), final_scores
