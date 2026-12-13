"""Reading a language model from the outside (probabilities) and the inside (hidden states)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .model import LM


@torch.no_grad()
def next_word_scores(lm: LM, chunks: torch.Tensor, batch_size: int = 16) -> dict[str, float]:
    """Perplexity and top-1 accuracy of predicting every next token in `chunks`.

    chunks has shape (n_chunks, chunk_len) and holds token ids.
    """
    total_loss, n_correct, n_tokens = 0.0, 0, 0
    for i in range(0, len(chunks), batch_size):
        x = chunks[i : i + batch_size].to(lm.device)
        logits = lm.model(x).logits[:, :-1]  # the prediction made at each position
        target = x[:, 1:]  # the token that really came next
        total_loss += F.cross_entropy(
            logits.flatten(0, 1), target.flatten(), reduction="sum"
        ).item()
        n_correct += (logits.argmax(-1) == target).sum().item()
        n_tokens += target.numel()
    return {"perplexity": math.exp(total_loss / n_tokens), "next_word_acc": n_correct / n_tokens}


@torch.no_grad()
def sentence_logprob(lm: LM, sentences: Sequence[str], batch_size: int = 64) -> np.ndarray:
    """Total log-probability log P(sentence) of each sentence, in nats."""
    sentences = list(sentences)
    out: list[float] = []
    for i in range(0, len(sentences), batch_size):
        # Put <|endoftext|> in front so that the first word is scored as well
        text = [lm.tok.bos_token + s for s in sentences[i : i + batch_size]]
        batch = lm.tok(text, return_tensors="pt", padding=True).to(lm.device)
        logp = lm.model(**batch).logits[:, :-1].log_softmax(-1)
        target = batch.input_ids[:, 1:]
        token_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        token_logp = token_logp * batch.attention_mask[:, 1:]  # ignore the padding
        out += token_logp.sum(1).tolist()
    return np.array(out)


def pair_accuracy(lm: LM, good: Sequence[str], bad: Sequence[str]) -> float:
    """Share of minimal pairs in which the correct sentence gets the higher probability."""
    return float(np.mean(sentence_logprob(lm, good) > sentence_logprob(lm, bad)))


def surprisal_bits(lm: LM, prefixes: Sequence[str], words: Sequence[str]) -> np.ndarray:
    """Surprisal of `word` right after `prefix`, -log2 P(word | prefix), in bits."""
    with_word = sentence_logprob(
        lm, [f"{p} {w}" if p else w for p, w in zip(prefixes, words, strict=True)]
    )
    without_word = sentence_logprob(lm, prefixes)
    return (without_word - with_word) / math.log(2)


@torch.no_grad()
def sentence_features(
    lm: LM,
    sentences: Sequence[str],
    pool: str = "mean",
    layer: int | None = None,
    bos: bool = True,
    batch_size: int = 64,
) -> np.ndarray:
    """One vector per sentence from the hidden states.

    Returns shape (n_layers + 1, n_sentences, d_model), where index 0 is the input embedding.
    With `layer` set, only that layer is returned, with shape (n_sentences, d_model).

    pool="mean"  average over the tokens of the sentence
    pool="last"  the last token, the only position that has seen the whole sentence
    bos          put <|endoftext|> in front (it is never part of the average)
    """
    if pool not in ("mean", "last"):
        raise ValueError(f"unknown pool: {pool!r}")
    sentences = list(sentences)
    out = []
    for i in range(0, len(sentences), batch_size):
        text = sentences[i : i + batch_size]
        if bos:
            text = [lm.tok.bos_token + s for s in text]
        batch = lm.tok(text, return_tensors="pt", padding=True).to(lm.device)
        states = lm.model.transformer(**batch, output_hidden_states=True).hidden_states
        hidden = torch.stack(states) if layer is None else states[layer][None]
        if pool == "mean":
            mask = batch.attention_mask.clone()
            if bos:
                mask[:, 0] = 0
            mask = mask[None, :, :, None]  # shape (1, batch, tokens, 1)
            out.append(((hidden * mask).sum(2) / mask.sum(2)).cpu())
        else:
            last = batch.attention_mask.sum(1) - 1  # position of the last real token
            out.append(hidden[:, torch.arange(len(text)), last].cpu())
    feats = torch.cat(out, dim=1).numpy()
    return feats if layer is None else feats[0]
