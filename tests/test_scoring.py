"""Probabilities and sentence vectors do not depend on batching or padding."""

import math

import numpy as np
import torch

from gpt2dissect.scoring import (
    next_word_scores,
    pair_accuracy,
    sentence_features,
    sentence_logprob,
    surprisal_bits,
)

SHORT = "The chef cooks the meal."
LONG = "The meal is cooked by the chef."


def test_logprob_ignores_padding(lm):
    together = sentence_logprob(lm, [SHORT, LONG])
    alone = np.concatenate([sentence_logprob(lm, [SHORT]), sentence_logprob(lm, [LONG])])
    assert np.allclose(together, alone, atol=1e-4)
    assert np.all(together < 0)


def test_logprob_is_the_sum_of_token_logprobs(lm):
    ids = lm.tok(lm.tok.bos_token + SHORT, return_tensors="pt").input_ids
    with torch.no_grad():
        logp = lm.model(ids).logits.log_softmax(-1)
    expected = sum(logp[0, i, ids[0, i + 1]].item() for i in range(ids.shape[1] - 1))
    assert math.isclose(sentence_logprob(lm, [SHORT])[0], expected, abs_tol=1e-4)


def test_surprisal_follows_the_chain_rule(lm):
    bits = surprisal_bits(lm, ["The chef", "The chefs"], ["cooks", "cooks"])
    assert np.all(bits > 0)
    whole = sentence_logprob(lm, ["The chef cooks"])[0]
    prefix = sentence_logprob(lm, ["The chef"])[0]
    assert math.isclose(whole, prefix - bits[0] * math.log(2), abs_tol=1e-4)


def test_pair_accuracy_is_one_minus_the_reverse(lm):
    good, bad = [SHORT, LONG], ["The meal cooks the chef.", "The chef is cooked by the meal."]
    assert pair_accuracy(lm, good, bad) + pair_accuracy(lm, bad, good) == 1.0


def test_next_word_scores_do_not_depend_on_batch_size(lm, chunks):
    one = next_word_scores(lm, chunks, batch_size=1)
    all_at_once = next_word_scores(lm, chunks, batch_size=len(chunks))
    assert math.isclose(one["perplexity"], all_at_once["perplexity"], rel_tol=1e-4)
    assert one["next_word_acc"] == all_at_once["next_word_acc"]
    assert one["perplexity"] > 1


def test_features_shape_and_layer_selection(lm):
    feats = sentence_features(lm, [SHORT, LONG])
    assert feats.shape == (lm.n_layers + 1, 2, lm.d_model)
    assert np.allclose(sentence_features(lm, [SHORT, LONG], layer=1), feats[1])
    assert np.allclose(sentence_features(lm, [SHORT, LONG], layer=-1), feats[-1])


def test_features_ignore_padding(lm):
    for pool in ["mean", "last"]:
        together = sentence_features(lm, [SHORT, LONG], pool=pool)
        alone = sentence_features(lm, [SHORT], pool=pool)
        assert np.allclose(together[:, :1], alone, atol=1e-5)


def test_last_token_feature_is_the_final_hidden_state(lm):
    ids = lm.tok(lm.tok.bos_token + SHORT, return_tensors="pt").input_ids
    with torch.no_grad():
        states = lm.model.transformer(ids, output_hidden_states=True).hidden_states
    feats = sentence_features(lm, [SHORT, LONG], pool="last")
    assert np.allclose(feats[-1, 0], states[-1][0, -1].numpy(), atol=1e-5)


def test_mean_feature_leaves_out_the_start_token(lm):
    ids = lm.tok(lm.tok.bos_token + SHORT, return_tensors="pt").input_ids
    with torch.no_grad():
        embeddings = lm.model.transformer(ids, output_hidden_states=True).hidden_states[0]
    feats = sentence_features(lm, [SHORT], pool="mean")
    assert np.allclose(feats[0, 0], embeddings[0, 1:].mean(0).numpy(), atol=1e-5)
