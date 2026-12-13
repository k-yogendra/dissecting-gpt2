"""The statistics return known answers on made-up numbers."""

import numpy as np
import pandas as pd
import pytest

from gpt2dissect.ablation_study import break_points
from gpt2dissect.stimuli import ITEMS, agreement_set
from gpt2dissect.summary import markdown_table
from gpt2dissect.syntax_semantics import VERSIONS, meaning_index, similarities, verb_effects
from gpt2dissect.tasks import SCORES


@pytest.mark.filterwarnings("ignore:Precision loss")  # the made-up effects have no spread
def test_verb_effects_recover_a_known_effect():
    table = agreement_set(ITEMS[:6])
    table["verb_surprisal"] = 10 + 3 * ~table.grammatical + 1 * ~table.plausible
    per_item, effects = verb_effects(table)
    effects = effects.set_index("effect")

    assert np.allclose(per_item["agreement error"], 3)
    assert np.allclose(per_item["role swap"], 1)
    assert np.allclose(per_item["interaction"], 0)
    assert effects.loc["agreement error", "pair_accuracy"] == 1.0
    assert effects.loc["role swap", "share_positive"] == 1.0


def test_meaning_index_sign():
    """If the passive P looks like A the index is positive, if SP looks like A it is negative."""
    rng = np.random.default_rng(0)
    n_items, dim = 20, 8
    a, other = rng.normal(size=(n_items, dim)), rng.normal(size=(n_items, dim))
    noise = 0.1 * rng.normal(size=(n_items, dim))
    vectors = {"A": a, "P": a + noise, "S": other, "SP": other + noise}
    by_meaning = np.concatenate([vectors[v] for v in VERSIONS])[None]
    vectors["P"], vectors["SP"] = vectors["SP"], vectors["P"]
    by_order = np.concatenate([vectors[v] for v in VERSIONS])[None]

    assert meaning_index(similarities(by_meaning, n_items))["mean"].item() > 0.5
    assert meaning_index(similarities(by_order, n_items))["mean"].item() < -0.5


def test_break_point_is_the_first_step_below_half():
    steps = [0, 12, 24, 36]
    curves = {"syntax_acc_norm": [1.0, 0.7, 0.4, 0.6], "semantic_acc_norm": [1.0, 0.9, 0.8, 0.7]}
    table = pd.DataFrame({"order": "random", "head_mode": "zero", "n_removed": steps, **curves})
    for score in SCORES:
        if score + "_norm" not in table:
            table[score + "_norm"] = 1.0
    points = break_points(table).iloc[0]

    assert points.syntax_acc == 24
    assert pd.isna(points.semantic_acc)


def test_markdown_table():
    table = pd.DataFrame({"name": ["a", "b"], "n": [1, 2], "share": [0.5, np.nan]})
    lines = markdown_table(table, {"share": "{:.0%}"}).splitlines()
    assert lines[0] == "| name | n | share |"
    assert lines[1] == "|---|---:|---:|"
    assert lines[2:] == ["| a | 1 | 50% |", "| b | 2 | – |"]
