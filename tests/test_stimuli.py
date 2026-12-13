"""The sentence sets have the controls the analyses rely on."""

import random

from gpt2dissect.stimuli import (
    ITEMS,
    TRIPLES,
    agreement_set,
    four_ways_set,
    role_swap_pairs,
    word_salad,
)


def words(sentence: str) -> list[str]:
    return sorted(sentence.rstrip(".").lower().split())


def test_role_swap_pairs_hold_the_same_words():
    good, bad = role_swap_pairs()
    assert len(good) == len(bad) == len(TRIPLES)
    assert all(words(g) == words(b) and g != b for g, b in zip(good, bad, strict=True))


def test_agreement_set_is_a_full_2x2x2_design():
    table = agreement_set()
    assert len(table) == 8 * len(ITEMS)
    counts = table.groupby(["item", "plausible", "subject_number", "verb_number"]).size()
    assert (counts == 1).all()
    assert (table.grammatical == (table.subject_number == table.verb_number)).all()
    assert table.grammatical.mean() == 0.5
    assert table.plausible.mean() == 0.5


def test_agreement_prefix_and_verb_start_the_sentence():
    table = agreement_set()
    assert all(
        s.startswith(f"{p} {v} ")
        for s, p, v in zip(table.sentence, table.prefix, table.verb, strict=True)
    )


def test_each_verb_form_appears_in_a_grammatical_and_an_ungrammatical_sentence():
    table = agreement_set()
    per_form = table.groupby(["item", "plausible", "verb"]).grammatical.agg(["sum", "count"])
    assert (per_form["count"] == 2).all()
    assert (per_form["sum"] == 1).all()


def test_same_word_pairs_for_the_plausibility_probe():
    """With a singular subject the sensible and the nonsense sentence hold the same words."""
    table = agreement_set()
    singular = table[table.subject_number == "sg"]
    for _, group in singular.groupby(["item", "verb_number"]):
        sensible, nonsense = group[group.plausible], group[~group.plausible]
        assert words(sensible.sentence.item()) == words(nonsense.sentence.item())


def test_four_ways_controls():
    table = four_ways_set()
    assert len(table) == len(ITEMS)
    for row in table.itertuples():
        assert words(row.A) == words(row.S) == words(row.salad)  # same words, three orders
        assert words(row.P) == words(row.SP)  # the two passives hold the same words
        assert row.A.split()[1] == row.SP.split()[1]  # SP keeps the noun order of A
        assert row.A.split()[1] == row.P.rstrip(".").split()[-1]  # P reverses it


def test_word_salad_moves_the_verb_and_is_reproducible():
    sentence = "The chef cooks the meal."
    salad = word_salad(sentence, random.Random(0))
    assert salad == word_salad(sentence, random.Random(0))
    assert salad.rstrip(".").lower().split()[2] != "cooks"
    assert salad[0].isupper() and salad.endswith(".")
