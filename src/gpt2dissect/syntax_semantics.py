"""Does GPT-2 tell grammatical structure apart from meaning?

Three views of the same sentences (see `stimuli`).

A. Surprisal   how surprised is the model by a word when the sentence is ungrammatical, and
               when it is nonsense?
B. Similarity  at each layer, are sentences grouped by the order of their nouns or by meaning?
C. Probes      from which layer can a linear classifier read out "is this grammatical?" and
               "does this make sense?"
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .model import LM
from .scoring import sentence_features, sentence_logprob, surprisal_bits
from .stimuli import CLASSIC_SENTENCES, ITEMS, agreement_set, four_ways_set

POSITIONS = ["subject", "verb", "the", "object"]
VERSIONS = ["A", "P", "S", "SP"]
COMPARISONS = {
    "A vs S: same words, opposite meaning": ("A", "S"),
    "A vs P: same meaning, other structure": ("A", "P"),
    "A vs SP: same noun order, opposite meaning": ("A", "SP"),
    "A vs A of another item: unrelated": ("A", "other"),
}


def summarize(effect: pd.Series) -> dict[str, float]:
    """Mean, standard error and a one-sample t-test against 0 for a per-item effect."""
    t, p = stats.ttest_1samp(effect, 0)
    return {
        "mean": effect.mean(),
        "sem": effect.sem(),
        "t": t,
        "p": p,
        "share_positive": (effect > 0).mean(),
    }


# ---------------------------------------------------------------------------------------------
# A. Surprisal
# ---------------------------------------------------------------------------------------------


def verb_surprisal(lm: LM, agreement: pd.DataFrame) -> pd.DataFrame:
    """Add the surprisal of the verb, in bits, to every sentence of the agreement set.

    The verb is the first word where an error shows. In "The chefs cooks" it does not agree with
    the subject, and in "The meal cooks" a meal cannot cook.
    """
    agreement = agreement.copy()
    agreement["verb_surprisal"] = surprisal_bits(lm, agreement.prefix, agreement.verb)
    return agreement


def verb_effects(agreement: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cost of each kind of error at the verb.

    Returns the per-item effects (in bits) and their summary. Every comparison uses the same
    verb form, such as "cooks" after "The chef" and after "The chefs", so how common a verb form
    is cannot explain the result. `pair_accuracy` is the share of minimal pairs in which the
    error makes the verb more surprising.
    """
    cell = (
        agreement.groupby(["item", "grammatical", "plausible"])
        .verb_surprisal.mean()
        .unstack(["grammatical", "plausible"])
    )
    by_grammar = agreement.groupby(["item", "grammatical"]).verb_surprisal.mean().unstack()
    by_sense = agreement.groupby(["item", "plausible"]).verb_surprisal.mean().unstack()
    per_item = pd.DataFrame(
        {
            "agreement error": by_grammar[False] - by_grammar[True],
            "role swap": by_sense[False] - by_sense[True],
            "interaction": (cell[(False, False)] - cell[(True, False)])
            - (cell[(False, True)] - cell[(True, True)]),
        }
    )

    syntax_pairs = agreement.pivot_table(
        index=["item", "plausible", "verb_number"], columns="grammatical", values="verb_surprisal"
    )
    semantic_pairs = agreement.pivot_table(
        index=["item", "subject_number", "verb_number"],
        columns="plausible",
        values="verb_surprisal",
    )
    pair_accuracy = {
        "agreement error": (syntax_pairs[False] > syntax_pairs[True]).mean(),
        "role swap": (semantic_pairs[False] > semantic_pairs[True]).mean(),
        "interaction": np.nan,
    }
    effects = pd.DataFrame(
        [
            {"effect": name, **summarize(per_item[name]), "pair_accuracy": pair_accuracy[name]}
            for name in per_item
        ]
    )
    return per_item.reset_index(), effects


def whole_sentences(lm: LM, four_ways: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Total surprisal of the normal sentence, its role swap and its word salad.

    The three hold the same five words, so a model that only counted words would give them the
    same probability. Returns the per-item values and a summary.
    """
    bits = pd.DataFrame(
        {
            name: -sentence_logprob(lm, four_ways[col]) / math.log(2)
            for name, col in [("normal", "A"), ("role swap", "S"), ("word salad", "salad")]
        }
    )
    order = pd.DataFrame(
        [
            {
                "comparison": f"{a} more probable than {b}",
                "share_of_items": (bits[a] < bits[b]).mean(),
            }
            for a, b in [
                ("normal", "role swap"),
                ("role swap", "word salad"),
                ("normal", "word salad"),
            ]
        ]
    )
    means = bits.mean().rename_axis("sentence").reset_index(name="total_surprisal_bits")
    return means, order


def word_by_word(lm: LM, four_ways: pd.DataFrame) -> pd.DataFrame:
    """Surprisal of each word after the first, for the normal sentence and its role swap.

    Shows where in the sentence the role swap costs probability. The verb and "the" are the
    same words in both. The subject and object positions hold the same two nouns in opposite
    places.
    """
    rows = []
    for col, label in [("A", "normal"), ("S", "role swap")]:
        words = [s.split() for s in four_ways[col]]  # ["The", "chef", "cooks", "the", "meal."]
        for k, position in enumerate(POSITIONS, start=1):
            bits = surprisal_bits(lm, [" ".join(w[:k]) for w in words], [w[k] for w in words])
            rows += [
                {"sentence": label, "position": position, "item": i, "bits": b}
                for i, b in enumerate(bits)
            ]
    by_item = pd.DataFrame(rows).pivot_table(
        index=["position", "item"], columns="sentence", values="bits"
    )
    by_item["difference"] = by_item["role swap"] - by_item["normal"]
    table = by_item.groupby("position").agg(
        normal=("normal", "mean"),
        normal_sem=("normal", "sem"),
        role_swap=("role swap", "mean"),
        role_swap_sem=("role swap", "sem"),
        difference=("difference", "mean"),
        difference_sem=("difference", "sem"),
    )
    return table.loc[POSITIONS].reset_index()


def classic_sentences(lm: LM) -> pd.DataFrame:
    """Total surprisal of "Colorless green ideas sleep furiously." and two comparison sentences.

    The sentence is quoted all over the internet, so the model has very likely seen it.
    """
    bits = -sentence_logprob(lm, CLASSIC_SENTENCES) / math.log(2)
    return pd.DataFrame({"sentence": CLASSIC_SENTENCES, "total_surprisal_bits": bits})


# ---------------------------------------------------------------------------------------------
# B. Representational similarity
# ---------------------------------------------------------------------------------------------


def _cosine(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cosine similarity of matching rows of x and y."""
    return (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))


def similarities(feats: np.ndarray, n_items: int) -> pd.DataFrame:
    """Cosine similarity of the normal sentence A to each other version, per layer and item.

    feats has shape (layers, 4 * n_items, d) with the sentences ordered as in VERSIONS. GPT-2's
    hidden states share a large common offset that makes every raw cosine close to 1, so each
    dimension is first standardized over all sentences.
    """
    rows = []
    for layer in range(feats.shape[0]):
        z = StandardScaler().fit_transform(feats[layer])
        vec = {v: z[k * n_items : (k + 1) * n_items] for k, v in enumerate(VERSIONS)}
        vec["other"] = np.roll(vec["A"], 1, axis=0)  # the normal sentence of the previous item
        for name, (a, b) in COMPARISONS.items():
            for item, sim in enumerate(_cosine(vec[a], vec[b])):
                rows.append({"layer": layer, "comparison": name, "item": item, "similarity": sim})
    return pd.DataFrame(rows)


def meaning_index(similarity: pd.DataFrame) -> pd.DataFrame:
    """sim(A, P) - sim(A, SP) per layer.

    P and SP hold the same words in the same structure. P means the same as A, and SP has its
    nouns in the same order as A. A positive index means sentences are grouped by meaning, a
    negative one by noun order.
    """
    wide = similarity.pivot_table(
        index=["layer", "item"], columns="comparison", values="similarity"
    )
    index = (
        wide["A vs P: same meaning, other structure"]
        - wide["A vs SP: same noun order, opposite meaning"]
    )
    return pd.DataFrame(
        [{"layer": layer, **summarize(d)} for layer, d in index.groupby(level="layer")]
    )


def similarity_tables(lm: LM, four_ways: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean similarity per layer and comparison, and the meaning index for both sentence vectors."""
    sentences = [s for v in VERSIONS for s in four_ways[v]]
    by_pool = {
        pool: similarities(sentence_features(lm, sentences, pool=pool), len(four_ways))
        for pool in ["mean", "last"]
    }
    curves = (
        by_pool["mean"]
        .groupby(["layer", "comparison"], sort=False)
        .similarity.agg(["mean", "sem"])
        .reset_index()
    )
    index = pd.concat(
        [meaning_index(sim).assign(pool=pool) for pool, sim in by_pool.items()], ignore_index=True
    )
    return curves, index[["pool", "layer", "mean", "sem", "t", "p", "share_positive"]]


# ---------------------------------------------------------------------------------------------
# C. Probes
# ---------------------------------------------------------------------------------------------


def probes(lm: LM, agreement: pd.DataFrame, n_folds: int = 5) -> pd.DataFrame:
    """Accuracy of a logistic-regression probe at every layer, tested on items it never saw.

    grammatical  all eight versions of an item. Whether a sentence is grammatical depends on
                 the subject and the verb matching in number, not on either word alone. An
                 average of word embeddings cannot express such a match, so layer 0 is at chance.
    plausible    only the sentences with a singular subject. There the sensible and the nonsense
                 version hold exactly the same words, so layer 0 is at chance. With plural
                 subjects the plural noun alone ("chefs" or "meals") would give the answer away.
    """
    feats = sentence_features(lm, agreement.sentence)
    used = {
        "grammatical": np.ones(len(agreement), dtype=bool),
        "plausible": (agreement.subject_number == "sg").to_numpy(),
    }
    cv = GroupKFold(n_splits=n_folds)
    rows = []
    for layer in range(feats.shape[0]):
        for target, rows_used in used.items():
            probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            scores = cross_val_score(
                probe,
                feats[layer][rows_used],
                agreement[target][rows_used],
                groups=agreement["item"][rows_used],
                cv=cv,
            )
            rows.append(
                {"layer": layer, "target": target, "accuracy": scores.mean(), "std": scores.std()}
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------


def run(
    lm: LM,
    out_dir: str | Path,
    items=ITEMS,
    seed: int = 0,
    n_folds: int = 5,
    log: Callable[[str], None] = print,
) -> None:
    """Run parts A, B and C for one model and write one CSV file per table to `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def save(table: pd.DataFrame, name: str) -> pd.DataFrame:
        table.to_csv(out / f"{name}.csv", index=False)
        return table

    four_ways = four_ways_set(items, seed)
    agreement = save(verb_surprisal(lm, agreement_set(items)), "verb_surprisal")
    per_item, effects = verb_effects(agreement)
    save(per_item, "verb_effects_per_item")
    save(effects, "verb_effects")
    cells = agreement.groupby(["grammatical", "plausible"]).verb_surprisal.mean()
    save(cells.reset_index(), "verb_surprisal_2x2")
    means, order = whole_sentences(lm, four_ways)
    save(means, "whole_sentences")
    save(order, "whole_sentence_order")
    save(word_by_word(lm, four_ways), "word_by_word")
    save(classic_sentences(lm), "classic_sentences")
    log(f"{lm.name}: surprisal done")

    curves, index = similarity_tables(lm, four_ways)
    save(curves, "similarity")
    save(index, "meaning_index")
    log(f"{lm.name}: similarity done")

    save(probes(lm, agreement, n_folds), "probes")
    log(f"{lm.name}: probes done")


def compare_models(root: str | Path, models: list[str]) -> pd.DataFrame:
    """One row of headline numbers per model, read from the tables that `run` wrote."""
    rows = []
    for name in models:
        folder = Path(root) / name

        def read(table: str, folder: Path = folder) -> pd.DataFrame:
            return pd.read_csv(folder / f"{table}.csv")

        effects = read("verb_effects").set_index("effect")
        words = read("word_by_word").set_index("position")
        order = read("whole_sentence_order").set_index("comparison").share_of_items
        index = read("meaning_index")
        index = index[index.pool == "mean"]
        probe = read("probes")
        row = {
            "model": name,
            "layers": int(probe.layer.max()),
            "agreement_error_bits": effects.loc["agreement error", "mean"],
            "agreement_error_sem": effects.loc["agreement error", "sem"],
            "agreement_pair_accuracy": effects.loc["agreement error", "pair_accuracy"],
            "role_swap_bits": effects.loc["role swap", "mean"],
            "role_swap_sem": effects.loc["role swap", "sem"],
            "role_swap_p": effects.loc["role swap", "p"],
            "role_swap_pair_accuracy": effects.loc["role swap", "pair_accuracy"],
            "role_swap_bits_at_object": words.loc["object", "difference"],
            "normal_over_role_swap": order["normal more probable than role swap"],
            "role_swap_over_word_salad": order["role swap more probable than word salad"],
            "meaning_index_last_layer": index["mean"].iloc[-1],
            "meaning_index_max": index["mean"].max(),
        }
        for target in ["grammatical", "plausible"]:
            best = probe[probe.target == target].sort_values("accuracy").iloc[-1]
            row[f"{target}_probe_best"] = best.accuracy
            row[f"{target}_probe_best_layer"] = int(best.layer)
        rows.append(row)
    return pd.DataFrame(rows)
