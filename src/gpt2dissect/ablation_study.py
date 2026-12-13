"""The ablation study: which parts of GPT-2 are critical, and where does it break?

Five experiments, each written to one CSV file.

1. single_heads      remove one attention head at a time
2. cumulative_heads  remove more and more heads, in three orders
3. layers            remove the attention part, the MLP part or the whole block of one layer
4. mlp_neurons       remove a random fraction of the MLP neurons in every layer
5. embeddings        add noise to the token or position embeddings, or remove the positions
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .ablation import compute_head_means
from .model import LM
from .scoring import sentence_logprob
from .tasks import ALL_TASKS, CHANCE, SCORES, TaskData, evaluate, sentiment_accuracy

MLP_FRACTIONS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
NOISE_LEVELS = [0.25, 0.5, 1, 2, 4]


@dataclass
class Study:
    """A model, the task data, and the two reference points every experiment needs."""

    lm: LM
    data: TaskData
    head_means: torch.Tensor
    intact: dict[str, float]

    @classmethod
    def start(cls, lm: LM, data: TaskData) -> Study:
        head_means = compute_head_means(lm, data.wiki_chunks)
        return cls(lm, data, head_means, evaluate(lm, data))

    def score(self, tasks=ALL_TASKS, **ablation) -> dict[str, float]:
        return evaluate(self.lm, self.data, tasks=tasks, head_means=self.head_means, **ablation)

    def normalize(self, table: pd.DataFrame) -> pd.DataFrame:
        """Add a column <score>_norm for every score: 1 = intact model, 0 = chance."""
        for s in SCORES:
            if s in table:
                table[s + "_norm"] = (table[s] - CHANCE[s]) / (self.intact[s] - CHANCE[s])
        return table


def intact_model(study: Study) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of the intact model, and its syntax accuracy per BLiMP paradigm.

    The extra column is the sentiment probe trained on the input embeddings alone. Single words
    carry much of the sentiment, so this is the floor for that task.
    """
    lm, data = study.lm, study.data
    embeddings_only = sentiment_accuracy(lm, data, layer=0)
    intact = pd.DataFrame([{**study.intact, "sentiment_acc_embeddings_only": embeddings_only}])

    correct = sentence_logprob(lm, data.syntax_good) > sentence_logprob(lm, data.syntax_bad)
    paradigms = pd.Series(correct).groupby(data.syntax_paradigm, sort=False).mean()
    paradigms = paradigms.rename_axis("paradigm").reset_index(name="accuracy")
    return intact, paradigms


def single_heads(study: Study) -> pd.DataFrame:
    """Remove each head on its own. A head's importance is the rise in next-word loss, in nats.

    The sentiment probe is left out because training it once per head is slow.
    """
    rows = []
    for layer in range(study.lm.n_layers):
        for head in range(study.lm.n_heads):
            scores = study.score(tasks=("next_word", "syntax", "semantics"), heads=[(layer, head)])
            rows.append({"layer": layer, "head": head, **scores})
    table = pd.DataFrame(rows)
    table["loss_increase"] = np.log(table.perplexity) - np.log(study.intact["perplexity"])
    table["syntax_drop"] = study.intact["syntax_acc"] - table.syntax_acc
    table["semantic_drop"] = study.intact["semantic_acc"] - table.semantic_acc
    return table


def zero_vs_mean(study: Study, single: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Remove the most important heads again, this time by their average output.

    If the damage of zeroing a head came from losing what the head says about the input, mean
    ablation would do the same damage.
    """
    rows = []
    for _, head in single.sort_values("loss_increase", ascending=False).head(top).iterrows():
        position = (int(head.layer), int(head["head"]))
        mean = study.score(tasks=("next_word",), heads=[position], head_mode="mean")
        rows.append(
            {
                "layer": position[0],
                "head": position[1],
                "perplexity_zero": head.perplexity,
                "perplexity_mean": mean["perplexity"],
            }
        )
    return pd.DataFrame(rows)


def cumulative_heads(study: Study, single: pd.DataFrame, n_seeds: int = 5) -> pd.DataFrame:
    """Remove heads cumulatively, one layer's worth at a time, in three orders.

    least important first, most important first (importance from `single_heads`), and random.
    The random order is repeated over seeds and also run with mean ablation.
    """
    by_importance = [
        (int(layer), int(head))
        for layer, head in single.sort_values("loss_increase")[["layer", "head"]].to_numpy()
    ]
    orders = [
        ("least important first", 0, by_importance),
        ("most important first", 0, by_importance[::-1]),
    ]
    for seed in range(n_seeds):
        shuffled = by_importance.copy()
        random.Random(seed).shuffle(shuffled)
        orders.append(("random", seed, shuffled))

    steps = range(0, len(by_importance) + 1, study.lm.n_heads)
    rows = []
    for order_name, seed, order in orders:
        for mode in ["zero", "mean"] if order_name == "random" else ["zero"]:
            for k in steps:
                scores = study.score(heads=order[:k], head_mode=mode)
                rows.append(
                    {
                        "order": order_name,
                        "head_mode": mode,
                        "seed": seed,
                        "n_removed": k,
                        **scores,
                    }
                )
    return study.normalize(pd.DataFrame(rows))


def break_points(cumulative: pd.DataFrame) -> pd.DataFrame:
    """Heads removed when a task first loses half of its above-chance score (empty if never)."""
    rows = []
    for (order, mode), d in cumulative.groupby(["order", "head_mode"], sort=False):
        row = {"order": order, "head_mode": mode}
        for s in SCORES:
            curve = d.groupby("n_removed")[s + "_norm"].mean()
            below = curve[curve < 0.5]
            row[s] = int(below.index.min()) if len(below) else pd.NA
        rows.append(row)
    return pd.DataFrame(rows).astype({s: "Int64" for s in SCORES})


def layers(study: Study) -> pd.DataFrame:
    """Remove the attention part, the MLP part or the whole block of each layer in turn."""
    rows = []
    for layer in range(study.lm.n_layers):
        for part, ablation in [
            ("attention", {"attn_layers": [layer]}),
            ("MLP", {"mlp_layers": [layer]}),
            ("whole block", {"attn_layers": [layer], "mlp_layers": [layer]}),
        ]:
            rows.append({"layer": layer, "part": part, **study.score(**ablation)})
    return study.normalize(pd.DataFrame(rows))


def mlp_neurons(study: Study, n_seeds: int = 5) -> pd.DataFrame:
    """Remove a random fraction of the MLP neurons in every layer."""
    rows = []
    for seed in range(n_seeds):
        for frac in MLP_FRACTIONS:
            rows.append({"seed": seed, "fraction": frac, **study.score(mlp_frac=frac, seed=seed)})
    return study.normalize(pd.DataFrame(rows))


def embeddings(study: Study, n_seeds: int = 5) -> pd.DataFrame:
    """Corrupt the input: Gaussian noise on token or position embeddings, or no positions.

    Noise level 1 means noise with the same standard deviation as the embeddings themselves.
    Every noise level is repeated with a fresh draw of the noise per seed.
    """
    rows = [{"input": "position removed", "noise": np.nan, "seed": 0, **study.score(no_pos=True)}]
    for seed in range(n_seeds):
        for level in NOISE_LEVELS:
            for kind, key in [("token noise", "token_noise"), ("position noise", "pos_noise")]:
                scores = study.score(seed=seed, **{key: level})
                rows.append({"input": kind, "noise": level, "seed": seed, **scores})
    return study.normalize(pd.DataFrame(rows))


def summary(
    study: Study,
    cumulative: pd.DataFrame,
    layer_table: pd.DataFrame,
    mlp_table: pd.DataFrame,
    embedding_table: pd.DataFrame,
) -> pd.DataFrame:
    """The main conditions of all experiments side by side."""
    columns = ["perplexity", *SCORES]
    n_heads, n_all = study.lm.n_heads, study.lm.n_layers * study.lm.n_heads
    half = n_all // 2 // n_heads * n_heads

    def pick(table: pd.DataFrame, **conditions) -> dict:
        mask = np.ones(len(table), dtype=bool)
        for col, value in conditions.items():
            mask &= (table[col] == value).to_numpy()
        return table.loc[mask, columns].mean().to_dict()

    zero = cumulative[cumulative.head_mode == "zero"]
    worst_attn = layer_table[layer_table.part == "attention"].sort_values("next_word_acc").iloc[0]
    worst_mlp = layer_table[layer_table.part == "MLP"].sort_values("next_word_acc").iloc[0]
    rows = {
        "intact model": study.intact,
        f"{n_heads} most important heads removed": pick(
            zero, order="most important first", n_removed=n_heads
        ),
        f"{half} least important heads removed (half)": pick(
            zero, order="least important first", n_removed=half
        ),
        f"{half} random heads removed (half)": pick(zero, order="random", n_removed=half),
        f"all {n_all} heads removed": pick(zero, order="random", n_removed=n_all),
        f"attention of layer {int(worst_attn.layer)} removed (worst single)": pick(
            layer_table, part="attention", layer=worst_attn.layer
        ),
        f"MLP of layer {int(worst_mlp.layer)} removed (worst single)": pick(
            layer_table, part="MLP", layer=worst_mlp.layer
        ),
        "50% of MLP neurons removed": pick(mlp_table, fraction=0.5),
        "position embeddings removed": pick(embedding_table, input="position removed"),
        "token noise, level 1": pick(embedding_table, input="token noise", noise=1),
    }
    return pd.DataFrame([{"condition": name, **scores} for name, scores in rows.items()])[
        ["condition", *columns]
    ]


def run(
    lm: LM,
    data: TaskData,
    out_dir: str | Path,
    n_seeds: int = 5,
    log: Callable[[str], None] = print,
) -> None:
    """Run all five experiments and write one CSV file per table to `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def timed(name: str, fn, *args, **kwargs):
        start = time.time()
        result = fn(*args, **kwargs)
        log(f"{name}: {time.time() - start:.0f} s")
        return result

    def save(table: pd.DataFrame, name: str) -> pd.DataFrame:
        table.to_csv(out / f"{name}.csv", index=False)
        return table

    study = timed("intact model", Study.start, lm, data)
    intact, paradigms = intact_model(study)
    save(intact, "intact")
    save(paradigms, "blimp_paradigms")

    single = save(timed("1 single heads", single_heads, study), "single_heads")
    save(zero_vs_mean(study, single), "zero_vs_mean")
    cumulative = save(
        timed("2 cumulative heads", cumulative_heads, study, single, n_seeds), "cumulative_heads"
    )
    save(break_points(cumulative), "break_points")
    layer_table = save(timed("3 layers", layers, study), "layers")
    mlp_table = save(timed("4 MLP neurons", mlp_neurons, study, n_seeds), "mlp_neurons")
    embedding_table = save(timed("5 embeddings", embeddings, study, n_seeds), "embeddings")
    save(summary(study, cumulative, layer_table, mlp_table, embedding_table), "summary")
