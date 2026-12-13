"""Builds results/summary.md, the result tables in readable form, from the CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .model import model_order
from .syntax_semantics import compare_models
from .tasks import SCORES


def markdown_table(table: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    """A GitHub markdown table. `formats` maps a column to a format such as "{:.1f}"."""
    formats = formats or {}

    def cell(col: str, value) -> str:
        if pd.isna(value):
            return "–"
        return formats[col].format(value) if col in formats else str(value)

    cells = [[cell(col, value) for value in table[col]] for col in table.columns]
    numeric = [pd.api.types.is_numeric_dtype(table[col]) for col in table.columns]
    lines = [
        "| " + " | ".join(map(str, table.columns)) + " |",
        "|" + "|".join("---:" if n else "---" for n in numeric) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in zip(*cells, strict=True)]
    return "\n".join(lines)


PERCENT = "{:.1%}"
SCORE_FORMATS = {"perplexity": "{:,.1f}", **dict.fromkeys(SCORES, PERCENT)}
SCORE_LABELS = {
    "perplexity": "Perplexity",
    "next_word_acc": "Next word",
    "syntax_acc": "Syntax",
    "semantic_acc": "Semantics",
    "sentiment_acc": "Sentiment",
}


def _scores(table: pd.DataFrame, first: list[str]) -> str:
    columns = [*first, "perplexity", *SCORES]
    return markdown_table(
        table[columns].rename(columns=SCORE_LABELS),
        {SCORE_LABELS[k]: v for k, v in SCORE_FORMATS.items()},
    )


def ablation_section(folder: Path) -> str:
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(folder / f"{name}.csv")

    intact = read("intact")
    single = read("single_heads")
    n_heads = len(single)
    top = single.sort_values("loss_increase", ascending=False).head(10)
    zero_mean = read("zero_vs_mean")
    breaks = read("break_points").astype({s: "Int64" for s in SCORES})
    layer_ppl = read("layers").pivot(index="layer", columns="part", values="perplexity")
    layer_ppl = layer_ppl[["attention", "MLP", "whole block"]].reset_index()
    mlp = read("mlp_neurons").groupby("fraction")[["perplexity", *SCORES]].mean().reset_index()
    per_layer = single.groupby("layer").loss_increase.mean()
    noise = (
        read("embeddings")
        .groupby(["input", "noise"], dropna=False, sort=False)[["perplexity", *SCORES]]
        .mean()
        .reset_index()
        .sort_values(["noise", "input"], na_position="first", kind="stable")
    )

    parts = [
        "## Ablation study",
        "### Intact model",
        _scores(intact, []),
        f"Sentiment probe on the input embeddings alone: "
        f"{intact.sentiment_acc_embeddings_only[0]:.1%}",
        "### Syntax accuracy per BLiMP paradigm",
        markdown_table(read("blimp_paradigms"), {"accuracy": PERCENT}),
        "### The ten most important heads",
        markdown_table(
            top[["layer", "head", "perplexity", "loss_increase", "syntax_acc", "semantic_acc"]],
            {
                "perplexity": "{:,.1f}",
                "loss_increase": "{:.3f}",
                "syntax_acc": PERCENT,
                "semantic_acc": PERCENT,
            },
        ),
        f"Heads whose removal raises the loss by less than 0.01 nats: "
        f"{(single.loss_increase < 0.01).sum()} of {n_heads}",
        f"Mean rise in loss per head: layer 0 {per_layer.iloc[0]:.2f} nats, "
        f"largest other layer {per_layer.iloc[1:].max():.3f} nats",
        "Spearman correlation between importance maps: "
        + ", ".join(
            f"{a} and {b} {single[[a, b]].corr(method='spearman').iloc[0, 1]:.2f}"
            for a, b in [("loss_increase", "syntax_drop"), ("loss_increase", "semantic_drop")]
        ),
        "### Zero ablation and mean ablation of the five most important heads",
        markdown_table(zero_mean, {"perplexity_zero": "{:,.1f}", "perplexity_mean": "{:,.1f}"}),
        "### Break points",
        "Heads removed when a task has lost half of its above-chance score. "
        "A dash means the task never breaks.",
        markdown_table(breaks),
        "### Perplexity when one part of one layer is removed",
        markdown_table(layer_ppl, dict.fromkeys(["attention", "MLP", "whole block"], "{:,.1f}")),
        "### Random removal of MLP neurons in every layer",
        _scores(mlp, ["fraction"]),
        "### Corrupted input embeddings",
        "Means over the noise seeds.",
        _scores(noise, ["input", "noise"]),
        "### Main conditions",
        _scores(read("summary"), ["condition"]),
    ]
    return "\n\n".join(parts)


def syntax_section(root: Path, models: list[str]) -> str:
    parts = ["## Syntax and semantics"]
    if len(models) > 1:
        comparison = compare_models(root, models)
        comparison.to_csv(root / "model_comparison.csv", index=False)
        parts += ["### Model sizes", markdown_table(_one_measure_per_row(comparison))]

    for name in models:
        folder = root / name

        def read(table: str, folder: Path = folder) -> pd.DataFrame:
            return pd.read_csv(folder / f"{table}.csv")

        index = read("meaning_index").pivot(index="layer", columns="pool", values="mean")
        probe = read("probes").pivot(index="layer", columns="target", values="accuracy")
        layers = index.join(probe).reset_index()
        layers = layers.rename(
            columns={"mean": "meaning index, mean over tokens", "last": "meaning index, last token"}
        )
        parts += [
            f"### {name}",
            "Mean surprisal of the verb in bits",
            markdown_table(read("verb_surprisal_2x2"), {"verb_surprisal": "{:.2f}"}),
            "Extra surprisal at the verb caused by each error, tested across items",
            markdown_table(
                read("verb_effects"),
                {
                    "mean": "{:.2f}",
                    "sem": "{:.2f}",
                    "t": "{:.2f}",
                    "p": "{:.2g}",
                    "share_positive": PERCENT,
                    "pair_accuracy": PERCENT,
                },
            ),
            "Surprisal of each word in bits",
            markdown_table(
                read("word_by_word")[["position", "normal", "role_swap", "difference"]],
                dict.fromkeys(["normal", "role_swap", "difference"], "{:.2f}"),
            ),
            "Total surprisal of whole sentences in bits",
            markdown_table(read("whole_sentences"), {"total_surprisal_bits": "{:.1f}"}),
            markdown_table(read("whole_sentence_order"), {"share_of_items": PERCENT}),
            markdown_table(read("classic_sentences"), {"total_surprisal_bits": "{:.1f}"}),
            "Meaning index and probe accuracy per layer",
            markdown_table(
                layers,
                {
                    "meaning index, mean over tokens": "{:.3f}",
                    "meaning index, last token": "{:.3f}",
                    "grammatical": PERCENT,
                    "plausible": PERCENT,
                },
            ),
        ]
    return "\n\n".join(parts)


COMPARISON_FORMATS = {
    "agreement_error_bits": "{:.2f}",
    "agreement_error_sem": "{:.2f}",
    "agreement_pair_accuracy": PERCENT,
    "role_swap_bits": "{:.2f}",
    "role_swap_sem": "{:.2f}",
    "role_swap_p": "{:.2g}",
    "role_swap_pair_accuracy": PERCENT,
    "role_swap_bits_at_object": "{:.2f}",
    "normal_over_role_swap": PERCENT,
    "role_swap_over_word_salad": PERCENT,
    "meaning_index_last_layer": "{:.3f}",
    "meaning_index_max": "{:.3f}",
    "grammatical_probe_best": PERCENT,
    "plausible_probe_best": PERCENT,
}


def _one_measure_per_row(comparison: pd.DataFrame) -> pd.DataFrame:
    """Turn the model comparison on its side: one row per measure, one column per model."""
    rows = []
    for measure in comparison.columns.drop("model"):
        fmt = COMPARISON_FORMATS.get(measure, "{:.0f}")
        rows.append(
            {
                "measure": measure,
                **{
                    model: fmt.format(value)
                    for model, value in zip(comparison.model, comparison[measure], strict=True)
                },
            }
        )
    return pd.DataFrame(rows)


def write_summary(results: str | Path) -> bool:
    """Write results/summary.md from whatever tables exist. Returns False if there are none."""
    results = Path(results)
    sections = []
    if (results / "ablation" / "summary.csv").exists():
        sections.append(ablation_section(results / "ablation"))
    root = results / "syntax_semantics"
    models = model_order([p.parent.name for p in root.glob("*/probes.csv")])
    if models:
        sections.append(syntax_section(root, models))
    if not sections:
        return False
    header = (
        "# Result tables\n\n"
        "Generated from the CSV files in this folder by `gpt2dissect figures`. Do not edit by hand."
    )
    (results / "summary.md").write_text("\n\n".join([header, *sections]) + "\n")
    return True
