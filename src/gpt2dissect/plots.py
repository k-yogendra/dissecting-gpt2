"""Draws every figure from the CSV tables in the results folder. No model is needed."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm  # noqa: E402

from .model import model_order  # noqa: E402
from .syntax_semantics import COMPARISONS, POSITIONS  # noqa: E402
from .tasks import CHANCE, SCORE_NAMES, SCORES  # noqa: E402

# Colours. The four categorical hues stay apart for readers with colour-vision deficiency.
BLUE, YELLOW, AQUA, RED = "#257de0", "#f2a600", "#00b894", "#ec4647"
GRAY, INK, MUTED = "#9c9c9c", "#191919", "#666666"
BLUE_RAMP = ["#84b9f3", "#257de0", "#0e3d7e"]  # light to dark, for ordered groups
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#84b9f3", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", [BLUE, "#efefef", RED])

TASK_COLOR = {
    "next_word_acc": AQUA,
    "syntax_acc": BLUE,
    "semantic_acc": RED,
    "sentiment_acc": YELLOW,
}
TASK_MARKER = {"next_word_acc": "o", "syntax_acc": "s", "semantic_acc": "^", "sentiment_acc": "D"}

STYLE = {
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#c8c8c8",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#ececec",
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "lines.linewidth": 2,
    "lines.markersize": 4.5,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
}


def _save(fig, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)


def _grid(sharey: bool = False):
    """A 2 x 2 grid of panels, one per task, returned as a flat list."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharey=sharey)
    return fig, list(axes.ravel())


def _reference_line(ax, y: float, label: str | None = None) -> None:
    ax.axhline(y, color=MUTED, ls=":", lw=1, label=label, zorder=1)


# ---------------------------------------------------------------------------------------------
# Ablation study
# ---------------------------------------------------------------------------------------------


def single_heads(tables: Path, figures: Path) -> None:
    single = pd.read_csv(tables / "single_heads.csv")
    panels = [
        ("loss_increase", "Rise in next-word loss (nats)"),
        ("syntax_drop", "Drop in syntax accuracy"),
        ("semantic_drop", "Drop in semantics accuracy"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (col, title) in zip(axes, panels, strict=True):
        grid = single.pivot(index="layer", columns="head", values=col)
        if col == "loss_increase":
            # log colour scale, because a few heads matter about 100 times more than the rest
            norm = LogNorm(vmin=1e-3, vmax=grid.to_numpy().max())
            im = ax.imshow(grid.clip(lower=1e-3), cmap=SEQUENTIAL, norm=norm)
        else:
            limit = np.abs(grid.to_numpy()).max() or 1.0
            im = ax.imshow(grid, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit))
        ax.set_title(title)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(grid.shape[1]))
        ax.set_yticks(range(grid.shape[0]))
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        fig.colorbar(im, ax=ax, shrink=0.85).outline.set_visible(False)
    fig.tight_layout()
    _save(fig, figures, "single_heads")


CURVES = [
    ("least important first", "zero", AQUA, "-", "o", "least important first"),
    ("most important first", "zero", RED, "-", "^", "most important first"),
    ("random", "zero", BLUE, "-", "s", "random order"),
    ("random", "mean", BLUE, "--", "s", "random order, mean ablation"),
]


def cumulative_heads(tables: Path, figures: Path) -> None:
    cumulative = pd.read_csv(tables / "cumulative_heads.csv")
    intact = pd.read_csv(tables / "intact.csv").iloc[0]
    n_all = cumulative.n_removed.max()
    fig, axes = _grid()
    for ax, score in zip(axes, SCORES, strict=True):
        for order, mode, color, style, marker, label in CURVES:
            d = cumulative[(cumulative.order == order) & (cumulative.head_mode == mode)]
            mean = d.groupby("n_removed")[score].mean()
            ax.plot(mean.index, mean, style, color=color, marker=marker, label=label)
            if order == "random":  # shaded band = spread over the random seeds
                std = d.groupby("n_removed")[score].std()
                ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.12, lw=0)
        _reference_line(ax, CHANCE[score], "chance")
        ax.set_title(SCORE_NAMES[score])
        ax.set_xlabel(f"attention heads removed (of {n_all})")
    for ax in axes[::2]:
        ax.set_ylabel("score")
    axes[0].legend(loc="upper right")
    floor = intact.sentiment_acc_embeddings_only
    axes[3].axhline(floor, color=MUTED, ls="--", lw=1)
    axes[3].annotate(
        "probe on input embeddings only",
        (n_all, floor),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        color=MUTED,
    )
    fig.tight_layout()
    _save(fig, figures, "cumulative_heads")


PART_COLOR = {"attention": BLUE, "MLP": YELLOW, "whole block": GRAY}


def layers(tables: Path, figures: Path) -> None:
    table = pd.read_csv(tables / "layers.csv")
    n_layers = table.layer.max() + 1
    width = 0.26
    fig, axes = _grid(sharey=True)
    for ax, score in zip(axes, SCORES, strict=True):
        for j, (part, color) in enumerate(PART_COLOR.items()):
            d = table[table.part == part]
            ax.bar(
                d.layer + (j - 1) * width, d[score + "_norm"], width - 0.03, color=color, label=part
            )
        ax.axhline(1, color=MUTED, ls=":", lw=1, zorder=1)
        ax.axhline(0, color="#c8c8c8", lw=1, zorder=1)
        ax.set_title(SCORE_NAMES[score])
        ax.set_xlabel("layer removed")
        ax.set_xticks(range(n_layers))
        ax.grid(axis="x", visible=False)
    for ax in axes[::2]:
        ax.set_ylabel("normalized score (1 = intact, 0 = chance)")
    axes[0].set_ylim(top=1.35)  # room above the bars for the legend
    axes[0].legend(loc="upper center", ncol=3)
    fig.tight_layout()
    _save(fig, figures, "layers")


def heads_vs_mlp(tables: Path, figures: Path) -> None:
    cumulative = pd.read_csv(tables / "cumulative_heads.csv")
    heads = cumulative[(cumulative.order == "random") & (cumulative.head_mode == "zero")].copy()
    heads["fraction"] = heads.n_removed / heads.n_removed.max()
    neurons = pd.read_csv(tables / "mlp_neurons.csv")
    fig, axes = _grid(sharey=True)
    for ax, score in zip(axes, SCORES, strict=True):
        for d, label, color, marker in [
            (heads, "attention heads", BLUE, "o"),
            (neurons, "MLP neurons", YELLOW, "s"),
        ]:
            g = d.groupby("fraction")[score + "_norm"]
            mean, std = g.mean(), g.std()
            ax.plot(mean.index, mean, color=color, marker=marker, label=label)
            ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.15, lw=0)
        _reference_line(ax, 0.5)
        ax.axhline(0, color="#c8c8c8", lw=1, zorder=1)
        ax.set_title(SCORE_NAMES[score])
        ax.set_xlabel("fraction removed at random")
    for ax in axes[::2]:
        ax.set_ylabel("normalized score (1 = intact, 0 = chance)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    _save(fig, figures, "heads_vs_mlp")


def embeddings(tables: Path, figures: Path) -> None:
    table = pd.read_csv(tables / "embeddings.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind in zip(axes, ["token noise", "position noise"], strict=True):
        by_level = table[table.input == kind].groupby("noise")
        x = range(by_level.ngroups + 1)
        for score in SCORES:
            g = by_level[score + "_norm"]
            mean = np.array([1.0, *g.mean()])  # noise 0 = intact model = 1
            std = np.array([0.0, *g.std().fillna(0)])
            ax.plot(
                x,
                mean,
                color=TASK_COLOR[score],
                marker=TASK_MARKER[score],
                label=SCORE_NAMES[score],
            )
            ax.fill_between(x, mean - std, mean + std, color=TASK_COLOR[score], alpha=0.12, lw=0)
        _reference_line(ax, 0.5)
        ax.axhline(0, color="#c8c8c8", lw=1, zorder=1)
        ax.set_xticks(x, ["0", *[f"{v:g}" for v in by_level.groups]])
        ax.set_title(f"Gaussian noise on the {kind.split()[0]} embeddings")
        ax.set_xlabel("noise level (in units of the embedding std)")
    axes[0].set_ylabel("normalized score (1 = intact, 0 = chance)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    _save(fig, figures, "embeddings")


# ---------------------------------------------------------------------------------------------
# Syntax and semantics
# ---------------------------------------------------------------------------------------------


def surprisal(tables: Path, figures: Path) -> None:
    agreement = pd.read_csv(tables / "verb_surprisal.csv")
    per_item = pd.read_csv(tables / "verb_effects_per_item.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    x = np.arange(2)
    for j, (grammatical, color, label) in enumerate(
        [(True, GRAY, "grammatical"), (False, BLUE, "agreement error")]
    ):
        d = agreement[agreement.grammatical == grammatical]
        means = [d[d.plausible == p].groupby("item").verb_surprisal.mean() for p in [True, False]]
        ax.bar(
            x + (j - 0.5) * 0.36,
            [m.mean() for m in means],
            0.33,
            yerr=[m.sem() for m in means],
            color=color,
            ecolor=INK,
            capsize=3,
            label=label,
        )
    ax.set_xticks(x, ["makes sense\n(The chef cooks…)", "nonsense\n(The meal cooks…)"])
    ax.set_ylabel("surprisal of the verb (bits)")
    ax.set_title("Verb surprisal (mean ± SEM over items)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.15)  # room above the bars for the legend
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2)

    ax = axes[1]
    rng = np.random.default_rng(0)
    for k, (col, color, label) in enumerate(
        [
            ("agreement error", BLUE, "agreement error\n(syntax)"),
            ("role swap", RED, "role swap\n(semantics)"),
        ]
    ):
        values = per_item[col]
        jitter = rng.uniform(-0.16, 0.16, len(values))
        ax.scatter(k + jitter, values, s=16, color=color, alpha=0.55, lw=0, label=label)
        ax.hlines(values.mean(), k - 0.28, k + 0.28, color=INK, lw=2, zorder=3)
    ax.axhline(0, color=MUTED, ls=":", lw=1, zorder=1)
    ax.set_xticks([0, 1], ["agreement error\n(syntax)", "role swap\n(semantics)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("extra surprisal at the verb (bits)")
    ax.set_title("Cost of each error at the verb (one dot per item, bar = mean)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, figures, "surprisal")


def word_by_word(tables: Path, figures: Path) -> None:
    table = pd.read_csv(tables / "word_by_word.csv").set_index("position").loc[POSITIONS]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(POSITIONS))
    for j, (col, color, label) in enumerate(
        [("normal", GRAY, "normal"), ("role_swap", RED, "role swap")]
    ):
        ax.bar(
            x + (j - 0.5) * 0.36,
            table[col],
            0.33,
            yerr=table[col + "_sem"],
            color=color,
            ecolor=INK,
            capsize=3,
            label=label,
        )
    ax.set_xticks(x, ["subject\n(chef / meal)", "verb\n(cooks)", "the", "object\n(meal / chef)"])
    ax.set_ylabel("surprisal (bits)")
    ax.set_title("The chef cooks the meal.  /  The meal cooks the chef.")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, figures, "word_by_word")


COMPARISON_STYLE = dict(
    zip(COMPARISONS, [(RED, "^"), (AQUA, "o"), (YELLOW, "s"), (GRAY, "D")], strict=True)
)


def similarity(tables: Path, figures: Path) -> None:
    curves = pd.read_csv(tables / "similarity.csv")
    index = pd.read_csv(tables / "meaning_index.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))

    ax = axes[0]
    for name, (color, marker) in COMPARISON_STYLE.items():
        d = curves[curves.comparison == name]
        ax.plot(d.layer, d["mean"], color=color, marker=marker, label=name)
        ax.fill_between(
            d.layer, d["mean"] - d["sem"], d["mean"] + d["sem"], color=color, alpha=0.2, lw=0
        )
    ax.set_xlabel("layer (0 = input embeddings)")
    ax.set_ylabel("cosine similarity (standardized)")
    ax.set_title("Similarity to the normal sentence A")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.3))

    ax = axes[1]
    for pool, label, color, marker in [
        ("mean", "mean over tokens", BLUE, "o"),
        ("last", "last token", YELLOW, "s"),
    ]:
        d = index[index.pool == pool]
        ax.plot(d.layer, d["mean"], color=color, marker=marker, label=label)
        ax.fill_between(
            d.layer, d["mean"] - d["sem"], d["mean"] + d["sem"], color=color, alpha=0.2, lw=0
        )
    ax.axhline(0, color=MUTED, ls=":", lw=1, zorder=1)
    ax.legend(title="sentence vector", title_fontsize=8.5, loc="lower left")
    ax.set_xlabel("layer (0 = input embeddings)")
    ax.set_ylabel("sim(A, P) − sim(A, SP)")
    ax.set_title("Meaning index (above 0 = grouped by meaning)")
    fig.tight_layout()
    _save(fig, figures, "similarity")


TABLES_PER_MODEL = ["verb_effects", "word_by_word", "probes", "meaning_index"]
PROBE_STYLE = {
    "grammatical": (BLUE, "s", "is it grammatical? (syntax)"),
    "plausible": (RED, "^", "does it make sense? (semantics)"),
}


def probes(tables: Path, figures: Path) -> None:
    table = pd.read_csv(tables / "probes.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for target, (color, marker, label) in PROBE_STYLE.items():
        d = table[table.target == target]
        ax.plot(d.layer, d.accuracy, color=color, marker=marker, label=label)
        ax.fill_between(
            d.layer, d.accuracy - d["std"], d.accuracy + d["std"], color=color, alpha=0.15, lw=0
        )
    _reference_line(ax, 0.5, "chance")
    ax.set_xlabel("layer (0 = input embeddings)")
    ax.set_ylabel("probe accuracy on unseen items")
    ax.set_ylim(0.3, 1.02)
    ax.set_title("Where can grammar and meaning be read out?")
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, figures, "probes")


def model_sizes(root: Path, figures: Path, models: list[str]) -> None:
    """The syntax and semantics results for several model sizes side by side."""
    colors = dict(zip(models, BLUE_RAMP, strict=False))
    markers = dict(zip(models, ["o", "s", "^"], strict=False))
    width = 0.8 / len(models)
    offsets = {name: (j - (len(models) - 1) / 2) * width for j, name in enumerate(models)}
    tables = {
        name: {t: pd.read_csv(root / name / f"{t}.csv") for t in TABLES_PER_MODEL}
        for name in models
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    errors = ["agreement error", "role swap"]
    error_labels = ["agreement error\n(syntax)", "role swap\n(semantics)"]

    def bars(ax, name, x, heights, yerr=None):
        ax.bar(
            np.arange(len(x)) + offsets[name],
            heights,
            width - 0.03,
            yerr=yerr,
            color=colors[name],
            ecolor=INK,
            capsize=3,
            label=name,
        )
        ax.set_xticks(range(len(x)), x)
        ax.grid(axis="x", visible=False)

    for name in models:
        effects = tables[name]["verb_effects"].set_index("effect").loc[errors]
        bars(axes[0, 0], name, error_labels, effects["mean"], effects["sem"])
        bars(axes[0, 1], name, error_labels, effects["pair_accuracy"])
        words = tables[name]["word_by_word"].set_index("position").loc[POSITIONS]
        bars(axes[0, 2], name, POSITIONS, words.difference, words.difference_sem)

    ax = axes[0, 0]
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    ax.set_ylabel("extra surprisal at the verb (bits)")
    ax.set_title("Cost of each error at the verb (mean ± SEM)")
    ax.legend(loc="upper right")

    ax = axes[0, 1]
    _reference_line(ax, 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of minimal pairs")
    ax.set_title("Pairs in which the error raises verb surprisal")

    ax = axes[0, 2]
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    ax.set_ylabel("role swap − normal (bits)")
    ax.set_title("Where the role swap costs probability")

    # Per-layer curves against relative depth, so that models of different depth share one axis
    depth_label = "relative depth (0 = input embeddings, 1 = last layer)"
    for ax, target, title in [
        (axes[1, 0], "grammatical", "Probe: is it grammatical?"),
        (axes[1, 1], "plausible", "Probe: does it make sense?"),
    ]:
        for name in models:
            d = tables[name]["probes"]
            d = d[d.target == target]
            ax.plot(
                d.layer / d.layer.max(),
                d.accuracy,
                color=colors[name],
                marker=markers[name],
                markersize=3,
                lw=1.6,
            )
        _reference_line(ax, 0.5)
        ax.set_ylim(0.45, 1.02)
        ax.set_xlabel(depth_label)
        ax.set_ylabel("probe accuracy on unseen items")
        ax.set_title(title)

    ax = axes[1, 2]
    for name in models:
        d = tables[name]["meaning_index"]
        d = d[d.pool == "mean"]
        x = d.layer / d.layer.max()
        ax.plot(x, d["mean"], color=colors[name], marker=markers[name], markersize=3, lw=1.6)
        ax.fill_between(
            x, d["mean"] - d["sem"], d["mean"] + d["sem"], color=colors[name], alpha=0.15, lw=0
        )
    ax.axhline(0, color=MUTED, ls=":", lw=1, zorder=1)
    ax.set_xlabel(depth_label)
    ax.set_ylabel("sim(A, P) − sim(A, SP)")
    ax.set_title("Meaning index (above 0 = grouped by meaning)")
    fig.tight_layout()
    _save(fig, figures, "model_sizes")


def draw_all(results: str | Path, models: list[str] | None = None) -> list[str]:
    """Draw every figure whose tables exist. Returns the names of the figures drawn."""
    results = Path(results)
    figures = results / "figures"
    drawn = []
    with plt.rc_context(STYLE):
        ablation = results / "ablation"
        if (ablation / "summary.csv").exists():
            for fn in [
                single_heads,
                cumulative_heads,
                layers,
                heads_vs_mlp,
                embeddings,
            ]:
                fn(ablation, figures)
                drawn.append(fn.__name__)
        root = results / "syntax_semantics"
        names = models or [p.parent.name for p in root.glob("*/probes.csv")]
        found = [m for m in model_order(names) if (root / m / "probes.csv").exists()]
        if found:
            main = "gpt2" if "gpt2" in found else found[0]
            for fn in [surprisal, word_by_word, similarity, probes]:
                fn(root / main, figures)
                drawn.append(fn.__name__)
        if len(found) > 1:
            model_sizes(root, figures, found)
            drawn.append("model_sizes")
    return drawn
