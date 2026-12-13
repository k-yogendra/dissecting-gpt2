"""Both studies run end to end on the tiny model, from experiments to figures and tables."""

import numpy as np
import pandas as pd

from gpt2dissect import ablation_study, syntax_semantics
from gpt2dissect.plots import draw_all
from gpt2dissect.stimuli import ITEMS
from gpt2dissect.summary import write_summary
from gpt2dissect.tasks import SCORES


def test_ablation_study(lm, task_data, tmp_path):
    out = tmp_path / "ablation"
    ablation_study.run(lm, task_data, out, n_seeds=2, log=lambda message: None)

    n_all = lm.n_layers * lm.n_heads
    single = pd.read_csv(out / "single_heads.csv")
    cumulative = pd.read_csv(out / "cumulative_heads.csv")
    assert len(single) == n_all
    assert set(cumulative.n_removed) == {0, lm.n_heads, n_all}
    # Removing nothing is the intact model
    intact = pd.read_csv(out / "intact.csv").iloc[0]
    nothing = cumulative[cumulative.n_removed == 0]
    for score in ["perplexity", *SCORES]:
        assert np.allclose(nothing[score], intact[score])
    # With every head removed, the order of removal no longer matters
    everything = cumulative[(cumulative.n_removed == n_all) & (cumulative.head_mode == "zero")]
    assert everything.perplexity.std() < 1e-6 * everything.perplexity.mean()
    assert len(pd.read_csv(out / "layers.csv")) == 3 * lm.n_layers
    assert len(pd.read_csv(out / "summary.csv")) == 10

    assert "single_heads" in draw_all(tmp_path)
    assert write_summary(tmp_path)


def test_syntax_and_semantics(tmp_path):
    from .conftest import make_lm

    root = tmp_path / "syntax_semantics"
    for name, seed in [("tiny-a", 0), ("tiny-b", 1)]:
        lm = make_lm(seed=seed)
        syntax_semantics.run(lm, root / name, items=ITEMS[:15], log=lambda message: None)

    index = pd.read_csv(root / "tiny-a" / "meaning_index.csv")
    # The two passives hold the same words, so they are equally far from A in the embeddings
    embeddings = index[(index.layer == 0) & (index.pool == "mean")]
    assert abs(embeddings["mean"].item()) < 1e-5
    probes = pd.read_csv(root / "tiny-a" / "probes.csv")
    assert set(probes.layer) == set(range(3))
    assert probes.accuracy.between(0, 1).all()

    drawn = draw_all(tmp_path)
    assert {"surprisal", "probes", "model_sizes"} <= set(drawn)
    assert write_summary(tmp_path)
    comparison = pd.read_csv(root / "model_comparison.csv")
    assert list(comparison.model) == ["tiny-a", "tiny-b"]
