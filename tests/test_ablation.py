"""The hooks remove exactly the part they name, and leave nothing behind."""

import pytest
import torch

from gpt2dissect.ablation import ablate, compute_head_means

from .conftest import make_lm


def logits(lm, x):
    with torch.no_grad():
        return lm.model(x).logits


def capture_input(module):
    """Record what enters a module. Returns the list the inputs are appended to, and the hook."""
    seen = []
    return seen, module.register_forward_pre_hook(lambda m, inputs: seen.append(inputs[0].clone()))


def test_model_is_restored_after_the_block(lm, chunks):
    before = logits(lm, chunks)
    with ablate(lm, heads=[(0, 1)], mlp_layers=[1], mlp_frac=0.5, token_noise=1.0, no_pos=True):
        during = logits(lm, chunks)
    assert not torch.allclose(before, during)
    assert torch.equal(before, logits(lm, chunks))


def test_model_is_restored_after_an_error(lm, chunks):
    before = logits(lm, chunks)
    with pytest.raises(RuntimeError), ablate(lm, attn_layers=[0], pos_noise=2.0):
        raise RuntimeError
    assert torch.equal(before, logits(lm, chunks))


def test_zeroing_a_head_touches_only_that_head(lm, chunks):
    c_proj = lm.blocks[1].attn.c_proj
    clean, hook = capture_input(c_proj)
    logits(lm, chunks)
    hook.remove()

    with ablate(lm, heads=[(1, 0)]):
        ablated, hook = capture_input(c_proj)  # registered after the ablation hook, so it sees it
        logits(lm, chunks)
        hook.remove()

    head_0, head_1 = slice(0, lm.head_dim), slice(lm.head_dim, 2 * lm.head_dim)
    assert torch.all(ablated[0][..., head_0] == 0)
    assert torch.equal(ablated[0][..., head_1], clean[0][..., head_1])


def test_head_means_are_the_average_head_output(lm, chunks):
    means = compute_head_means(lm, chunks, batch_size=4)
    for layer in range(lm.n_layers):
        seen, hook = capture_input(lm.blocks[layer].attn.c_proj)
        logits(lm, chunks)
        hook.remove()
        assert torch.allclose(means[layer], seen[0].mean(dim=(0, 1)), atol=1e-5)


def test_mean_ablation_writes_the_head_mean(lm, chunks):
    means = compute_head_means(lm, chunks)
    with ablate(lm, heads=[(0, 1)], head_mode="mean", head_means=means):
        seen, hook = capture_input(lm.blocks[0].attn.c_proj)
        logits(lm, chunks)
        hook.remove()
    cols = slice(lm.head_dim, 2 * lm.head_dim)
    assert torch.allclose(seen[0][..., cols], means[0, cols].expand_as(seen[0][..., cols]))


def test_mean_ablation_needs_the_means(lm):
    with pytest.raises(ValueError), ablate(lm, heads=[(0, 0)], head_mode="mean"):
        pass


def test_a_removed_block_passes_the_residual_stream_on_unchanged(lm, chunks):
    with ablate(lm, attn_layers=[0], mlp_layers=[0]), torch.no_grad():
        states = lm.model.transformer(chunks, output_hidden_states=True).hidden_states
    assert torch.equal(states[0], states[1])


@pytest.mark.parametrize("frac", [0.0, 0.25, 1.0])
def test_mlp_fraction_removes_that_many_neurons(lm, chunks, frac):
    def removed_neurons(seed):
        with ablate(lm, mlp_frac=frac, seed=seed):
            seen, hook = capture_input(lm.blocks[0].mlp.c_proj)
            logits(lm, chunks)
            hook.remove()
        return (seen[0] == 0).all(dim=(0, 1))

    first = removed_neurons(seed=0)
    assert first.sum() == round(frac * lm.mlp_dim)
    assert torch.equal(first, removed_neurons(seed=0))
    if 0 < frac < 1:
        assert not torch.equal(first, removed_neurons(seed=1))


def test_noise_is_reproducible_for_a_seed(lm, chunks):
    def run(seed):
        with ablate(lm, token_noise=1.0, pos_noise=1.0, seed=seed):
            return logits(lm, chunks)

    assert torch.equal(run(0), run(0))
    assert not torch.equal(run(0), run(1))


def test_without_positions_one_layer_cannot_see_word_order(chunks):
    """With one layer and no positions, the prediction after the last token depends on which
    tokens came before it, not on their order."""
    lm = make_lm(n_layer=1)
    shuffled = chunks.clone()
    shuffled[:, :-1] = chunks[:, :-1].flip(1)

    assert not torch.allclose(logits(lm, chunks)[:, -1], logits(lm, shuffled)[:, -1], atol=1e-4)
    with ablate(lm, no_pos=True):
        assert torch.allclose(logits(lm, chunks)[:, -1], logits(lm, shuffled)[:, -1], atol=1e-4)
