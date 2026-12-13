"""Removing parts of GPT-2 with forward hooks, without touching its weights.

One GPT-2 block, with the places where the hooks sit:

    x -> LayerNorm -> attention heads -> [A] c_proj -> [B] (+) -> LayerNorm -> MLP neurons
      -> [C] c_proj -> [D] (+) -> next block

    [A] input of attn.c_proj   the outputs of all heads side by side, head_dim numbers each
    [B] output of attn.c_proj  what the attention part adds to the residual stream
    [C] input of mlp.c_proj    the activations of the MLP neurons
    [D] output of mlp          what the MLP part adds to the residual stream
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch

from .model import LM


@torch.no_grad()
def compute_head_means(lm: LM, chunks: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
    """Average output of every head over all tokens in `chunks`.

    Returns shape (n_layers, d_model). Row l holds the n_heads head outputs of layer l side by
    side, as they enter attn.c_proj.
    """
    sums = torch.zeros(lm.n_layers, lm.d_model, device=lm.device)

    def make_hook(layer: int):
        def hook(module, inputs):
            sums[layer] += inputs[0].sum(dim=(0, 1))

        return hook

    hooks = [
        lm.blocks[layer].attn.c_proj.register_forward_pre_hook(make_hook(layer))
        for layer in range(lm.n_layers)
    ]
    try:
        for i in range(0, len(chunks), batch_size):
            lm.model(chunks[i : i + batch_size].to(lm.device))
    finally:
        for h in hooks:
            h.remove()
    return sums / chunks.numel()


@contextmanager
def ablate(
    lm: LM,
    heads: Iterable[tuple[int, int]] = (),
    head_mode: str = "zero",
    head_means: torch.Tensor | None = None,
    attn_layers: Iterable[int] = (),
    mlp_layers: Iterable[int] = (),
    mlp_frac: float = 0.0,
    token_noise: float = 0.0,
    pos_noise: float = 0.0,
    no_pos: bool = False,
    seed: int = 0,
) -> Iterator[None]:
    """Temporarily remove parts of the model. Everything is restored when the block ends.

    heads        (layer, head) pairs to remove
    head_mode    "zero", or "mean" to replace a head by its average output (needs head_means)
    attn_layers  layers whose whole attention part is removed
    mlp_layers   layers whose whole MLP part is removed
    mlp_frac     fraction of MLP neurons removed in every layer, chosen at random
    token_noise  std of Gaussian noise added to the token embeddings, in units of their own std
    pos_noise    the same for the position embeddings
    no_pos       set the position embeddings to 0
    seed         fixes which neurons are removed and the noise that is added
    """
    if head_mode not in ("zero", "mean"):
        raise ValueError(f"unknown head_mode: {head_mode!r}")
    if head_mode == "mean" and head_means is None:
        raise ValueError("head_mode='mean' needs head_means (see compute_head_means)")

    torch.manual_seed(seed)
    hooks = []

    # Attention heads: overwrite the head_dim numbers that belong to each removed head
    heads_in_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        heads_in_layer.setdefault(int(layer), []).append(int(head))

    for layer, head_list in heads_in_layer.items():

        def remove_heads(module, inputs, layer=layer, head_list=head_list):
            x = inputs[0].clone()
            for h in head_list:
                cols = slice(h * lm.head_dim, (h + 1) * lm.head_dim)
                x[..., cols] = 0.0 if head_mode == "zero" else head_means[layer, cols]
            return (x,)

        hooks.append(lm.blocks[layer].attn.c_proj.register_forward_pre_hook(remove_heads))

    # Whole attention or MLP part of a layer: it adds nothing to the residual stream
    def zero_output(module, inputs, output):
        return torch.zeros_like(output)

    for layer in attn_layers:
        hooks.append(lm.blocks[layer].attn.c_proj.register_forward_hook(zero_output))
    for layer in mlp_layers:
        hooks.append(lm.blocks[layer].mlp.register_forward_hook(zero_output))

    # Random MLP neurons: multiply the neuron activations by a 0/1 mask
    if mlp_frac > 0:
        g = torch.Generator().manual_seed(seed)
        for layer in range(lm.n_layers):
            mask = torch.ones(lm.mlp_dim)
            mask[torch.randperm(lm.mlp_dim, generator=g)[: round(mlp_frac * lm.mlp_dim)]] = 0.0
            mask = mask.to(lm.device)
            hooks.append(
                lm.blocks[layer].mlp.c_proj.register_forward_pre_hook(
                    lambda module, inputs, mask=mask: (inputs[0] * mask,)
                )
            )

    # Input embeddings
    wte, wpe = lm.model.transformer.wte, lm.model.transformer.wpe
    if token_noise > 0:
        token_scale = token_noise * wte.weight.std()
        hooks.append(
            wte.register_forward_hook(
                lambda module, inputs, out: out + token_scale * torch.randn_like(out)
            )
        )
    if pos_noise > 0:
        pos_scale = pos_noise * wpe.weight.std()
        hooks.append(
            wpe.register_forward_hook(
                lambda module, inputs, out: out + pos_scale * torch.randn_like(out)
            )
        )
    if no_pos:
        hooks.append(wpe.register_forward_hook(zero_output))

    try:
        yield
    finally:
        for h in hooks:
            h.remove()
