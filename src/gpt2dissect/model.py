"""Loading GPT-2 and the few facts about its shape that the experiments need."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

MODELS = {
    "gpt2": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
    "gpt2-large": "openai-community/gpt2-large",
}


def model_order(names) -> list[str]:
    """Known model sizes from small to large, then any others by name."""
    known = [m for m in MODELS if m in names]
    return known + sorted(set(names) - set(known))


@dataclass
class LM:
    """A GPT-2 model with its tokenizer and the device it runs on."""

    name: str
    model: nn.Module
    tok: object
    device: str

    @property
    def blocks(self) -> nn.ModuleList:
        return self.model.transformer.h

    @property
    def n_layers(self) -> int:
        return self.model.config.n_layer

    @property
    def n_heads(self) -> int:
        return self.model.config.n_head

    @property
    def d_model(self) -> int:
        return self.model.config.n_embd

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def mlp_dim(self) -> int:
        return self.model.config.n_inner or 4 * self.d_model


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_lm(name: str = "gpt2", device: str | None = None) -> LM:
    """Load a pretrained GPT-2 by short name (see MODELS) or by Hugging Face id."""
    import transformers
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()

    device = device or pick_device()
    repo = MODELS.get(name, name)
    tok = GPT2TokenizerFast.from_pretrained(repo)
    tok.pad_token = tok.eos_token  # GPT-2 has no padding token, so reuse <|endoftext|>
    model = GPT2LMHeadModel.from_pretrained(repo).to(device).eval()
    return LM(name=name, model=model, tok=tok, device=device)
