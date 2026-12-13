"""A tiny random GPT-2 with a word-level tokenizer, so the tests need no download and no GPU."""

import re

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from gpt2dissect.model import LM
from gpt2dissect.stimuli import ITEMS, agreement_set, four_ways_set, role_swap_pairs
from gpt2dissect.tasks import TaskData

EOS = "<|endoftext|>"


def all_test_sentences() -> list[str]:
    four_ways = four_ways_set()
    good, bad = role_swap_pairs()
    sentences = list(agreement_set().sentence) + good + bad
    for col in ["A", "P", "S", "SP", "salad"]:
        sentences += list(four_ways[col])
    return sentences


def make_tokenizer() -> PreTrainedTokenizerFast:
    words = sorted({w for s in all_test_sentences() for w in re.findall(r"\w+|[^\w\s]", s)})
    vocab = {word: i for i, word in enumerate([EOS, "<unk>", *words])}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token=EOS, eos_token=EOS, pad_token=EOS, unk_token="<unk>"
    )


def make_lm(n_layer: int = 2, n_head: int = 2, seed: int = 0) -> LM:
    torch.manual_seed(seed)
    tok = make_tokenizer()
    config = GPT2Config(
        vocab_size=len(tok), n_positions=32, n_embd=16, n_layer=n_layer, n_head=n_head
    )
    return LM(name="tiny", model=GPT2LMHeadModel(config).eval(), tok=tok, device="cpu")


@pytest.fixture
def lm() -> LM:
    return make_lm()


@pytest.fixture
def chunks(lm) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randint(0, len(lm.tok), (6, 12), generator=generator)


@pytest.fixture
def task_data(chunks) -> TaskData:
    """Small stand-ins for the four tasks, built from the project's own sentences."""
    agreement = agreement_set(ITEMS[:10])
    grammatical = agreement[agreement.grammatical].sentence.tolist()
    ungrammatical = agreement[~agreement.grammatical].sentence.tolist()
    sensible, nonsense = role_swap_pairs()
    labelled = agreement.sample(frac=1, random_state=0)
    half = len(labelled) // 2
    return TaskData(
        wiki_chunks=chunks,
        syntax_good=grammatical,
        syntax_bad=ungrammatical,
        syntax_paradigm=["agreement"] * len(grammatical),
        semantic_good=sensible[:20],
        semantic_bad=nonsense[:20],
        sst_train_text=labelled.sentence[:half].tolist(),
        sst_train_y=np.array(labelled.plausible[:half], dtype=int),
        sst_test_text=labelled.sentence[half:].tolist(),
        sst_test_y=np.array(labelled.plausible[half:], dtype=int),
    )
