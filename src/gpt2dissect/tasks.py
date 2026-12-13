"""The four tasks that measure what an ablated model can still do.

| Task       | Data                         | Score                                      | Chance |
|------------|------------------------------|--------------------------------------------|--------|
| next word  | WikiText-2 test set          | top-1 accuracy and perplexity              | ~0     |
| syntax     | BLiMP agreement pairs        | share of pairs, grammatical more probable  | 0.5    |
| semantics  | role-swap pairs              | share of pairs, sensible more probable     | 0.5    |
| sentiment  | SST-2 movie reviews          | accuracy of a linear probe, last layer     | 0.5    |
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .ablation import ablate
from .model import LM
from .scoring import next_word_scores, pair_accuracy, sentence_features
from .stimuli import role_swap_pairs

# Agreement paradigms from BLiMP. In each pair the two sentences differ in one word.
BLIMP_PARADIGMS = [
    "regular_plural_subject_verb_agreement_1",
    "irregular_plural_subject_verb_agreement_1",
    "distractor_agreement_relational_noun",  # another noun stands between subject and verb
    "determiner_noun_agreement_1",
    "anaphor_number_agreement",  # himself / themselves
]

ALL_TASKS = ("next_word", "syntax", "semantics", "sentiment")
SCORES = ["next_word_acc", "syntax_acc", "semantic_acc", "sentiment_acc"]
SCORE_NAMES = {
    "next_word_acc": "Next word (top-1)",
    "syntax_acc": "Syntax (BLiMP)",
    "semantic_acc": "Semantics (role swap)",
    "sentiment_acc": "Sentiment (SST-2 probe)",
}
CHANCE = {"next_word_acc": 0.0, "syntax_acc": 0.5, "semantic_acc": 0.5, "sentiment_acc": 0.5}


@dataclass
class TaskData:
    wiki_chunks: torch.Tensor  # (n_chunks, chunk_len) token ids
    syntax_good: list[str]
    syntax_bad: list[str]
    syntax_paradigm: list[str]
    semantic_good: list[str]
    semantic_bad: list[str]
    sst_train_text: list[str]
    sst_train_y: np.ndarray
    sst_test_text: list[str]
    sst_test_y: np.ndarray


def load_task_data(
    lm: LM,
    seed: int = 0,
    n_wiki_chunks: int = 64,
    chunk_len: int = 128,
    n_blimp_per_paradigm: int = 100,
    n_sst_train: int = 2000,
) -> TaskData:
    """Download (on first use) and prepare the data of the four tasks."""
    import datasets
    from datasets import load_dataset

    datasets.disable_progress_bars()

    # Next word: chunks spread evenly over the WikiText-2 test set
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = lm.tok("".join(wiki["text"]), return_tensors="pt", verbose=False).input_ids[0]
    starts = np.linspace(0, len(ids) - chunk_len, n_wiki_chunks).astype(int)
    wiki_chunks = torch.stack([ids[s : s + chunk_len] for s in starts])

    # Syntax: the first pairs of each BLiMP agreement paradigm
    syntax_good, syntax_bad, syntax_paradigm = [], [], []
    for name in BLIMP_PARADIGMS:
        pairs = load_dataset("nyu-mll/blimp", name, split="train")
        pairs = pairs.select(range(n_blimp_per_paradigm))
        syntax_good += pairs["sentence_good"]
        syntax_bad += pairs["sentence_bad"]
        syntax_paradigm += [name] * n_blimp_per_paradigm

    semantic_good, semantic_bad = role_swap_pairs()

    # Sentiment: a random sample of training sentences with at least 5 words (the training set
    # also holds short phrases), tested on the full validation set
    sst = load_dataset("stanfordnlp/sst2")
    train = [x for x in sst["train"] if len(x["sentence"].split()) >= 5]
    train = random.Random(seed).sample(train, n_sst_train)

    return TaskData(
        wiki_chunks=wiki_chunks,
        syntax_good=syntax_good,
        syntax_bad=syntax_bad,
        syntax_paradigm=syntax_paradigm,
        semantic_good=semantic_good,
        semantic_bad=semantic_bad,
        sst_train_text=[x["sentence"] for x in train],
        sst_train_y=np.array([x["label"] for x in train]),
        sst_test_text=list(sst["validation"]["sentence"]),
        sst_test_y=np.array(sst["validation"]["label"]),
    )


def sentiment_accuracy(lm: LM, data: TaskData, layer: int = -1) -> float:
    """Test accuracy of a logistic-regression probe trained on mean-pooled hidden states.

    GPT-2 small is close to chance when prompted for sentiment, so a probe is used. It is trained
    again on every call, so under an ablation it measures how much sentiment information is
    still present in that layer. layer=0 is the input embedding.
    """

    def features(text):
        return sentence_features(lm, text, pool="mean", layer=layer, bos=False, batch_size=100)

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    probe.fit(features(data.sst_train_text), data.sst_train_y)
    return float(probe.score(features(data.sst_test_text), data.sst_test_y))


def evaluate(lm: LM, data: TaskData, tasks=ALL_TASKS, **ablation) -> dict[str, float]:
    """Score the model on the chosen tasks while the parts named in `ablation` are removed.

    The keyword arguments are those of `ablation.ablate`.
    """
    scores: dict[str, float] = {}
    with ablate(lm, **ablation):
        if "next_word" in tasks:
            scores.update(next_word_scores(lm, data.wiki_chunks))
        if "syntax" in tasks:
            scores["syntax_acc"] = pair_accuracy(lm, data.syntax_good, data.syntax_bad)
        if "semantics" in tasks:
            scores["semantic_acc"] = pair_accuracy(lm, data.semantic_good, data.semantic_bad)
        if "sentiment" in tasks:
            scores["sentiment_acc"] = sentiment_accuracy(lm, data)
    return scores
