# Dissecting GPT-2

[![CI](https://github.com/k-yogendra/dissecting-gpt2/actions/workflows/ci.yml/badge.svg)](https://github.com/k-yogendra/dissecting-gpt2/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Two studies that look inside GPT-2 with forward hooks, without changing a weight.

- An ablation study. Attention heads, MLPs, whole layers and input embeddings of GPT-2 small are
  removed, and four tasks show what breaks and when.
- A syntax and semantics study. Surprisal, sentence similarity and linear probes show how GPT-2
  small, medium and large treat a grammatical error and a sentence that is grammatical but makes
  no sense.

The full write-up is in [docs/report.md](docs/report.md).

## Findings

- GPT-2 small is redundant in the middle and fragile at the input. Half of its 144 heads can be
  removed with syntax accuracy still at 84.6 %, and any single block from 1 to 10 can go. Without
  the position embeddings or the MLP of layer 0, perplexity goes from 57.8 to more than 3,000.
- How a part is removed changes the answer. Zeroing head 0.0 raises perplexity to 495. Replacing
  it by its average output leaves it at 57.4.
- Agreement and next-word prediction break long before the model stops telling "The chef cooked
  the meal" from "The meal cooked the chef".
- An agreement error costs about 3 bits of surprisal at the verb in every model size. A role swap
  costs nothing at the verb, 2 bits at the next word and 9 bits at the object.
- Grammaticality is easiest to read from the middle layers, with 89 % probe accuracy in GPT-2
  small and 96 % in GPT-2 large.
- In every layer of every model size, sentence vectors follow the order of the nouns more than
  the meaning of the sentence.

## What breaks GPT-2 small

Four tasks are scored while parts of the model are removed. Syntax uses agreement pairs from
BLiMP, semantics uses 80 role-swap pairs written for this study, and sentiment uses a linear probe
on SST-2.

| Condition | Perplexity | Next word | Syntax | Semantics | Sentiment |
|---|---:|---:|---:|---:|---:|
| Intact model | 57.8 | 30.6 % | 95.0 % | 100.0 % | 75.9 % |
| 12 most important heads removed | 101.2 | 24.4 % | 93.8 % | 97.5 % | 75.1 % |
| 72 least important heads removed | 134.8 | 23.2 % | 84.6 % | 95.0 % | 73.3 % |
| 72 random heads removed | 916.6 | 11.2 % | 72.5 % | 86.8 % | 69.7 % |
| All 144 heads removed | 1,632.2 | 8.2 % | 59.0 % | 48.8 % | 68.7 % |
| Attention of layer 0 removed | 711.7 | 10.2 % | 64.8 % | 73.8 % | 69.0 % |
| MLP of layer 0 removed | 3,452.0 | 5.0 % | 58.2 % | 58.8 % | 66.4 % |
| 50 % of MLP neurons removed | 2,280.2 | 5.3 % | 59.2 % | 66.5 % | 68.5 % |
| Position embeddings removed | 6,301.6 | 3.6 % | 51.2 % | 32.5 % | 60.1 % |

Chance is 50 % for syntax, semantics and sentiment. Rows with random removal are means over five
seeds.

![Scores as attention heads are removed in three orders](results/figures/cumulative_heads.png)

Heads are removed 12 at a time. With the least important heads first, syntax is still at
84.6 % with half of the heads gone. The dashed line replaces heads by their average output instead
of zero, and next-word prediction then degrades far more slowly.

## Grammar and meaning

Every sentence is built from 65 items such as chef, cook, meal. All comparisons keep the words the
same, so word frequency cannot explain a difference.

| Sentence | Grammatical | Makes sense |
|---|---|---|
| The chef cooks the meal. | yes | yes |
| The chefs cooks the meal. | no | yes |
| The meal cooks the chef. | yes | no |
| The meal is cooked by the chef. | yes | yes |
| The chef is cooked by the meal. | yes | no |

| Measure | GPT-2 small | GPT-2 medium | GPT-2 large |
|---|---:|---:|---:|
| Agreement error at the verb (bits) | 2.95 | 3.21 | 3.19 |
| Role swap at the verb (bits) | −0.81 | −0.58 | −0.53 |
| Role swap at the object (bits) | 9.02 | 8.30 | 8.99 |
| Normal sentence more probable than its role swap | 98.5 % | 98.5 % | 100.0 % |
| Best grammaticality probe | 89.0 % | 92.3 % | 96.2 % |
| Best plausibility probe | 99.2 % | 99.2 % | 99.6 % |
| Meaning index in the last layer | −0.134 | −0.132 | −0.146 |

The meaning index compares the normal sentence with two passives that hold the same words. One
means the same, and the other keeps the noun order. A negative index means the hidden states
group sentences by noun order.

![Surprisal, probes and meaning index for three model sizes](results/figures/model_sizes.png)

A larger model reads grammar better. It does not start to penalise the role swap at the verb.

All numbers come from the CSV files in [results/](results). The tables in
[results/summary.md](results/summary.md) and every figure are generated from those files.

## How a part is removed

```text
x ─► LayerNorm ─► attention heads ─[A]─► c_proj ─[B]─(+)─► LayerNorm ─► MLP neurons ─[C]─► c_proj ─[D]─(+)─►
└───────────────────── residual ─────────────────────┘ └──────────────────── residual ───────────────────┘
```

| Part removed | Hook | What the hook does |
|---|---|---|
| One attention head | A | Sets that head's 64 numbers to 0, or to their average |
| The attention of a layer | B | Sets its output to 0, so only the residual passes |
| The MLP of a layer | D | Sets its output to 0 |
| A share of the MLP neurons | C | Sets a random share of the activations to 0 |
| Token or position embeddings | at the input | Adds Gaussian noise, or sets the positions to 0 |

All of this is one context manager, `ablate`, that takes its hooks off again when the block ends.

## Quick start

The project uses [uv](https://docs.astral.sh/uv/). Models and datasets are downloaded from
Hugging Face on the first run.

```bash
git clone https://github.com/k-yogendra/dissecting-gpt2.git
cd dissecting-gpt2
uv sync
```

Run the tests. They use a tiny random GPT-2 and need no download and no GPU.

```bash
uv run pytest
```

Run the ablation study on GPT-2 small. It takes about 35 minutes on an Apple-silicon laptop.

```bash
uv run gpt2dissect ablation
```

Run the syntax and semantics study on all three model sizes. It takes a few minutes.

```bash
uv run gpt2dissect syntax
```

Run it on GPT-2 small only, in about a minute.

```bash
uv run gpt2dissect syntax --models gpt2 --out results_quick
```

Redraw the figures and tables from the saved results without loading a model.

```bash
uv run gpt2dissect figures
```

With pip instead of uv, `pip install -e .` installs the same `gpt2dissect` command.

## Use it as a library

```python
from gpt2dissect.ablation import ablate
from gpt2dissect.model import load_lm
from gpt2dissect.scoring import sentence_logprob, surprisal_bits

lm = load_lm("gpt2")

# How surprising is the verb after a matching and after a non-matching subject?
print(surprisal_bits(lm, ["The chef", "The chefs"], ["cooks", "cooks"]))

# Score a sentence with head 7 of layer 0 and the MLP of layer 3 removed
with ablate(lm, heads=[(0, 7)], mlp_layers=[3]):
    print(sentence_logprob(lm, ["The chef cooks the meal."]))
```

## Layout

```text
src/gpt2dissect/
  model.py             loads GPT-2 and picks the device
  scoring.py           sentence probability, surprisal, sentence vectors, next-word scores
  ablation.py          the hooks that remove heads, layers, neurons and embeddings
  tasks.py             the four tasks of the ablation study
  ablation_study.py    the five ablation experiments
  stimuli.py           the hand-written items and the sentence sets built from them
  syntax_semantics.py  surprisal, similarity and probe analyses, and the model comparison
  plots.py             draws every figure from the saved tables
  summary.py           builds results/summary.md from the saved tables
  cli.py               the gpt2dissect command
tests/                 unit tests on a tiny random GPT-2
results/               CSV tables, summary.md and the figures in the report
docs/report.md         the full write-up
```

## What the tests check

The tests run on the CPU in under a minute.

- After an ablation block ends, the model gives the same output as before, also when the block
  raises an error.
- Zeroing a head changes that head's numbers and no others. Mean ablation writes the head's
  measured average.
- A block with its attention and MLP removed passes the residual stream on unchanged.
- A removed share of MLP neurons has the right size and is the same for the same seed.
- With one layer and no position embeddings, the prediction does not depend on word order.
- Sentence probabilities and sentence vectors do not depend on batching or padding.
- The sentence sets have the controls the analyses rely on, such as equal words within every
  compared pair.
- The statistics return known answers on made-up numbers.
- Both studies run end to end, from experiments to figures and tables.

## References

1. A. Radford et al. Language Models are Unsupervised Multitask Learners. OpenAI technical report,
   2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
2. P. Michel, O. Levy and G. Neubig. Are Sixteen Heads Really Better than One? NeurIPS, 2019.
   [arXiv:1905.10650](https://arxiv.org/abs/1905.10650)
3. K. Wang et al. Interpretability in the Wild: a Circuit for Indirect Object Identification in
   GPT-2 Small. ICLR, 2023. [arXiv:2211.00593](https://arxiv.org/abs/2211.00593)
4. A. Warstadt et al. BLiMP: The Benchmark of Linguistic Minimal Pairs for English. Transactions
   of the ACL 8, 377–392, 2020. [doi:10.1162/tacl_a_00321](https://doi.org/10.1162/tacl_a_00321)
5. A. Kim and L. Osterhout. The independence of combinatory semantic processing: Evidence from
   event-related potentials. Journal of Memory and Language 52(2), 205–225, 2005.
   [doi:10.1016/j.jml.2004.10.002](https://doi.org/10.1016/j.jml.2004.10.002)
6. A. Ettinger. What BERT Is Not: Lessons from a New Suite of Psycholinguistic Diagnostics for
   Language Models. Transactions of the ACL 8, 34–48, 2020.
   [doi:10.1162/tacl_a_00298](https://doi.org/10.1162/tacl_a_00298)

The full list is in the report.

## License

MIT. See [LICENSE](LICENSE).
