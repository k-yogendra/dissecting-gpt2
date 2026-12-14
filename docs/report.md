# Dissecting GPT-2

What breaks it, and how it separates grammar from meaning

Yogendra Kumar, December 2026

## Summary

Two studies look inside GPT-2 without changing its weights. The first removes parts of GPT-2 small
and measures what four tasks lose. The second asks whether GPT-2 tells a grammatical error from a
sentence that is grammatical but makes no sense, in three model sizes.

- GPT-2 small is redundant. Of its 144 attention heads, 91 can be removed alone at almost no cost,
  and the model keeps 84.6 % syntax accuracy after losing the 72 least important heads.
- Its weak points are at the input. Removing the position embeddings or the MLP of layer 0 raises
  perplexity from 57.8 to more than 3,000. Removing any single part of layers 1 to 10 raises it to
  at most 65.7.
- How a part is removed changes the answer. Zeroing head 0.0 raises perplexity to 495. Replacing
  the same head by its average output leaves it at 57.4. Zero ablation of such a head measures a
  shift of the activations and not lost information.
- Agreement and next-word prediction break before the role-swap task, and MLP neurons are less
  redundant than attention heads.
- An agreement error costs about 3 bits at the verb in every model size. A role swap such as
  "The meal cooks the chef" costs nothing at the verb. It costs 2 bits at the next word and
  9 bits at the object.
- A linear probe reads grammaticality best from the middle layers, with 89 % accuracy in the small
  model and 96 % in the large one.
- Sentence vectors follow the order of the nouns more than the meaning, in every layer of every
  model size.

## 1. Questions

A language model is trained only to predict the next word. Two questions follow.

1. Which parts does it need? A network with residual connections may spread its work over many
   parts, or depend on a few. Removing parts one at a time and in growing numbers shows which.
2. Does it keep structure and meaning apart? "The chefs cooks the meal" breaks a rule of grammar.
   "The meal cooks the chef" breaks no rule and still makes no sense. Humans respond differently
   to the two kinds of error. The second study measures how GPT-2 responds to each.

## 2. Methods

### 2.1 Models

The ablation study uses GPT-2 small [1], which has 12 layers, 12 attention heads per layer, 768 hidden
dimensions, 3,072 MLP neurons per layer and 124 M parameters. It is small enough to run several
hundred ablations on a laptop. The second study runs on GPT-2 small, medium (24 layers, 355 M
parameters) and large (36 layers, 774 M parameters). All weights are the public pretrained ones.

### 2.2 Removing a part

Parts are removed with PyTorch forward hooks that overwrite a part's output during the forward
pass. The weights and the model code stay untouched, and the hooks are taken off again after every
measurement.

```text
x ─► LayerNorm ─► attention heads ─[A]─► c_proj ─[B]─(+)─► LayerNorm ─► MLP neurons ─[C]─► c_proj ─[D]─(+)─►
└───────────────────── residual ─────────────────────┘ └──────────────────── residual ───────────────────┘
```

| Part removed | Hook | What the hook does |
|---|---|---|
| One attention head | A | Sets that head's 64 numbers to 0, or to their average |
| The attention of a layer | B | Sets its output to 0, so only the residual passes |
| The MLP of a layer | D | Sets its output to 0 |
| A share of the MLP neurons | C | Sets a random share of the 3,072 activations to 0, in every layer |
| Token or position embeddings | at the input | Adds Gaussian noise, or sets the positions to 0 |

Zero ablation sets the output to 0. This can push the model into states it never met in training.
Mean ablation replaces a head's output by its average over the WikiText-2 text. It removes what
the head says about the current input and keeps its usual size. Zero ablation is the default here
and mean ablation is the control.

### 2.3 Four tasks

| Task | What it tests | Data | Score | Chance |
|---|---|---|---|---|
| Next word | Language modelling | WikiText-2 test set [7], 8,192 tokens | Top-1 accuracy and perplexity | about 0 |
| Syntax | Agreement | BLiMP [5], 5 paradigms of 100 pairs | Share of pairs with the grammatical sentence more probable | 50 % |
| Semantics | Who did what | 80 role-swap pairs | Share of pairs with the sensible sentence more probable | 50 % |
| Sentiment | Meaning of a sentence | SST-2 [6], 2,000 training and 872 test sentences | Accuracy of a linear probe on the last layer | 50 % |

The role-swap pairs are written for this study. "The chef cooked the meal" and "The meal cooked
the chef" hold the same words, so word frequency cannot tell them apart. GPT-2 small is near
chance when prompted for sentiment, so sentiment is read with a logistic-regression probe on the
average hidden state of the last layer. The probe is trained again for every ablated model.

Scores are compared on a normalized scale where 1 is the intact model and 0 is chance. A task
breaks when its normalized score falls below 0.5.

### 2.4 Five ablation experiments

1. Each of the 144 heads is removed alone. A head's importance is the rise in next-word loss.
2. Heads are removed 12 at a time until none is left, in three orders. The orders are least
   important first, most important first and random. The random order is repeated with five seeds
   and with mean ablation.
3. The attention, the MLP or the whole block of one layer is removed.
4. A random share of the MLP neurons is removed in every layer, with five seeds.
5. Gaussian noise is added to the token or the position embeddings. The noise level is given in
   units of the embeddings' own standard deviation, and every level is repeated with five draws.
   The position embeddings are also removed altogether.

### 2.5 Sentences for the second study

All sentences are built from 65 hand-written items of the form agent, verb, object, such as chef,
cook, meal. The agent is a person or an animal and the object is a thing.

| Sentence type | Example | Grammatical | Makes sense |
|---|---|---|---|
| Normal | The chef cooks the meal. | yes | yes |
| Agreement error | The chefs cooks the meal. | no | yes |
| Role swap | The meal cooks the chef. | yes | no |
| Both errors | The meals cooks the chef. | no | no |
| Passive (P) | The meal is cooked by the chef. | yes | yes, same meaning as normal |
| Swapped passive (SP) | The chef is cooked by the meal. | yes | no, same meaning as role swap |
| Word salad | Cooks chef the meal the. | no | no |

The first set crosses plausibility, subject number and verb number, which gives 8 sentences per
item and 520 in total. A sentence is grammatical when subject and verb agree in number. The second
set holds the normal sentence, the role swap, the two passives and the word salad of every item.

Every comparison keeps the words the same. Each verb form appears once after a matching and once
after a non-matching subject. The two passives hold the same seven words. The normal sentence, the
role swap and the word salad hold the same five.

### 2.6 Three measures

Surprisal is how unexpected a word is to the model, $-\log_2 P(\text{word} \mid \text{words before})$,
in bits. It is measured at the verb of the 520 sentences, word by word for the normal and the
role-swapped sentence, and summed over whole sentences.

Similarity compares sentence vectors at each layer. A sentence vector is the mean of the hidden
states over the tokens, or the hidden state of the final token. Every dimension is standardized
over the sentences first, because GPT-2's hidden states share a large offset that makes every raw
cosine close to 1. The meaning index is

$$\text{sim}(A, P) - \text{sim}(A, SP)$$

where $A$ is the normal sentence. $P$ means the same as $A$ and has the nouns in the other order.
$SP$ means the opposite and has the nouns in the same order as $A$. Since $P$ and $SP$ hold the
same words, a positive index means sentences are grouped by meaning and a negative one by noun
order.

Probes are logistic regressions trained on the mean sentence vector of one layer. They are scored
by five-fold cross-validation grouped by item, so a probe is always tested on items it has not
seen. The grammaticality probe has to detect whether subject and verb match in number, which an
average of word embeddings cannot express. The plausibility probe uses only the sentences with a
singular subject, where the sensible and the nonsense version hold the same words. Both probes
are therefore at chance in layer 0 by construction.

## 3. What breaks GPT-2 small

### 3.1 The intact model

| Perplexity | Next word | Syntax | Semantics | Sentiment | Sentiment, input embeddings only |
|---:|---:|---:|---:|---:|---:|
| 57.8 | 30.6 % | 95.0 % | 100.0 % | 75.9 % | 73.7 % |

*Table 1. Scores of the intact model. The last column is the sentiment probe trained on the input
embeddings, before any transformer layer.*

Syntax accuracy is 100 % for determiner-noun and reflexive agreement, 95 to 97 % for subject-verb
agreement, and 83 % when another noun stands between subject and verb.

### 3.2 One head at a time

![Effect of removing one attention head](../results/figures/single_heads.png)

*Figure 1. Change in each task when one head is set to zero. The left panel uses a logarithmic
colour scale. In the other two panels red means the task is worse without the head.*

Most heads do not matter alone. Removing one raises the next-word loss by less than 0.01 nats for
91 of the 144 heads. The heads that matter are in layer 0. A layer 0 head adds 0.44 nats on
average, and a head in any other layer at most 0.03. Syntax is hurt most by head 0.7, which takes
it from 95.0 to 89.8 %. Semantics drops to 96.3 % for head 0.10 and stays at 98.8 % or above for
every other head. The importance maps of the tasks are weakly related, with a Spearman correlation
of 0.04 between next-word and syntax and 0.19 between next-word and semantics.

| Head | Perplexity, zero ablation | Perplexity, mean ablation |
|---|---:|---:|
| 0.0 | 495.1 | 57.4 |
| 0.10 | 415.6 | 58.7 |
| 0.5 | 89.7 | 58.3 |
| 0.7 | 72.9 | 59.1 |
| 0.9 | 67.6 | 58.8 |

*Table 2. The five most important heads, removed in two ways. The intact perplexity is 57.8.*

Mean ablation of the same five heads leaves perplexity between 57.4 and 59.1. These heads carry
little information about the input at hand. They add a nearly constant vector that later layers
have learned to expect, and zeroing them moves the activations out of their usual range.

### 3.3 More and more heads

![Scores as heads are removed in three orders](../results/figures/cumulative_heads.png)

*Figure 2. Scores as heads are removed 12 at a time. Bands show one standard deviation over five
random orders.*

| Removal order | Next word | Syntax | Semantics | Sentiment |
|---|---:|---:|---:|---:|
| Least important first | 108 | 108 | 144 | never |
| Most important first | 60 | 48 | 120 | never |
| Random | 36 | 96 | 120 | never |
| Random, mean ablation | 96 | 120 | 120 | never |

*Table 3. Break points. Each cell is the number of heads removed when the task first loses half of
its above-chance score.*

With the least important heads removed first, half of all heads can go and the model still scores
84.6 % on syntax and 95.0 % on semantics. Next-word prediction and syntax break before semantics.
The one exception is mean ablation, where syntax and semantics both break at 120 heads. Sentiment
never breaks and is at 68.7 % with no heads left.

Two results look odd. Random removal breaks next-word prediction earlier than removing the most
important heads first. And removing the 12 most important heads together gives a perplexity of
101, well below the 495 from head 0.0 alone. Both fit the reading of Table 2. Zeroing one layer 0
head shifts the residual stream, and zeroing several can shift it less than zeroing one. This was
not tested directly. With mean ablation the random-order break point of next-word prediction moves
from 36 to 96 heads.

### 3.4 One layer at a time

![Effect of removing the attention, MLP or block of one layer](../results/figures/layers.png)

*Figure 3. Normalized scores when the attention, the MLP or the whole block of one layer is set to
zero.*

| Layer | Attention | MLP | Whole block |
|---:|---:|---:|---:|
| 0 | 711.7 | 3,452.0 | 4,434.6 |
| 1 | 59.5 | 59.8 | 60.2 |
| 2 | 61.0 | 61.4 | 64.9 |
| 3 | 59.7 | 62.8 | 64.8 |
| 4 | 59.9 | 64.5 | 68.0 |
| 5 | 60.5 | 64.0 | 67.8 |
| 6 | 59.7 | 61.9 | 64.5 |
| 7 | 62.1 | 61.0 | 65.5 |
| 8 | 65.7 | 64.5 | 70.8 |
| 9 | 63.0 | 62.4 | 67.8 |
| 10 | 63.6 | 62.5 | 71.0 |
| 11 | 75.1 | 67.3 | 233.9 |

*Table 4. Perplexity when one part of one layer is removed. The intact perplexity is 57.8.*

Layer 0 is unlike the rest. Without its MLP perplexity is 3,452 and semantics falls to 58.8 %.
Layer 0 turns the token and position embeddings into the representation that all later layers
read. Any whole block from 1 to 10 can be removed at a perplexity of at most 71.0, with semantics
at 98.8 % or above. The residual connections carry the signal past a missing block. Removing block
11 costs more (233.9), as it writes the state that the output layer reads.

### 3.5 MLP neurons and attention heads

![Random removal of MLP neurons and of attention heads](../results/figures/heads_vs_mlp.png)

*Figure 4. Normalized scores when the same share of MLP neurons or of attention heads is removed at
random. Bands show one standard deviation over five seeds.*

Removing half of the MLP neurons raises perplexity to 2,280 and lowers semantics to 66.5 %.
Removing half of the heads gives 917 and 86.8 %. From a removed share of one half on, the MLP
curve is below the head curve for next-word prediction, syntax and semantics. For syntax it is
below at every share. What the MLPs hold is less redundant than what the heads hold.

### 3.6 Corrupted input

![Noise on the token and position embeddings](../results/figures/embeddings.png)

*Figure 5. Normalized scores with Gaussian noise on the token or the position embeddings. Bands
show one standard deviation over five draws.*

| Input change | Level | Perplexity | Next word | Syntax | Semantics | Sentiment |
|---|---:|---:|---:|---:|---:|---:|
| Positions removed | – | 6,301.6 | 3.6 % | 51.2 % | 32.5 % | 60.1 % |
| Token noise | 0.5 | 60.2 | 30.1 % | 93.6 % | 99.8 % | 76.2 % |
| Position noise | 0.5 | 59.4 | 30.1 % | 94.3 % | 99.8 % | 76.4 % |
| Token noise | 1 | 90.6 | 25.7 % | 83.3 % | 95.2 % | 72.4 % |
| Position noise | 1 | 71.6 | 27.8 % | 89.2 % | 97.5 % | 75.0 % |
| Token noise | 2 | 2,951.5 | 2.3 % | 52.4 % | 53.5 % | 59.2 % |
| Position noise | 2 | 2,516.2 | 3.1 % | 59.1 % | 63.2 % | 60.5 % |

*Table 5. Scores with corrupted input embeddings. Noise rows are means over five draws of the
noise. The full table with levels 0.25 and 4 is in
[`results/summary.md`](../results/summary.md).*

The model takes noise of half the embeddings' standard deviation with almost no loss, degrades at
level 1 and collapses at level 2. Removing the position embeddings does the most damage of any
single change. Syntax falls to chance. Semantics falls to 32.5 %, which is below chance, so the
damaged model prefers the swapped sentence. The cause of that preference was not studied.

### 3.7 Main conditions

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
| Token noise, level 1 | 90.6 | 25.7 % | 83.3 % | 95.2 % | 72.4 % |

*Table 6. The main conditions side by side. Rows with random removal or noise are means over five
seeds.*

## 4. Grammar and meaning

Sections 4.1 to 4.3 report GPT-2 small. Section 4.4 compares the three sizes.

### 4.1 Surprisal

![Surprisal of the verb](../results/figures/surprisal.png)

*Figure 6. The left panel shows the surprisal of the verb in the four conditions. The right panel
shows the extra surprisal that each kind of error causes, with one dot per item.*

| Effect at the verb | Mean (bits) | SEM | t | p | Items above 0 | Pairs in the expected direction |
|---|---:|---:|---:|---:|---:|---:|
| Agreement error | 2.95 | 0.18 | 16.33 | < 0.001 | 100.0 % | 83.5 % |
| Role swap | −0.81 | 0.33 | −2.46 | 0.017 | 35.4 % | 39.2 % |
| Interaction | −0.93 | 0.17 | −5.52 | < 0.001 | 27.7 % | – |

*Table 7. Extra surprisal at the verb, tested across the 65 items with a one-sample t-test.*

An agreement error raises the verb's surprisal by 2.95 bits, and the mean effect is positive for
all 65 items. A role swap does not raise it. "Cooks" is 0.81 bits less surprising after "The
meal" than after "The chef".

![Word-by-word surprisal of the normal and the role-swapped sentence](../results/figures/word_by_word.png)

*Figure 7. Surprisal of each word after the first. Error bars show the standard error over items.*

The cost of the role swap comes later. It is 1.98 bits at "the" and 9.02 bits at the object noun.
After "The meal cooks" the model already expects a direct object less, and the object "chef" is
then very unexpected.

| Sentence | Total surprisal (bits) |
|---|---:|
| Normal | 48.4 |
| Role swap | 58.8 |
| Word salad | 72.3 |
| Revolutionary new ideas appear infrequently. | 62.0 |
| Colorless green ideas sleep furiously. | 79.5 |
| Furiously sleep ideas green colorless. | 100.3 |

*Table 8. Total surprisal of whole sentences. The first three rows are means over the 65 items.*

Over whole sentences the order is normal, then role swap, then word salad. The normal sentence is
more probable than its role swap in 98.5 % of items, and the role swap is more probable than the
word salad in 95.4 %. Grammatical nonsense sits between sense and no structure at all. Chomsky's
sentence [12] gives the same order, although the model has very likely seen that sentence in training.

### 4.2 Similarity of sentence vectors

![Similarity to the normal sentence and the meaning index per layer](../results/figures/similarity.png)

*Figure 8. The left panel shows the similarity of the normal sentence to its other versions, with
mean sentence vectors. The right panel shows the meaning index for both kinds of sentence vector.
Bands show the standard error over items.*

The meaning index is 0 in layer 0, as it must be, and negative in every later layer. It reaches
−0.134 in layer 12 for mean vectors and −0.429 in layer 5 for the final token. The model places
"The chef cooks the meal" closer to "The chef is cooked by the meal" than to "The meal is cooked
by the chef", which means the same. The geometry of the hidden states follows where the nouns
stand, not who does what.

### 4.3 Probes

![Probe accuracy per layer](../results/figures/probes.png)

*Figure 9. Accuracy of linear probes on items they did not see in training. Bands show one standard
deviation over the five folds.*

Both probes are at chance in layer 0, with 51.3 and 50.0 %. Plausibility can be read early. The
probe reaches 93.5 % in layer 3 and 99.2 % in layers 7 and 10. Grammaticality stays near chance in
layers 1 and 2, peaks at 89.0 % in layer 6 and settles near 80 % in the last layers.

### 4.4 Model size

![The same measures for three model sizes](../results/figures/model_sizes.png)

*Figure 10. GPT-2 small, medium and large. The lower panels use relative depth, so that models
with 12, 24 and 36 layers share an axis.*

| Measure | GPT-2 small | GPT-2 medium | GPT-2 large |
|---|---:|---:|---:|
| Agreement error at the verb (bits) | 2.95 | 3.21 | 3.19 |
| Agreement pairs in the expected direction | 83.5 % | 87.7 % | 86.2 % |
| Role swap at the verb (bits) | −0.81 | −0.58 | −0.53 |
| p-value of the role swap effect | 0.017 | 0.12 | 0.16 |
| Role-swap pairs in the expected direction | 39.2 % | 45.0 % | 50.0 % |
| Role swap at the object (bits) | 9.02 | 8.30 | 8.99 |
| Normal more probable than role swap | 98.5 % | 98.5 % | 100.0 % |
| Meaning index in the last layer | −0.134 | −0.132 | −0.146 |
| Best grammaticality probe | 89.0 % (layer 6) | 92.3 % (layer 8) | 96.2 % (layer 19) |
| Best plausibility probe | 99.2 % (layer 10) | 99.2 % (layer 12) | 99.6 % (layer 18) |

*Table 9. Headline numbers for three model sizes.*

Size does not change the picture. The agreement effect stays near 3 bits. The role swap effect at
the verb moves from −0.81 bits towards 0 and is no longer significant in the medium and large
models, but it never turns positive, and the share of pairs in the expected direction only rises
to chance. The cost at the object stays at 8 to 9 bits. The meaning index is negative in every
layer of every size.

What grows with size is how well grammaticality can be read. The best layer gives 89.0, 92.3 and
96.2 %. In every size the best layer is in the first two thirds of the network, and accuracy
falls towards the output.

## 5. Discussion

Redundancy sits in the middle of the network. Most single heads and every single block from 1 to
10 can go at small cost. This agrees with pruning studies on translation models and BERT [2, 3].
The first layer and the input embeddings are the exception. Every later layer reads what they
write, and nothing can route around them.

Zero ablation overstates the importance of some parts. The two heads that look most important by
zero ablation matter very little by mean ablation. Importance scores from zeroing therefore mix
two things, the information a part carries and the constant it adds. Later work on circuits uses
mean ablation for this reason [4].

Tasks that need a link between two specific words break first. Agreement needs the number of the
subject at the verb. The role-swap task and the sentiment probe can lean on which words are in the
sentence. A probe on the input embeddings alone already reaches 73.7 % on sentiment, against
75.9 % for the intact model, so that task says little about the layers above.

GPT-2 is sensitive to grammar at the first possible word. Its sensitivity to the roles shows one
word later. There are two readings of the missing effect at the verb. One is association. "Meal"
and "cooks" belong to the same topic, so the verb is expected. The other is that the sentence is
not yet wrong at the verb. "The meal cooks slowly" is fine. The extra 2 bits at "the" favour the
second reading, because the model is surprised as soon as a direct object is announced. The data
here cannot separate the two.

This matters for the comparison with human reading. Semantic anomalies usually produce the N400
brain response and syntactic errors the P600. For role-reversed sentences such as "The hearty meal
was devouring", Kim and Osterhout [8] found a P600 and no N400 at the verb. The model's lack of
surprise at the verb looks similar, but in their sentences the verb form already settles the
anomaly, and in the sentences here it does not. Diagnostics built from human experiments found that
BERT usually prefers the right completion after a role reversal, but is less sensitive to it than
people are [9].

What a probe can read and what the geometry shows are different things. The plausibility probe is
near 100 % from the early layers, while the meaning index says that sentences with the same noun
order stay closest. Both hold at once. Most of the variance in a sentence vector reflects which
word stands where, and the information the probe uses lies in a few directions. Grammaticality is
most readable in the middle layers, as in earlier probing work on BERT [10, 11].

## 6. Limitations

- The sentences follow one short template. Results may differ for longer sentences.
- Plausible here means an animate subject and an inanimate object. The plausibility probe can
  succeed by reading whether the noun in subject position is animate.
- Present-tense verbs leave the role-swapped sentence open at the verb. Verb forms that settle the
  anomaly at the verb, as in the human studies, would be a sharper test.
- The ablation study covers one model. The 100 % semantics score of the intact model leaves no
  room to see improvements, and the sentiment probe has a high floor.
- Next-word scores use 8,192 tokens, and random ablations use five seeds.
- Linear probes do not find information that is stored non-linearly.
- The explanation for why several zeroed heads do less harm than one was not tested.

## 7. Reproducing the results

```bash
uv sync
uv run gpt2dissect ablation    # about 35 minutes on an Apple-silicon laptop
uv run gpt2dissect syntax      # a few minutes, downloads GPT-2 medium and large on first use
uv run gpt2dissect figures     # redraws figures and tables from the saved CSV files
```

Every number in this report comes from the CSV files in [`results/`](../results). The tables are
copied from the generated [`results/summary.md`](../results/summary.md). All runs use seed 0 for
data sampling and seeds 0 to 4 for random ablations.

## References

1. A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever. Language Models are
   Unsupervised Multitask Learners. OpenAI technical report, 2019.
   [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
2. P. Michel, O. Levy and G. Neubig. Are Sixteen Heads Really Better than One? Advances in Neural
   Information Processing Systems 32 (NeurIPS), 2019. [arXiv:1905.10650](https://arxiv.org/abs/1905.10650)
3. E. Voita, D. Talbot, F. Moiseev, R. Sennrich and I. Titov. Analyzing Multi-Head Self-Attention:
   Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned. Proceedings of ACL, 5797–5808,
   2019. [doi:10.18653/v1/P19-1580](https://doi.org/10.18653/v1/P19-1580)
4. K. Wang, A. Variengien, A. Conmy, B. Shlegeris and J. Steinhardt. Interpretability in the Wild:
   a Circuit for Indirect Object Identification in GPT-2 Small. ICLR, 2023.
   [arXiv:2211.00593](https://arxiv.org/abs/2211.00593)
5. A. Warstadt, A. Parrish, H. Liu, A. Mohananey, W. Peng, S.-F. Wang and S. R. Bowman. BLiMP: The
   Benchmark of Linguistic Minimal Pairs for English. Transactions of the ACL 8, 377–392, 2020.
   [doi:10.1162/tacl_a_00321](https://doi.org/10.1162/tacl_a_00321)
6. R. Socher, A. Perelygin, J. Wu, J. Chuang, C. D. Manning, A. Ng and C. Potts. Recursive Deep
   Models for Semantic Compositionality Over a Sentiment Treebank. Proceedings of EMNLP, 1631–1642,
   2013. [ACL Anthology D13-1170](https://aclanthology.org/D13-1170/)
7. S. Merity, C. Xiong, J. Bradbury and R. Socher. Pointer Sentinel Mixture Models. ICLR, 2017.
   [arXiv:1609.07843](https://arxiv.org/abs/1609.07843)
8. A. Kim and L. Osterhout. The independence of combinatory semantic processing: Evidence from
   event-related potentials. Journal of Memory and Language 52(2), 205–225, 2005.
   [doi:10.1016/j.jml.2004.10.002](https://doi.org/10.1016/j.jml.2004.10.002)
9. A. Ettinger. What BERT Is Not: Lessons from a New Suite of Psycholinguistic Diagnostics for
   Language Models. Transactions of the ACL 8, 34–48, 2020.
   [doi:10.1162/tacl_a_00298](https://doi.org/10.1162/tacl_a_00298)
10. J. Hewitt and C. D. Manning. A Structural Probe for Finding Syntax in Word Representations.
    Proceedings of NAACL-HLT, 4129–4138, 2019.
    [doi:10.18653/v1/N19-1419](https://doi.org/10.18653/v1/N19-1419)
11. I. Tenney, D. Das and E. Pavlick. BERT Rediscovers the Classical NLP Pipeline. Proceedings of
    ACL, 4593–4601, 2019. [doi:10.18653/v1/P19-1452](https://doi.org/10.18653/v1/P19-1452)
12. N. Chomsky. Syntactic Structures. Mouton, The Hague, 1957.
