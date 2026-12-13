# Result tables

Generated from the CSV files in this folder by `gpt2dissect figures`. Do not edit by hand.

## Ablation study

### Intact model

| Perplexity | Next word | Syntax | Semantics | Sentiment |
|---:|---:|---:|---:|---:|
| 57.8 | 30.6% | 95.0% | 100.0% | 75.9% |

Sentiment probe on the input embeddings alone: 73.7%

### Syntax accuracy per BLiMP paradigm

| paradigm | accuracy |
|---|---:|
| regular_plural_subject_verb_agreement_1 | 95.0% |
| irregular_plural_subject_verb_agreement_1 | 97.0% |
| distractor_agreement_relational_noun | 83.0% |
| determiner_noun_agreement_1 | 100.0% |
| anaphor_number_agreement | 100.0% |

### The ten most important heads

| layer | head | perplexity | loss_increase | syntax_acc | semantic_acc |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 495.1 | 2.148 | 93.8% | 100.0% |
| 0 | 10 | 415.6 | 1.972 | 91.4% | 96.2% |
| 0 | 5 | 89.7 | 0.439 | 95.2% | 100.0% |
| 0 | 7 | 72.9 | 0.232 | 89.8% | 100.0% |
| 0 | 9 | 67.6 | 0.157 | 95.2% | 98.8% |
| 0 | 1 | 66.9 | 0.145 | 94.8% | 100.0% |
| 5 | 1 | 66.8 | 0.144 | 94.4% | 100.0% |
| 0 | 2 | 63.9 | 0.100 | 94.2% | 100.0% |
| 8 | 2 | 62.8 | 0.083 | 95.0% | 100.0% |
| 11 | 0 | 62.7 | 0.082 | 94.8% | 100.0% |

Heads whose removal raises the loss by less than 0.01 nats: 91 of 144

Mean rise in loss per head: layer 0 0.44 nats, largest other layer 0.028 nats

Spearman correlation between importance maps: loss_increase and syntax_drop 0.04, loss_increase and semantic_drop 0.19

### Zero ablation and mean ablation of the five most important heads

| layer | head | perplexity_zero | perplexity_mean |
|---:|---:|---:|---:|
| 0 | 0 | 495.1 | 57.4 |
| 0 | 10 | 415.6 | 58.7 |
| 0 | 5 | 89.7 | 58.3 |
| 0 | 7 | 72.9 | 59.1 |
| 0 | 9 | 67.6 | 58.8 |

### Break points

Heads removed when a task has lost half of its above-chance score. A dash means the task never breaks.

| order | head_mode | next_word_acc | syntax_acc | semantic_acc | sentiment_acc |
|---|---|---:|---:|---:|---:|
| least important first | zero | 108 | 108 | 144 | – |
| most important first | zero | 60 | 48 | 120 | – |
| random | zero | 36 | 96 | 120 | – |
| random | mean | 96 | 120 | 120 | – |

### Perplexity when one part of one layer is removed

| layer | attention | MLP | whole block |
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

### Random removal of MLP neurons in every layer

| fraction | Perplexity | Next word | Syntax | Semantics | Sentiment |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 57.8 | 30.6% | 95.0% | 100.0% | 75.9% |
| 0.1 | 80.6 | 27.2% | 87.6% | 99.0% | 76.1% |
| 0.25 | 227.6 | 17.8% | 79.7% | 96.0% | 73.0% |
| 0.5 | 2,280.2 | 5.3% | 59.2% | 66.5% | 68.5% |
| 0.75 | 3,158.9 | 2.1% | 54.6% | 49.0% | 66.3% |
| 0.9 | 6,597.7 | 1.6% | 52.9% | 53.5% | 68.5% |
| 1.0 | 54,571.0 | 0.6% | 50.4% | 61.3% | 67.8% |

### Corrupted input embeddings

Means over the noise seeds.

| input | noise | Perplexity | Next word | Syntax | Semantics | Sentiment |
|---|---:|---:|---:|---:|---:|---:|
| position removed | – | 6,301.6 | 3.6% | 51.2% | 32.5% | 60.1% |
| position noise | 0.25 | 58.1 | 30.5% | 94.8% | 100.0% | 76.0% |
| token noise | 0.25 | 58.2 | 30.5% | 94.6% | 100.0% | 76.1% |
| position noise | 0.5 | 59.4 | 30.1% | 94.3% | 99.8% | 76.4% |
| token noise | 0.5 | 60.2 | 30.1% | 93.6% | 99.8% | 76.2% |
| position noise | 1.0 | 71.6 | 27.8% | 89.2% | 97.5% | 75.0% |
| token noise | 1.0 | 90.6 | 25.7% | 83.3% | 95.2% | 72.4% |
| position noise | 2.0 | 2,516.2 | 3.1% | 59.1% | 63.2% | 60.5% |
| token noise | 2.0 | 2,951.5 | 2.3% | 52.4% | 53.5% | 59.2% |
| position noise | 4.0 | 4,153.4 | 3.3% | 56.8% | 47.2% | 57.2% |
| token noise | 4.0 | 4,830.1 | 2.8% | 49.8% | 51.7% | 52.0% |

### Main conditions

| condition | Perplexity | Next word | Syntax | Semantics | Sentiment |
|---|---:|---:|---:|---:|---:|
| intact model | 57.8 | 30.6% | 95.0% | 100.0% | 75.9% |
| 12 most important heads removed | 101.2 | 24.4% | 93.8% | 97.5% | 75.1% |
| 72 least important heads removed (half) | 134.8 | 23.2% | 84.6% | 95.0% | 73.3% |
| 72 random heads removed (half) | 916.6 | 11.2% | 72.5% | 86.8% | 69.7% |
| all 144 heads removed | 1,632.2 | 8.2% | 59.0% | 48.8% | 68.7% |
| attention of layer 0 removed (worst single) | 711.7 | 10.2% | 64.8% | 73.8% | 69.0% |
| MLP of layer 0 removed (worst single) | 3,452.0 | 5.0% | 58.2% | 58.8% | 66.4% |
| 50% of MLP neurons removed | 2,280.2 | 5.3% | 59.2% | 66.5% | 68.5% |
| position embeddings removed | 6,301.6 | 3.6% | 51.2% | 32.5% | 60.1% |
| token noise, level 1 | 90.6 | 25.7% | 83.3% | 95.2% | 72.4% |

## Syntax and semantics

### Model sizes

| measure | gpt2 | gpt2-medium | gpt2-large |
|---|---|---|---|
| layers | 12 | 24 | 36 |
| agreement_error_bits | 2.95 | 3.21 | 3.19 |
| agreement_error_sem | 0.18 | 0.19 | 0.19 |
| agreement_pair_accuracy | 83.5% | 87.7% | 86.2% |
| role_swap_bits | -0.81 | -0.58 | -0.53 |
| role_swap_sem | 0.33 | 0.37 | 0.37 |
| role_swap_p | 0.017 | 0.12 | 0.16 |
| role_swap_pair_accuracy | 39.2% | 45.0% | 50.0% |
| role_swap_bits_at_object | 9.02 | 8.30 | 8.99 |
| normal_over_role_swap | 98.5% | 98.5% | 100.0% |
| role_swap_over_word_salad | 95.4% | 100.0% | 98.5% |
| meaning_index_last_layer | -0.134 | -0.132 | -0.146 |
| meaning_index_max | 0.000 | 0.000 | -0.000 |
| grammatical_probe_best | 89.0% | 92.3% | 96.2% |
| grammatical_probe_best_layer | 6 | 8 | 19 |
| plausible_probe_best | 99.2% | 99.2% | 99.6% |
| plausible_probe_best_layer | 10 | 12 | 18 |

### gpt2

Mean surprisal of the verb in bits

| grammatical | plausible | verb_surprisal |
|---:|---:|---:|
| False | False | 16.68 |
| False | True | 17.95 |
| True | False | 14.19 |
| True | True | 14.54 |

Extra surprisal at the verb caused by each error, tested across items

| effect | mean | sem | t | p | share_positive | pair_accuracy |
|---|---:|---:|---:|---:|---:|---:|
| agreement error | 2.95 | 0.18 | 16.33 | 1.7e-24 | 100.0% | 83.5% |
| role swap | -0.81 | 0.33 | -2.46 | 0.017 | 35.4% | 39.2% |
| interaction | -0.93 | 0.17 | -5.52 | 6.5e-07 | 27.7% | – |

Surprisal of each word in bits

| position | normal | role_swap | difference |
|---|---:|---:|---:|
| subject | 14.66 | 14.47 | -0.19 |
| verb | 14.83 | 14.36 | -0.47 |
| the | 3.35 | 5.33 | 1.98 |
| object | 10.87 | 19.89 | 9.02 |

Total surprisal of whole sentences in bits

| sentence | total_surprisal_bits |
|---|---:|
| normal | 48.4 |
| role swap | 58.8 |
| word salad | 72.3 |

| comparison | share_of_items |
|---|---:|
| normal more probable than role swap | 98.5% |
| role swap more probable than word salad | 95.4% |
| normal more probable than word salad | 100.0% |

| sentence | total_surprisal_bits |
|---|---:|
| Revolutionary new ideas appear infrequently. | 62.0 |
| Colorless green ideas sleep furiously. | 79.5 |
| Furiously sleep ideas green colorless. | 100.3 |

Meaning index and probe accuracy per layer

| layer | meaning index, last token | meaning index, mean over tokens | grammatical | plausible |
|---:|---:|---:|---:|---:|
| 0 | 0.000 | 0.000 | 51.3% | 50.0% |
| 1 | -0.096 | -0.019 | 51.9% | 67.7% |
| 2 | -0.059 | -0.027 | 53.7% | 78.8% |
| 3 | -0.238 | -0.047 | 65.8% | 93.5% |
| 4 | -0.365 | -0.068 | 76.5% | 96.2% |
| 5 | -0.429 | -0.072 | 84.8% | 97.3% |
| 6 | -0.367 | -0.078 | 89.0% | 98.8% |
| 7 | -0.241 | -0.093 | 86.2% | 99.2% |
| 8 | -0.176 | -0.098 | 82.5% | 98.8% |
| 9 | -0.122 | -0.103 | 82.7% | 98.5% |
| 10 | -0.102 | -0.110 | 81.0% | 99.2% |
| 11 | -0.089 | -0.120 | 79.2% | 95.8% |
| 12 | -0.080 | -0.134 | 80.2% | 93.1% |

### gpt2-medium

Mean surprisal of the verb in bits

| grammatical | plausible | verb_surprisal |
|---:|---:|---:|
| False | False | 16.60 |
| False | True | 17.60 |
| True | False | 13.82 |
| True | True | 13.98 |

Extra surprisal at the verb caused by each error, tested across items

| effect | mean | sem | t | p | share_positive | pair_accuracy |
|---|---:|---:|---:|---:|---:|---:|
| agreement error | 3.21 | 0.19 | 17.09 | 1.5e-25 | 100.0% | 87.7% |
| role swap | -0.58 | 0.37 | -1.57 | 0.12 | 40.0% | 45.0% |
| interaction | -0.84 | 0.15 | -5.48 | 7.7e-07 | 24.6% | – |

Surprisal of each word in bits

| position | normal | role_swap | difference |
|---|---:|---:|---:|
| subject | 14.45 | 14.39 | -0.07 |
| verb | 14.26 | 14.12 | -0.14 |
| the | 3.38 | 5.65 | 2.27 |
| object | 10.14 | 18.44 | 8.30 |

Total surprisal of whole sentences in bits

| sentence | total_surprisal_bits |
|---|---:|
| normal | 45.3 |
| role swap | 55.7 |
| word salad | 71.6 |

| comparison | share_of_items |
|---|---:|
| normal more probable than role swap | 98.5% |
| role swap more probable than word salad | 100.0% |
| normal more probable than word salad | 100.0% |

| sentence | total_surprisal_bits |
|---|---:|
| Revolutionary new ideas appear infrequently. | 61.5 |
| Colorless green ideas sleep furiously. | 83.1 |
| Furiously sleep ideas green colorless. | 96.5 |

Meaning index and probe accuracy per layer

| layer | meaning index, last token | meaning index, mean over tokens | grammatical | plausible |
|---:|---:|---:|---:|---:|
| 0 | 0.000 | 0.000 | 51.0% | 50.0% |
| 1 | -0.006 | -0.012 | 49.4% | 56.9% |
| 2 | -0.019 | -0.018 | 51.0% | 68.8% |
| 3 | -0.121 | -0.039 | 59.0% | 86.5% |
| 4 | -0.236 | -0.056 | 58.8% | 94.2% |
| 5 | -0.446 | -0.079 | 85.0% | 97.7% |
| 6 | -0.503 | -0.076 | 89.2% | 98.5% |
| 7 | -0.539 | -0.070 | 91.2% | 99.2% |
| 8 | -0.387 | -0.074 | 92.3% | 98.8% |
| 9 | -0.359 | -0.076 | 91.7% | 99.2% |
| 10 | -0.278 | -0.087 | 91.7% | 99.2% |
| 11 | -0.215 | -0.090 | 91.7% | 99.2% |
| 12 | -0.180 | -0.095 | 91.3% | 99.2% |
| 13 | -0.158 | -0.094 | 91.0% | 98.8% |
| 14 | -0.135 | -0.093 | 90.4% | 98.8% |
| 15 | -0.126 | -0.096 | 90.6% | 99.2% |
| 16 | -0.106 | -0.102 | 88.7% | 98.8% |
| 17 | -0.094 | -0.109 | 87.9% | 98.8% |
| 18 | -0.079 | -0.112 | 86.7% | 98.5% |
| 19 | -0.082 | -0.113 | 86.0% | 98.1% |
| 20 | -0.076 | -0.114 | 86.5% | 98.5% |
| 21 | -0.075 | -0.117 | 87.9% | 98.5% |
| 22 | -0.071 | -0.116 | 86.3% | 98.1% |
| 23 | -0.069 | -0.119 | 86.0% | 98.8% |
| 24 | -0.067 | -0.132 | 86.5% | 98.5% |

### gpt2-large

Mean surprisal of the verb in bits

| grammatical | plausible | verb_surprisal |
|---:|---:|---:|
| False | False | 16.72 |
| False | True | 17.78 |
| True | False | 14.07 |
| True | True | 14.05 |

Extra surprisal at the verb caused by each error, tested across items

| effect | mean | sem | t | p | share_positive | pair_accuracy |
|---|---:|---:|---:|---:|---:|---:|
| agreement error | 3.19 | 0.19 | 17.11 | 1.4e-25 | 100.0% | 86.2% |
| role swap | -0.53 | 0.37 | -1.44 | 0.16 | 41.5% | 50.0% |
| interaction | -1.09 | 0.17 | -6.41 | 2e-08 | 20.0% | – |

Surprisal of each word in bits

| position | normal | role_swap | difference |
|---|---:|---:|---:|
| subject | 14.68 | 14.70 | 0.02 |
| verb | 14.41 | 14.32 | -0.10 |
| the | 2.91 | 5.54 | 2.63 |
| object | 9.14 | 18.13 | 8.99 |

Total surprisal of whole sentences in bits

| sentence | total_surprisal_bits |
|---|---:|
| normal | 44.7 |
| role swap | 56.3 |
| word salad | 71.3 |

| comparison | share_of_items |
|---|---:|
| normal more probable than role swap | 100.0% |
| role swap more probable than word salad | 98.5% |
| normal more probable than word salad | 100.0% |

| sentence | total_surprisal_bits |
|---|---:|
| Revolutionary new ideas appear infrequently. | 57.5 |
| Colorless green ideas sleep furiously. | 74.7 |
| Furiously sleep ideas green colorless. | 97.1 |

Meaning index and probe accuracy per layer

| layer | meaning index, last token | meaning index, mean over tokens | grammatical | plausible |
|---:|---:|---:|---:|---:|
| 0 | 0.000 | -0.000 | 50.2% | 50.0% |
| 1 | -0.031 | -0.022 | 50.2% | 66.5% |
| 2 | -0.027 | -0.033 | 51.7% | 79.6% |
| 3 | -0.031 | -0.050 | 52.7% | 84.6% |
| 4 | -0.058 | -0.065 | 54.4% | 83.1% |
| 5 | -0.090 | -0.072 | 55.0% | 87.3% |
| 6 | -0.146 | -0.081 | 57.5% | 93.5% |
| 7 | -0.159 | -0.095 | 60.2% | 94.6% |
| 8 | -0.190 | -0.098 | 69.4% | 95.8% |
| 9 | -0.219 | -0.100 | 72.5% | 96.5% |
| 10 | -0.312 | -0.104 | 76.3% | 97.7% |
| 11 | -0.336 | -0.109 | 91.2% | 98.5% |
| 12 | -0.403 | -0.108 | 90.8% | 98.5% |
| 13 | -0.395 | -0.109 | 94.0% | 98.8% |
| 14 | -0.374 | -0.107 | 94.0% | 99.6% |
| 15 | -0.341 | -0.107 | 96.0% | 99.6% |
| 16 | -0.284 | -0.106 | 95.2% | 99.6% |
| 17 | -0.223 | -0.106 | 96.0% | 99.6% |
| 18 | -0.172 | -0.110 | 95.4% | 99.6% |
| 19 | -0.140 | -0.112 | 96.2% | 98.8% |
| 20 | -0.114 | -0.107 | 96.2% | 98.8% |
| 21 | -0.098 | -0.107 | 95.2% | 98.8% |
| 22 | -0.091 | -0.115 | 95.6% | 98.8% |
| 23 | -0.092 | -0.120 | 94.2% | 98.8% |
| 24 | -0.088 | -0.125 | 93.8% | 98.8% |
| 25 | -0.085 | -0.129 | 93.3% | 98.8% |
| 26 | -0.085 | -0.134 | 93.5% | 98.5% |
| 27 | -0.084 | -0.135 | 93.3% | 98.8% |
| 28 | -0.086 | -0.136 | 92.5% | 98.5% |
| 29 | -0.086 | -0.133 | 93.1% | 98.1% |
| 30 | -0.089 | -0.133 | 92.3% | 98.1% |
| 31 | -0.083 | -0.135 | 90.2% | 98.1% |
| 32 | -0.082 | -0.131 | 88.1% | 98.1% |
| 33 | -0.081 | -0.132 | 89.6% | 98.5% |
| 34 | -0.079 | -0.134 | 89.0% | 98.8% |
| 35 | -0.077 | -0.135 | 90.0% | 98.8% |
| 36 | -0.075 | -0.146 | 89.6% | 98.1% |
