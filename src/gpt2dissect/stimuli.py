"""The sentences used in the experiments, and how they are built.

Every sentence comes from a hand-written item of the form agent, verb, object. The agent is a
person or an animal and the object is a thing, so swapping the two nouns turns a sensible
sentence into nonsense without changing a single word.
"""

from __future__ import annotations

import random

import pandas as pd

# fmt: off
# (agent, verb in the past tense, object). Used as a plausibility task in the ablation study.
TRIPLES = [
    ("chef", "cooked", "meal"), ("boy", "ate", "apple"), ("girl", "read", "book"),
    ("farmer", "planted", "seeds"), ("mechanic", "repaired", "car"),
    ("student", "wrote", "essay"), ("pilot", "flew", "plane"), ("baker", "baked", "bread"),
    ("painter", "painted", "wall"), ("cat", "drank", "milk"), ("dog", "chewed", "bone"),
    ("woman", "drove", "truck"), ("man", "opened", "door"), ("teacher", "graded", "exams"),
    ("child", "kicked", "ball"), ("waiter", "poured", "wine"), ("hunter", "shot", "deer"),
    ("gardener", "watered", "plants"), ("carpenter", "built", "table"),
    ("author", "published", "novel"), ("singer", "sang", "song"),
    ("programmer", "wrote", "code"), ("tailor", "sewed", "dress"),
    ("fisherman", "caught", "fish"), ("bird", "built", "nest"), ("cow", "ate", "grass"),
    ("girl", "drank", "juice"), ("man", "smoked", "cigarette"), ("boy", "climbed", "tree"),
    ("woman", "wore", "hat"), ("students", "solved", "problem"), ("farmer", "milked", "cow"),
    ("nurse", "cleaned", "wound"), ("baby", "dropped", "toy"), ("horse", "pulled", "cart"),
    ("photographer", "took", "picture"), ("plumber", "fixed", "pipe"),
    ("judge", "signed", "document"), ("king", "wore", "crown"), ("mother", "washed", "dishes"),
    ("worker", "carried", "box"), ("musician", "played", "piano"), ("lion", "ate", "meat"),
    ("soldier", "cleaned", "rifle"), ("architect", "designed", "building"),
    ("kid", "broke", "window"), ("father", "sliced", "bread"), ("boy", "flew", "kite"),
    ("girl", "painted", "picture"), ("dog", "dug", "hole"), ("cook", "peeled", "potatoes"),
    ("driver", "parked", "bus"), ("woman", "planted", "flowers"), ("man", "read", "newspaper"),
    ("monkey", "ate", "banana"), ("sailor", "tied", "rope"), ("student", "opened", "laptop"),
    ("doctor", "prescribed", "medicine"), ("scientist", "wrote", "report"),
    ("boy", "dropped", "glass"), ("girl", "washed", "car"), ("waiter", "served", "soup"),
    ("man", "cut", "grass"), ("woman", "typed", "letter"), ("boy", "brushed", "teeth"),
    ("cat", "scratched", "sofa"), ("dog", "ate", "biscuit"), ("farmer", "drove", "tractor"),
    ("child", "ate", "cookie"), ("man", "fixed", "roof"), ("woman", "sold", "house"),
    ("teacher", "erased", "board"), ("pirate", "buried", "treasure"),
    ("queen", "signed", "law"), ("artist", "sculpted", "statue"), ("bee", "made", "honey"),
    ("spider", "spun", "web"), ("squirrel", "hid", "acorns"), ("boy", "threw", "stone"),
    ("girl", "lit", "candle"),
]

# (agent, object, verb base form, verb 3rd person singular, verb past participle).
# Every noun forms its plural by adding "s". Used in the syntax and semantics study.
ITEMS = [
    ("chef", "meal", "cook", "cooks", "cooked"), ("boy", "apple", "eat", "eats", "eaten"),
    ("girl", "book", "read", "reads", "read"), ("farmer", "tree", "plant", "plants", "planted"),
    ("mechanic", "car", "repair", "repairs", "repaired"),
    ("student", "essay", "write", "writes", "written"),
    ("pilot", "plane", "land", "lands", "landed"), ("baker", "cake", "bake", "bakes", "baked"),
    ("painter", "wall", "paint", "paints", "painted"),
    ("dog", "bone", "chew", "chews", "chewed"),
    ("driver", "truck", "steer", "steers", "steered"),
    ("waiter", "drink", "serve", "serves", "served"),
    ("teacher", "exam", "grade", "grades", "graded"),
    ("player", "ball", "kick", "kicks", "kicked"),
    ("hunter", "rifle", "load", "loads", "loaded"),
    ("gardener", "plant", "water", "waters", "watered"),
    ("carpenter", "table", "build", "builds", "built"),
    ("author", "novel", "publish", "publishes", "published"),
    ("singer", "song", "sing", "sings", "sung"),
    ("programmer", "website", "design", "designs", "designed"),
    ("tailor", "shirt", "sew", "sews", "sewn"), ("sailor", "boat", "sail", "sails", "sailed"),
    ("bird", "nest", "build", "builds", "built"),
    ("farmer", "fence", "mend", "mends", "mended"),
    ("nurse", "wound", "clean", "cleans", "cleaned"),
    ("horse", "cart", "pull", "pulls", "pulled"),
    ("photographer", "photo", "take", "takes", "taken"),
    ("plumber", "pipe", "fix", "fixes", "fixed"),
    ("judge", "document", "sign", "signs", "signed"),
    ("king", "crown", "wear", "wears", "worn"), ("mother", "plate", "wash", "washes", "washed"),
    ("worker", "brick", "lay", "lays", "laid"),
    ("musician", "piano", "play", "plays", "played"),
    ("soldier", "weapon", "clean", "cleans", "cleaned"),
    ("architect", "building", "design", "designs", "designed"),
    ("kid", "window", "break", "breaks", "broken"),
    ("cook", "onion", "peel", "peels", "peeled"), ("driver", "van", "park", "parks", "parked"),
    ("florist", "flower", "arrange", "arranges", "arranged"),
    ("editor", "newspaper", "print", "prints", "printed"),
    ("monkey", "banana", "eat", "eats", "eaten"),
    ("student", "laptop", "open", "opens", "opened"),
    ("doctor", "pill", "prescribe", "prescribes", "prescribed"),
    ("scientist", "report", "write", "writes", "written"),
    ("boy", "kite", "fly", "flies", "flown"), ("clerk", "letter", "type", "types", "typed"),
    ("janitor", "floor", "mop", "mops", "mopped"),
    ("pirate", "treasure", "bury", "buries", "buried"),
    ("queen", "castle", "rule", "rules", "ruled"),
    ("artist", "statue", "carve", "carves", "carved"),
    ("spider", "web", "spin", "spins", "spun"), ("squirrel", "nut", "hide", "hides", "hidden"),
    ("girl", "candle", "light", "lights", "lit"),
    ("grandmother", "cookie", "bake", "bakes", "baked"),
    ("farmer", "cow", "milk", "milks", "milked"), ("boy", "stone", "throw", "throws", "thrown"),
    ("hiker", "mountain", "climb", "climbs", "climbed"),
    ("customer", "ticket", "buy", "buys", "bought"),
    ("lawyer", "contract", "draft", "drafts", "drafted"),
    ("barber", "beard", "trim", "trims", "trimmed"),
    ("engineer", "bridge", "design", "designs", "designed"),
    ("toddler", "bottle", "drop", "drops", "dropped"),
    ("student", "question", "answer", "answers", "answered"),
    ("poet", "poem", "recite", "recites", "recited"),
    ("tourist", "map", "fold", "folds", "folded"),
]
# fmt: on


def role_swap_pairs() -> tuple[list[str], list[str]]:
    """Sensible sentences and their role-swapped versions, e.g. "The chef cooked the meal." and
    "The meal cooked the chef.". Both hold the same words, so word frequency cannot tell them
    apart."""
    good = [f"The {agent} {verb} the {obj}." for agent, verb, obj in TRIPLES]
    bad = [f"The {obj} {verb} the {agent}." for agent, verb, obj in TRIPLES]
    return good, bad


def active(subject: str, verb: str, obj: str) -> str:
    return f"The {subject} {verb} the {obj}."


def passive(subject: str, participle: str, by: str) -> str:
    return f"The {subject} is {participle} by the {by}."


def word_salad(sentence: str, rng: random.Random) -> str:
    """The words of a sentence in a random order, with the third word (the verb) moved away."""
    words = sentence.rstrip(".").lower().split()
    shuffled = words.copy()
    while shuffled[2] == words[2]:
        rng.shuffle(shuffled)
    return " ".join(shuffled).capitalize() + "."


def agreement_set(items=ITEMS) -> pd.DataFrame:
    """Agreement crossed with plausibility: eight sentences per item.

    The subject is the agent (sensible) or the object (nonsense). The subject and the verb are
    each singular or plural, and the sentence is grammatical when their numbers match.
    `prefix` holds the words before the verb, so the verb's surprisal can be measured.
    """
    rows = []
    for item, (agent, obj, verb_base, verb_s, _participle) in enumerate(items):
        for plausible, (subject, other) in [(True, (agent, obj)), (False, (obj, agent))]:
            for subject_number in ["sg", "pl"]:
                for verb_number in ["sg", "pl"]:
                    subj = subject if subject_number == "sg" else subject + "s"
                    verb = verb_s if verb_number == "sg" else verb_base
                    rows.append(
                        {
                            "item": item,
                            "plausible": plausible,
                            "grammatical": subject_number == verb_number,
                            "subject_number": subject_number,
                            "verb_number": verb_number,
                            "prefix": f"The {subj}",
                            "verb": verb,
                            "sentence": active(subj, verb, other),
                        }
                    )
    return pd.DataFrame(rows)


def four_ways_set(items=ITEMS, seed: int = 0) -> pd.DataFrame:
    """The same event told four ways, plus a word salad.

    A      The chef cooks the meal.           the normal sentence
    P      The meal is cooked by the chef.    same meaning as A, nouns in the other order
    S      The meal cooks the chef.           same words as A, nonsense
    SP     The chef is cooked by the meal.    same meaning as S, nouns in the same order as A
    salad  the words of A in a random order
    """
    rng = random.Random(seed)
    table = pd.DataFrame(
        [
            {
                "item": item,
                "A": active(agent, verb_s, obj),
                "P": passive(obj, participle, agent),
                "S": active(obj, verb_s, agent),
                "SP": passive(agent, participle, obj),
            }
            for item, (agent, obj, _verb_base, verb_s, participle) in enumerate(items)
        ]
    )
    table["salad"] = [word_salad(s, rng) for s in table.A]
    return table


# Chomsky's example of a grammatical sentence without meaning, with a sensible sentence of the
# same structure and the same words in reverse order.
CLASSIC_SENTENCES = [
    "Revolutionary new ideas appear infrequently.",
    "Colorless green ideas sleep furiously.",
    "Furiously sleep ideas green colorless.",
]
