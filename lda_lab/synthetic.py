"""Seeded synthetic corpora with planted topics.

A planted-topic corpus is the standard sanity check for a topic model: the
ground-truth topics are known by construction, so a correct implementation
should recover them.  The generator here is fully deterministic given its
seed, which makes it suitable for tests and demos.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

__all__ = [
    "PLANTED_TOPICS",
    "BACKGROUND_WORDS",
    "SyntheticCorpus",
    "generate_synthetic_corpus",
]

#: Default planted topics: theme name -> characteristic words.  The themes
#: are intentionally well separated so recovery is unambiguous.
PLANTED_TOPICS: dict[str, list[str]] = {
    "sport": [
        "goal", "match", "team", "player", "stadium", "coach", "league",
        "ball", "fans", "score", "striker", "tournament", "penalty", "pitch",
    ],
    "technology": [
        "software", "computer", "code", "server", "data", "developer",
        "network", "device", "program", "chip", "website", "security",
        "laptop", "database",
    ],
    "cooking": [
        "recipe", "kitchen", "chef", "oven", "garlic", "sauce", "bread",
        "soup", "vegetables", "pan", "herbs", "dinner", "butter", "pasta",
    ],
    "nature": [
        "forest", "river", "mountain", "tree", "wildlife", "lake", "trail",
        "bird", "valley", "meadow", "stream", "cliff", "garden", "season",
    ],
    "music": [
        "song", "guitar", "piano", "concert", "melody", "rhythm", "singer",
        "album", "violin", "stage", "chorus", "drums", "lyrics", "band",
    ],
}

#: Words shared by every document, carrying no topical signal.
BACKGROUND_WORDS: list[str] = [
    "morning", "people", "story", "day", "way", "thing", "place", "time",
    "group", "part", "point", "week",
]


@dataclass
class SyntheticCorpus:
    """A generated corpus together with its ground truth."""

    texts: list[str]
    tokenized: list[list[str]]
    #: Planted topic vocabularies, in topic order.
    planted_topics: list[list[str]]
    topic_names: list[str]
    #: Dominant (planted) topic index for each document.
    doc_topics: list[int]
    background_words: list[str]


def generate_synthetic_corpus(
    n_docs: int = 90,
    *,
    doc_length: int = 40,
    n_topics: int = 3,
    seed: int = 42,
    dominant_weight: float = 0.85,
    background_prob: float = 0.05,
    topics: dict[str, list[str]] | None = None,
) -> SyntheticCorpus:
    """Generate a corpus whose documents are drawn from planted topics.

    Each document has one dominant planted topic (documents are balanced
    across topics).  Every token is a background word with probability
    *background_prob*; otherwise it comes from the dominant topic with
    probability *dominant_weight*, or from a uniformly chosen other topic.
    Within a topic, words are sampled with decreasing (Zipf-like) weights so
    a few characteristic words dominate, as in real text.

    The same *seed* always produces the same corpus.
    """
    if n_docs < 1:
        raise ValueError("n_docs must be at least 1")
    if doc_length < 1:
        raise ValueError("doc_length must be at least 1")
    source = topics if topics is not None else PLANTED_TOPICS
    names = list(source)[:n_topics]
    if n_topics < 1 or len(names) < n_topics:
        raise ValueError(
            f"n_topics must be between 1 and {len(source)}, got {n_topics}"
        )
    if not 0.0 < dominant_weight <= 1.0:
        raise ValueError("dominant_weight must be in (0, 1]")
    if not 0.0 <= background_prob < 1.0:
        raise ValueError("background_prob must be in [0, 1)")

    rng = random.Random(seed)
    planted = [list(source[name]) for name in names]
    weights = [
        [1.0 / (rank + 1) ** 0.7 for rank in range(len(words))]
        for words in planted
    ]

    # Balanced dominant topics, shuffled so document order carries no signal.
    doc_topics = [i % n_topics for i in range(n_docs)]
    rng.shuffle(doc_topics)

    tokenized: list[list[str]] = []
    for dominant in doc_topics:
        doc: list[str] = []
        for _ in range(doc_length):
            roll = rng.random()
            if roll < background_prob:
                doc.append(rng.choice(BACKGROUND_WORDS))
                continue
            if n_topics == 1 or rng.random() < dominant_weight:
                topic = dominant
            else:
                others = [t for t in range(n_topics) if t != dominant]
                topic = rng.choice(others)
            doc.append(rng.choices(planted[topic], weights=weights[topic])[0])
        tokenized.append(doc)

    texts = [" ".join(doc) + "." for doc in tokenized]
    return SyntheticCorpus(
        texts=texts,
        tokenized=tokenized,
        planted_topics=planted,
        topic_names=names,
        doc_topics=doc_topics,
        background_words=list(BACKGROUND_WORDS),
    )
