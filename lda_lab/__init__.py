"""lda-lab: Latent Dirichlet Allocation topic modelling, pure stdlib.

Quick start::

    from lda_lab import LDAModel, DEMO_DOCUMENTS

    model = LDAModel(n_topics=3, seed=42).fit_texts(DEMO_DOCUMENTS)
    for topic, words in enumerate(model.all_top_words(5)):
        print(topic, [word for word, _ in words])
"""

from .coherence import mean_coherence, topic_coherences, umass_coherence
from .corpus import (
    DEMO_DOCUMENTS,
    STOPWORDS,
    Corpus,
    Vocabulary,
    build_corpus,
    build_vocabulary,
    load_texts,
    tokenize,
)
from .model import LDAModel
from .synthetic import (
    BACKGROUND_WORDS,
    PLANTED_TOPICS,
    SyntheticCorpus,
    generate_synthetic_corpus,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "LDAModel",
    "Corpus",
    "Vocabulary",
    "STOPWORDS",
    "DEMO_DOCUMENTS",
    "tokenize",
    "build_vocabulary",
    "build_corpus",
    "load_texts",
    "umass_coherence",
    "topic_coherences",
    "mean_coherence",
    "PLANTED_TOPICS",
    "BACKGROUND_WORDS",
    "SyntheticCorpus",
    "generate_synthetic_corpus",
]
