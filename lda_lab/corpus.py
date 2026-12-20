"""Tokenisation, vocabulary construction and corpus loading.

Everything in this module uses only the Python standard library.  A corpus is
represented in the simplest form that collapsed Gibbs sampling needs: each
document is a list of integer token ids into a shared :class:`Vocabulary`.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "STOPWORDS",
    "Vocabulary",
    "Corpus",
    "tokenize",
    "build_vocabulary",
    "build_corpus",
    "load_texts",
    "DEMO_DOCUMENTS",
]

#: A small built-in English stopword list.  It is deliberately short: topic
#: models are usually hurt more by aggressive stopword removal (which can
#: delete domain vocabulary) than by a few surviving function words, and the
#: document-frequency filters in :func:`build_vocabulary` remove the rest.
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by could did do does doing down
    during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself just me more
    most my nor not now of off on once only or other our ours out over own
    same she should so some such than that the their theirs them themselves
    then there these they this those through to too under until up very was
    we were what when where which while who whom why will with would you your
    yours yourself yourselves
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(
    text: str,
    *,
    lowercase: bool = True,
    min_length: int = 2,
    stopwords: Iterable[str] | None = None,
) -> list[str]:
    """Split *text* into word tokens.

    Tokens are alphabetic sequences (an internal apostrophe is kept, so
    ``"don't"`` stays one token).  Digits and punctuation act as separators.
    When *lowercase* is true (the default) the text is lower-cased first, so
    ``"Goal"`` and ``"goal"`` map to the same token.  Tokens shorter than
    *min_length* and tokens present in *stopwords* are dropped.

    >>> tokenize("The quick, brown fox!")
    ['the', 'quick', 'brown', 'fox']
    >>> tokenize("The quick fox", stopwords=STOPWORDS)
    ['quick', 'fox']
    """
    if min_length < 1:
        raise ValueError("min_length must be at least 1")
    source = text.lower() if lowercase else text
    pattern = _TOKEN_RE if lowercase else re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
    blocked = set(stopwords) if stopwords is not None else set()
    return [
        tok
        for tok in pattern.findall(source)
        if len(tok) >= min_length and tok not in blocked
    ]


@dataclass
class Vocabulary:
    """A word <-> id mapping plus corpus statistics for each word."""

    words: list[str]
    doc_freq: dict[str, int] = field(default_factory=dict)
    term_freq: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._word_to_id = {word: idx for idx, word in enumerate(self.words)}
        if len(self._word_to_id) != len(self.words):
            raise ValueError("vocabulary contains duplicate words")

    def __len__(self) -> int:
        return len(self.words)

    def __contains__(self, word: str) -> bool:
        return word in self._word_to_id

    def __iter__(self):
        return iter(self.words)

    @property
    def word_to_id(self) -> dict[str, int]:
        """Mapping from word to its integer id (a copy)."""
        return dict(self._word_to_id)

    def id_of(self, word: str) -> int | None:
        """Return the id of *word*, or ``None`` if it is out of vocabulary."""
        return self._word_to_id.get(word)

    def word_of(self, token_id: int) -> str:
        """Return the word for *token_id*."""
        if not 0 <= token_id < len(self.words):
            raise IndexError(f"token id {token_id} out of range")
        return self.words[token_id]

    def encode(self, tokens: Sequence[str]) -> list[int]:
        """Encode tokens as ids, silently dropping out-of-vocabulary words."""
        lookup = self._word_to_id
        return [lookup[tok] for tok in tokens if tok in lookup]

    def decode(self, token_ids: Sequence[int]) -> list[str]:
        """Decode token ids back to words."""
        return [self.words[i] for i in token_ids]

    def count_oov(self, tokens: Sequence[str]) -> int:
        """How many of *tokens* are not in this vocabulary."""
        return sum(1 for tok in tokens if tok not in self._word_to_id)


def _df_threshold(value: int | float, n_docs: int, name: str) -> float:
    """Resolve a document-frequency bound to an absolute document count.

    Integers are absolute counts; floats in ``(0, 1]`` are fractions of the
    number of documents (the scikit-learn convention).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int count or a float fraction")
    if isinstance(value, float):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{name} as a float must be in (0, 1], got {value}")
        return value * n_docs
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return float(value)


def build_vocabulary(
    tokenized_docs: Sequence[Sequence[str]],
    *,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    stopwords: Iterable[str] | None = None,
    max_vocab: int | None = None,
) -> Vocabulary:
    """Build a :class:`Vocabulary` from already-tokenised documents.

    Words are kept when their document frequency is at least *min_df* and at
    most *max_df* (ints are absolute counts, floats are fractions of the
    document count) and they are not in *stopwords*.  If *max_vocab* is set,
    only the most frequent words survive (ties broken alphabetically, so the
    result is deterministic).  Ids are assigned in alphabetical order.
    """
    n_docs = len(tokenized_docs)
    if n_docs == 0:
        raise ValueError("cannot build a vocabulary from zero documents")
    if max_vocab is not None and max_vocab < 1:
        raise ValueError("max_vocab must be at least 1")
    low = _df_threshold(min_df, n_docs, "min_df")
    high = _df_threshold(max_df, n_docs, "max_df")
    if low > high:
        raise ValueError(f"min_df ({min_df!r}) exceeds max_df ({max_df!r})")
    blocked = set(stopwords) if stopwords is not None else set()

    doc_freq: Counter[str] = Counter()
    term_freq: Counter[str] = Counter()
    for doc in tokenized_docs:
        term_freq.update(doc)
        doc_freq.update(set(doc))

    kept = [
        word
        for word, df in doc_freq.items()
        if word not in blocked and low <= df <= high
    ]
    if max_vocab is not None and len(kept) > max_vocab:
        kept.sort(key=lambda w: (-term_freq[w], w))
        kept = kept[:max_vocab]
    kept.sort()
    return Vocabulary(
        words=kept,
        doc_freq={w: doc_freq[w] for w in kept},
        term_freq={w: term_freq[w] for w in kept},
    )


@dataclass
class Corpus:
    """Tokenised documents, their vocabulary and the encoded documents."""

    texts: list[str]
    tokenized: list[list[str]]
    vocabulary: Vocabulary
    encoded: list[list[int]]
    #: Stopwords excluded from the vocabulary (empty when none were used).
    stopwords: frozenset[str] = frozenset()

    @property
    def n_docs(self) -> int:
        return len(self.encoded)

    @property
    def n_tokens(self) -> int:
        return sum(len(doc) for doc in self.encoded)

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    def non_empty(self) -> list[list[int]]:
        """Encoded documents that contain at least one in-vocabulary token."""
        return [doc for doc in self.encoded if doc]


def build_corpus(
    texts: Sequence[str],
    *,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    stopwords: Iterable[str] | None = STOPWORDS,
    max_vocab: int | None = None,
    min_length: int = 2,
) -> Corpus:
    """Tokenise *texts*, build a vocabulary and encode every document.

    By default the built-in :data:`STOPWORDS` are removed; pass
    ``stopwords=None`` to keep every word, or an iterable of your own words.
    Documents that end up empty are kept (as empty lists) so document indices
    always line up with the input order.
    """
    texts = list(texts)
    if not texts:
        raise ValueError("cannot build a corpus from zero documents")
    # Stopwords are applied once, at vocabulary level, so that the tokenised
    # documents still show what the raw text contained.
    tokenized = [tokenize(text, min_length=min_length) for text in texts]
    vocabulary = build_vocabulary(
        tokenized,
        min_df=min_df,
        max_df=max_df,
        stopwords=stopwords,
        max_vocab=max_vocab,
    )
    if len(vocabulary) == 0:
        raise ValueError(
            "vocabulary is empty after filtering; relax min_df/max_df "
            "or check the stopword list"
        )
    encoded = [vocabulary.encode(doc) for doc in tokenized]
    return Corpus(
        texts=texts,
        tokenized=tokenized,
        vocabulary=vocabulary,
        encoded=encoded,
        stopwords=frozenset(stopwords) if stopwords is not None else frozenset(),
    )


def load_texts(path: str | os.PathLike[str]) -> list[str]:
    """Load documents from a text file or a directory of ``.txt`` files.

    * A file: one document per non-empty line.
    * A directory: one document per ``*.txt`` file (sorted by file name);
      the whole file content is the document.
    """
    target = Path(path)
    if target.is_dir():
        files = sorted(target.glob("*.txt"))
        if not files:
            raise ValueError(f"no .txt files found in directory {target}")
        return [f.read_text(encoding="utf-8").strip() for f in files]
    if target.is_file():
        lines = target.read_text(encoding="utf-8").splitlines()
        docs = [line.strip() for line in lines if line.strip()]
        if not docs:
            raise ValueError(f"no documents found in {target}")
        return docs
    raise FileNotFoundError(f"no such file or directory: {target}")


#: A small invented demo corpus: 30 short documents about sport, technology
#: and cooking.  All text was written for this project; it contains no real
#: or personal data.  It is large enough for LDA with three topics to find
#: the three themes, which makes it handy for the ``demo`` command and tests.
DEMO_DOCUMENTS: list[str] = [
    # Sport
    "The striker scored a late goal and the football team celebrated the match victory with their fans in the stadium.",
    "The coach praised the goalkeeper after the match, saying the defence and the midfield protected the goal brilliantly.",
    "In the final minute of the football match the captain kicked the ball past the goalkeeper to score the winning goal.",
    "The tennis player won the tournament final after a long match, serving powerful shots across the court.",
    "Fans filled the stadium to watch the football team play, cheering every goal the striker scored during the match.",
    "The coach changed the team tactics at half time and the players pressed the ball higher up the pitch.",
    "A brilliant goal from the young striker decided the match and sent the football fans into celebration.",
    "The goalkeeper saved the penalty kick and the whole team rushed to celebrate with the travelling fans.",
    "Training focused on passing the ball quickly, shooting at goal, and keeping the team shape during the match.",
    "The football league title race tightened after the team won the match with two goals from their star player.",
    # Technology
    "The software engineer fixed the bug in the code and deployed the updated program to the server.",
    "A new computer chip makes the laptop faster, and the software runs smoothly on the upgraded hardware.",
    "The developer wrote code for the mobile app and tested the software on several phones and computers.",
    "Data from the server shows the website traffic grew after the software update improved page speed.",
    "The engineer designed a computer network so every device in the office could share data securely.",
    "Programmers use version control to track code changes and collaborate on large software projects.",
    "The smartphone camera uses clever software to process image data and produce sharper photos.",
    "A security update patched the software vulnerability and protected user data stored on the server.",
    "The startup built a cloud platform where developers deploy code and monitor server performance.",
    "Machine learning software analyses data on powerful computers to recognise patterns in images and text.",
    # Cooking
    "The chef seasoned the soup with herbs and spices, then simmered the vegetables slowly in the pot.",
    "Fresh bread from the oven filled the kitchen with a warm smell as the cook prepared dinner.",
    "The recipe calls for garlic, onions and tomatoes cooked in olive oil before adding the pasta.",
    "She baked a chocolate cake for dessert and served it with cream and fresh strawberries.",
    "The cook chopped vegetables for the salad and dressed them with lemon juice and olive oil.",
    "A good knife and a hot pan help the chef sear the fish and keep the skin crisp.",
    "The kitchen smelled of roasted garlic and herbs while the chicken cooked slowly in the oven.",
    "He tasted the soup, added salt and pepper, and let the flavours blend before serving dinner.",
    "The baker kneaded the dough, left the bread to rise, and baked it until the crust turned golden.",
    "For the sauce, melt butter in a pan, stir in cream and cheese, and pour it over the pasta.",
]
