"""Latent Dirichlet Allocation via collapsed Gibbs sampling.

The model follows Blei, Ng & Jordan (2003).  Each document is a mixture of
``K`` topics (distribution ``theta``) and each topic is a distribution over
the vocabulary (``phi``).  Inference integrates out ``theta`` and ``phi``
and Gibbs-samples only the per-token topic assignments ``z``::

    p(z_i = k | rest)  ∝  (n_{d,k}^{-i} + alpha)
                           * (n_{k,w}^{-i} + beta) / (n_k^{-i} + V * beta)

where ``n_{d,k}`` counts tokens of document ``d`` assigned to topic ``k``,
``n_{k,w}`` counts assignments of word ``w`` to topic ``k``, ``n_k`` is the
total number of tokens assigned to topic ``k`` and ``V`` is the vocabulary
size.  ``alpha`` and ``beta`` are the symmetric Dirichlet priors on ``theta``
and ``phi``.

After a burn-in period, ``theta``/``phi`` estimates are averaged over
periodically collected samples, which is more stable than using the final
sample alone.  Everything is deterministic given ``seed``.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Sequence

from .corpus import Corpus, Vocabulary, build_corpus, tokenize

__all__ = ["LDAModel"]

_FORMAT = "lda-lab-model"
_FORMAT_VERSION = 1


def _sample_index(weights: Sequence[float], rng: random.Random) -> int:
    """Draw an index with probability proportional to *weights*."""
    total = sum(weights)
    if total <= 0:
        raise ValueError("sampling weights must sum to a positive value")
    threshold = rng.random() * total
    cumulative = 0.0
    for idx, weight in enumerate(weights):
        cumulative += weight
        if threshold < cumulative:
            return idx
    return len(weights) - 1  # floating-point guard


class LDAModel:
    """An LDA topic model trained by collapsed Gibbs sampling.

    Parameters
    ----------
    n_topics:
        Number of topics ``K``.
    alpha:
        Symmetric Dirichlet prior on document-topic distributions.
        Smaller values give sparser, more focused documents.
    beta:
        Symmetric Dirichlet prior on topic-word distributions.
        Smaller values give more focused topics.
    iterations:
        Number of full Gibbs sweeps over the corpus.
    burn_in:
        Sweeps discarded before sample averaging begins.
        ``None`` (default) uses ``iterations // 3``.
    thin:
        Collect an averaged sample every this many sweeps after burn-in.
    seed:
        Seed for the random number generator; training is fully
        deterministic for a given seed and corpus.
    """

    def __init__(
        self,
        n_topics: int = 3,
        *,
        alpha: float = 0.1,
        beta: float = 0.01,
        iterations: int = 300,
        burn_in: int | None = None,
        thin: int = 10,
        seed: int = 42,
    ) -> None:
        if n_topics < 1:
            raise ValueError("n_topics must be at least 1")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if beta <= 0:
            raise ValueError("beta must be positive")
        if iterations < 1:
            raise ValueError("iterations must be at least 1")
        if burn_in is None:
            burn_in = iterations // 3
        if not 0 <= burn_in < iterations:
            raise ValueError("burn_in must satisfy 0 <= burn_in < iterations")
        if thin < 1:
            raise ValueError("thin must be at least 1")
        self.n_topics = n_topics
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.iterations = iterations
        self.burn_in = burn_in
        self.thin = thin
        self.seed = seed

        # Fitted state (populated by fit()/load()).
        self.vocabulary_: Vocabulary | None = None
        self.theta_: list[list[float]] = []
        self.phi_: list[list[float]] = []
        self.assignments_: list[list[int]] = []
        self.n_doc_topic_: list[list[int]] = []
        self.n_topic_word_: list[list[int]] = []
        self.n_topic_: list[int] = []
        self.doc_lengths_: list[int] = []
        self.history_: list[dict[str, float]] = []
        self.n_samples_: int = 0
        self.corpus_: Corpus | None = None
        #: Stopwords excluded during training (for OOV reporting).
        self.stopwords_: frozenset[str] = frozenset()

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        encoded_docs: Sequence[Sequence[int]],
        vocabulary: Vocabulary | Sequence[str] | int | None = None,
    ) -> "LDAModel":
        """Train on documents encoded as lists of token ids.

        *vocabulary* may be a :class:`~lda_lab.corpus.Vocabulary`, a list of
        words, an integer vocabulary size, or ``None`` (inferred from the
        largest token id, with placeholder word names).
        """
        docs = [list(doc) for doc in encoded_docs]
        if not docs:
            raise ValueError("cannot fit LDA on zero documents")
        if sum(len(doc) for doc in docs) == 0:
            raise ValueError("cannot fit LDA: every document is empty")

        vocab = self._resolve_vocabulary(vocabulary, docs)
        vocab_size = len(vocab)
        if vocab_size == 0:
            raise ValueError("vocabulary is empty")
        for doc in docs:
            for token in doc:
                if not 0 <= token < vocab_size:
                    raise ValueError(
                        f"token id {token} outside vocabulary of size {vocab_size}"
                    )

        k_topics, alpha, beta = self.n_topics, self.alpha, self.beta
        rng = random.Random(self.seed)

        # Random initial assignments and the sufficient statistics.
        assignments: list[list[int]] = []
        n_doc_topic = [[0] * k_topics for _ in docs]
        n_topic_word = [[0] * vocab_size for _ in range(k_topics)]
        n_topic = [0] * k_topics
        for d, doc in enumerate(docs):
            doc_assignments = []
            for word in doc:
                topic = rng.randrange(k_topics)
                doc_assignments.append(topic)
                n_doc_topic[d][topic] += 1
                n_topic_word[topic][word] += 1
                n_topic[topic] += 1
            assignments.append(doc_assignments)

        theta_sum = [[0.0] * k_topics for _ in docs]
        phi_sum = [[0.0] * vocab_size for _ in range(k_topics)]
        n_samples = 0
        history: list[dict[str, float]] = []
        log_every = max(1, self.iterations // 10)

        def record(iteration: int) -> None:
            theta = self._theta_from_counts(n_doc_topic, docs)
            phi = self._phi_from_counts(n_topic_word, n_topic, vocab_size)
            loglik = self._log_likelihood(docs, theta, phi)
            total = sum(len(doc) for doc in docs)
            history.append(
                {
                    "iteration": float(iteration),
                    "log_likelihood": loglik,
                    "perplexity": math.exp(-loglik / total),
                }
            )

        record(0)
        v_beta = vocab_size * beta
        for iteration in range(1, self.iterations + 1):
            for d, doc in enumerate(docs):
                doc_counts = n_doc_topic[d]
                for i, word in enumerate(doc):
                    old = assignments[d][i]
                    doc_counts[old] -= 1
                    n_topic_word[old][word] -= 1
                    n_topic[old] -= 1
                    weights = [
                        (doc_counts[k] + alpha)
                        * (n_topic_word[k][word] + beta)
                        / (n_topic[k] + v_beta)
                        for k in range(k_topics)
                    ]
                    new = _sample_index(weights, rng)
                    assignments[d][i] = new
                    doc_counts[new] += 1
                    n_topic_word[new][word] += 1
                    n_topic[new] += 1

            if iteration > self.burn_in and (
                (iteration - self.burn_in) % self.thin == 0
                or iteration == self.iterations
            ):
                theta = self._theta_from_counts(n_doc_topic, docs)
                phi = self._phi_from_counts(n_topic_word, n_topic, vocab_size)
                for d in range(len(docs)):
                    row, acc = theta[d], theta_sum[d]
                    for k in range(k_topics):
                        acc[k] += row[k]
                for k in range(k_topics):
                    row, acc = phi[k], phi_sum[k]
                    for w in range(vocab_size):
                        acc[w] += row[w]
                n_samples += 1

            if iteration % log_every == 0 or iteration == self.iterations:
                record(iteration)

        if n_samples == 0:  # pragma: no cover - guarded by burn_in validation
            theta = self._theta_from_counts(n_doc_topic, docs)
            phi = self._phi_from_counts(n_topic_word, n_topic, vocab_size)
            n_samples = 1
            theta_sum, phi_sum = theta, phi

        self.vocabulary_ = vocab
        self.theta_ = [[v / n_samples for v in row] for row in theta_sum]
        self.phi_ = [[v / n_samples for v in row] for row in phi_sum]
        self.assignments_ = assignments
        self.n_doc_topic_ = n_doc_topic
        self.n_topic_word_ = n_topic_word
        self.n_topic_ = n_topic
        self.doc_lengths_ = [len(doc) for doc in docs]
        self.history_ = history
        self.n_samples_ = n_samples
        return self

    def fit_corpus(self, corpus: Corpus) -> "LDAModel":
        """Train on a :class:`~lda_lab.corpus.Corpus`."""
        self.corpus_ = corpus
        self.stopwords_ = corpus.stopwords
        return self.fit(corpus.encoded, corpus.vocabulary)

    def fit_texts(self, texts: Sequence[str], **corpus_kwargs) -> "LDAModel":
        """Tokenise *texts*, build a vocabulary and train.

        Extra keyword arguments are forwarded to
        :func:`lda_lab.corpus.build_corpus` (``min_df``, ``max_df``,
        ``stopwords``, ``max_vocab``, ``min_length``).  The built corpus is
        available afterwards as ``model.corpus_``.
        """
        corpus = build_corpus(texts, **corpus_kwargs)
        return self.fit_corpus(corpus)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _resolve_vocabulary(vocabulary, docs) -> Vocabulary:
        if isinstance(vocabulary, Vocabulary):
            return vocabulary
        if isinstance(vocabulary, int):
            return Vocabulary(words=[f"w{i}" for i in range(vocabulary)])
        if vocabulary is not None:
            return Vocabulary(words=list(vocabulary))
        size = max((max(doc) for doc in docs if doc), default=-1) + 1
        return Vocabulary(words=[f"w{i}" for i in range(size)])

    def _theta_from_counts(self, n_doc_topic, docs) -> list[list[float]]:
        k_topics, alpha = self.n_topics, self.alpha
        return [
            [
                (n_doc_topic[d][k] + alpha) / (len(doc) + k_topics * alpha)
                for k in range(k_topics)
            ]
            for d, doc in enumerate(docs)
        ]

    def _phi_from_counts(self, n_topic_word, n_topic, vocab_size):
        beta = self.beta
        return [
            [
                (n_topic_word[k][w] + beta) / (n_topic[k] + vocab_size * beta)
                for w in range(vocab_size)
            ]
            for k in range(self.n_topics)
        ]

    @property
    def is_fitted(self) -> bool:
        return self.vocabulary_ is not None and bool(self.phi_)

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("model is not fitted yet; call fit() or load()")

    @property
    def vocab_size(self) -> int:
        self._check_fitted()
        assert self.vocabulary_ is not None
        return len(self.vocabulary_)

    @property
    def perplexity_history_(self) -> list[float]:
        """Training perplexity recorded during fitting (iteration 0 first)."""
        return [entry["perplexity"] for entry in self.history_]

    @property
    def log_likelihood_history_(self) -> list[float]:
        """Training log-likelihood recorded during fitting."""
        return [entry["log_likelihood"] for entry in self.history_]

    # ------------------------------------------------------------ inspection
    def top_word_ids(self, topic: int, n: int = 10) -> list[int]:
        """Ids of the *n* most probable words of *topic*, best first."""
        self._check_fitted()
        if not 0 <= topic < self.n_topics:
            raise IndexError(f"topic {topic} out of range")
        if n < 1:
            raise ValueError("n must be at least 1")
        row = self.phi_[topic]
        order = sorted(range(len(row)), key=lambda w: (-row[w], w))
        return order[:n]

    def top_words(self, topic: int, n: int = 10) -> list[tuple[str, float]]:
        """The *n* most probable words of *topic* with their probabilities."""
        self._check_fitted()
        assert self.vocabulary_ is not None
        return [
            (self.vocabulary_.word_of(w), self.phi_[topic][w])
            for w in self.top_word_ids(topic, n)
        ]

    def all_top_words(self, n: int = 10) -> list[list[tuple[str, float]]]:
        """Top words for every topic, in topic order."""
        return [self.top_words(topic, n) for topic in range(self.n_topics)]

    def dominant_topic(self, doc_index: int) -> int:
        """Most probable topic of training document *doc_index*."""
        self._check_fitted()
        if not 0 <= doc_index < len(self.theta_):
            raise IndexError(f"document {doc_index} out of range")
        row = self.theta_[doc_index]
        return max(range(len(row)), key=lambda k: row[k])

    def dominant_topics(self) -> list[int]:
        """Most probable topic of every training document."""
        return [self.dominant_topic(d) for d in range(len(self.theta_))]

    # -------------------------------------------------------------- inference
    def _encode_input(self, document) -> list[int]:
        """Accept raw text, tokens or token ids; return in-vocabulary ids."""
        self._check_fitted()
        assert self.vocabulary_ is not None
        if isinstance(document, str):
            return self.vocabulary_.encode(tokenize(document))
        items = list(document)
        if all(isinstance(item, int) for item in items):
            for token in items:
                if not 0 <= token < len(self.vocabulary_):
                    raise ValueError(f"token id {token} outside vocabulary")
            return items
        return self.vocabulary_.encode([str(item).lower() for item in items])

    def infer(
        self,
        document,
        *,
        iterations: int = 100,
        burn_in: int | None = None,
        seed: int | None = None,
    ) -> list[float]:
        """Fold-in inference: estimate ``theta`` for a new document.

        ``phi`` stays fixed at its trained value and only the new
        document's topic assignments are Gibbs-sampled::

            p(z_i = k | rest) ∝ (n_{d,k}^{-i} + alpha) * phi[k][w_i]

        *document* may be raw text, a list of tokens or a list of token
        ids.  Out-of-vocabulary words are ignored; a document with no
        in-vocabulary words gets the uniform distribution.
        """
        self._check_fitted()
        if iterations < 1:
            raise ValueError("iterations must be at least 1")
        if burn_in is None:
            burn_in = iterations // 3
        if not 0 <= burn_in < iterations:
            raise ValueError("burn_in must satisfy 0 <= burn_in < iterations")
        doc = self._encode_input(document)
        k_topics, alpha = self.n_topics, self.alpha
        if not doc:
            return [1.0 / k_topics] * k_topics

        rng = random.Random(self.seed + 12345 if seed is None else seed)
        assignments = [rng.randrange(k_topics) for _ in doc]
        counts = [0] * k_topics
        for topic in assignments:
            counts[topic] += 1

        theta_sum = [0.0] * k_topics
        n_samples = 0
        for iteration in range(1, iterations + 1):
            for i, word in enumerate(doc):
                old = assignments[i]
                counts[old] -= 1
                weights = [
                    (counts[k] + alpha) * self.phi_[k][word]
                    for k in range(k_topics)
                ]
                new = _sample_index(weights, rng)
                assignments[i] = new
                counts[new] += 1
            if iteration > burn_in:
                denom = len(doc) + k_topics * alpha
                for k in range(k_topics):
                    theta_sum[k] += (counts[k] + alpha) / denom
                n_samples += 1
        return [v / n_samples for v in theta_sum]

    def infer_many(
        self, documents: Sequence, **infer_kwargs
    ) -> list[list[float]]:
        """Fold-in inference for several documents (seeds vary per document)."""
        base_seed = infer_kwargs.pop("seed", None)
        results = []
        for idx, document in enumerate(documents):
            seed = None if base_seed is None else base_seed + idx
            if seed is None:
                # Keep documents independent while staying deterministic.
                seed = self.seed + 12345 + idx
            results.append(self.infer(document, seed=seed, **infer_kwargs))
        return results

    # ------------------------------------------------------------- evaluation
    @staticmethod
    def _log_likelihood(docs, theta, phi) -> float:
        total = 0.0
        for d, doc in enumerate(docs):
            theta_d = theta[d]
            for word in doc:
                prob = sum(theta_d[k] * phi[k][word] for k in range(len(theta_d)))
                total += math.log(max(prob, 1e-300))
        return total

    def log_likelihood(
        self,
        encoded_docs: Sequence[Sequence[int]],
        thetas: Sequence[Sequence[float]] | None = None,
    ) -> float:
        """Log-likelihood of encoded documents under the model.

        When *thetas* is omitted, the training ``theta`` is used if the
        number of documents matches the training set; otherwise each
        document is folded in with :meth:`infer` (held-out evaluation).
        """
        self._check_fitted()
        docs = [list(doc) for doc in encoded_docs]
        if thetas is None:
            if len(docs) == len(self.theta_):
                thetas = self.theta_
            else:
                thetas = self.infer_many(docs)
        if len(thetas) != len(docs):
            raise ValueError("thetas must have one row per document")
        return self._log_likelihood(docs, [list(t) for t in thetas], self.phi_)

    def perplexity(
        self,
        encoded_docs: Sequence[Sequence[int]],
        thetas: Sequence[Sequence[float]] | None = None,
    ) -> float:
        """Perplexity ``exp(-loglik / N)``; lower is better.

        A uniform model over a vocabulary of size ``V`` has perplexity
        exactly ``V``, which is a useful baseline.
        """
        docs = [list(doc) for doc in encoded_docs]
        total = sum(len(doc) for doc in docs)
        if total == 0:
            raise ValueError("perplexity is undefined for empty documents")
        return math.exp(-self.log_likelihood(docs, thetas) / total)

    def held_out_perplexity(
        self, encoded_docs: Sequence[Sequence[int]], **infer_kwargs
    ) -> float:
        """Perplexity on unseen documents via fold-in inference."""
        docs = [list(doc) for doc in encoded_docs]
        thetas = self.infer_many(docs, **infer_kwargs)
        return self.perplexity(docs, thetas)

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        """Serialise the fitted model to a JSON-compatible dict."""
        self._check_fitted()
        assert self.vocabulary_ is not None
        return {
            "format": _FORMAT,
            "version": _FORMAT_VERSION,
            "hyperparameters": {
                "n_topics": self.n_topics,
                "alpha": self.alpha,
                "beta": self.beta,
                "iterations": self.iterations,
                "burn_in": self.burn_in,
                "thin": self.thin,
                "seed": self.seed,
            },
            "vocabulary": list(self.vocabulary_.words),
            "phi": self.phi_,
            "theta": self.theta_,
            "doc_lengths": self.doc_lengths_,
            "assignments": self.assignments_,
            "n_doc_topic": self.n_doc_topic_,
            "n_topic_word": self.n_topic_word_,
            "n_topic": self.n_topic_,
            "history": self.history_,
            "n_samples": self.n_samples_,
            "stopwords": sorted(self.stopwords_),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LDAModel":
        """Rebuild a model from :meth:`to_dict` output."""
        if data.get("format") != _FORMAT:
            raise ValueError("not an lda-lab model file")
        if data.get("version") != _FORMAT_VERSION:
            raise ValueError(f"unsupported model version: {data.get('version')!r}")
        params = data["hyperparameters"]
        model = cls(
            n_topics=params["n_topics"],
            alpha=params["alpha"],
            beta=params["beta"],
            iterations=params["iterations"],
            burn_in=params["burn_in"],
            thin=params["thin"],
            seed=params["seed"],
        )
        words = list(data["vocabulary"])
        phi = [[float(v) for v in row] for row in data["phi"]]
        if len(phi) != model.n_topics or any(len(row) != len(words) for row in phi):
            raise ValueError("phi shape does not match n_topics/vocabulary")
        model.vocabulary_ = Vocabulary(words=words)
        model.phi_ = phi
        model.theta_ = [[float(v) for v in row] for row in data.get("theta", [])]
        model.doc_lengths_ = list(data.get("doc_lengths", []))
        model.assignments_ = [list(row) for row in data.get("assignments", [])]
        model.n_doc_topic_ = [list(row) for row in data.get("n_doc_topic", [])]
        model.n_topic_word_ = [list(row) for row in data.get("n_topic_word", [])]
        model.n_topic_ = list(data.get("n_topic", []))
        model.history_ = list(data.get("history", []))
        model.n_samples_ = int(data.get("n_samples", 0))
        model.stopwords_ = frozenset(data.get("stopwords", []))
        return model

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Save the fitted model as JSON; returns the path written."""
        target = Path(path)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "LDAModel":
        """Load a model previously written by :meth:`save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        state = "fitted" if self.is_fitted else "unfitted"
        return (
            f"LDAModel(n_topics={self.n_topics}, alpha={self.alpha}, "
            f"beta={self.beta}, iterations={self.iterations}, "
            f"seed={self.seed}, {state})"
        )
