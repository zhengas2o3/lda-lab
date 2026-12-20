"""Topic-coherence metrics.

Implements UMass coherence (Mimno et al., 2011), the standard intrinsic
metric that needs nothing but the training corpus: a topic is coherent when
its top words tend to co-occur in the same documents.

For a topic whose top words, in rank order, are ``w_1 ... w_M``::

    coherence = sum_{i=2..M} sum_{j<i} log( (D(w_i, w_j) + eps) / D(w_j) )

where ``D(w)`` is the number of documents containing ``w`` and ``D(w_i, w_j)``
the number containing both.  Scores are negative; values closer to zero mean
more coherent topics.
"""

from __future__ import annotations

import math
from typing import Sequence

__all__ = ["umass_coherence", "topic_coherences", "mean_coherence"]


def _doc_sets(encoded_docs: Sequence[Sequence[int]]) -> list[set[int]]:
    return [set(doc) for doc in encoded_docs]


def umass_coherence(
    top_word_ids: Sequence[int],
    encoded_docs: Sequence[Sequence[int]],
    *,
    epsilon: float = 1.0,
) -> float:
    """UMass coherence of one topic given its ranked top-word ids.

    A topic with fewer than two top words has coherence ``0.0`` by
    convention.  Words that never occur in the corpus contribute
    ``log(epsilon / D(w_j))`` terms rather than raising.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    words = list(top_word_ids)
    if len(words) < 2:
        return 0.0
    doc_sets = _doc_sets(encoded_docs)
    doc_freq = {w: sum(1 for s in doc_sets if w in s) for w in set(words)}
    score = 0.0
    for i in range(1, len(words)):
        for j in range(i):
            wi, wj = words[i], words[j]
            co = sum(1 for s in doc_sets if wi in s and wj in s)
            denom = doc_freq[wj]
            if denom == 0:
                continue
            score += math.log((co + epsilon) / denom)
    return score


def topic_coherences(
    topics_top_word_ids: Sequence[Sequence[int]],
    encoded_docs: Sequence[Sequence[int]],
    *,
    epsilon: float = 1.0,
) -> list[float]:
    """UMass coherence for each topic, in order."""
    # Compute document sets once and reuse them across topics by delegating
    # through a small closure-free path: umass_coherence is cheap for the
    # corpus sizes this tool targets, but avoid rebuilding sets per topic.
    doc_sets = _doc_sets(encoded_docs)
    results: list[float] = []
    for words in topics_top_word_ids:
        words = list(words)
        if len(words) < 2:
            results.append(0.0)
            continue
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        doc_freq = {w: sum(1 for s in doc_sets if w in s) for w in set(words)}
        score = 0.0
        for i in range(1, len(words)):
            for j in range(i):
                wi, wj = words[i], words[j]
                if doc_freq[wj] == 0:
                    continue
                co = sum(1 for s in doc_sets if wi in s and wj in s)
                score += math.log((co + epsilon) / doc_freq[wj])
        results.append(score)
    return results


def mean_coherence(
    topics_top_word_ids: Sequence[Sequence[int]],
    encoded_docs: Sequence[Sequence[int]],
    *,
    epsilon: float = 1.0,
) -> float:
    """Mean UMass coherence across topics (``0.0`` when there are none)."""
    scores = topic_coherences(topics_top_word_ids, encoded_docs, epsilon=epsilon)
    if not scores:
        return 0.0
    return sum(scores) / len(scores)
