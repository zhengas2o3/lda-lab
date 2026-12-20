"""Tests for UMass coherence and the synthetic corpus generator."""

import math
import unittest

from lda_lab import (
    LDAModel,
    build_corpus,
    generate_synthetic_corpus,
    mean_coherence,
    topic_coherences,
    umass_coherence,
)


class TestUMassCoherence(unittest.TestCase):
    # Tiny corpus where coherence can be computed by hand.
    # Docs: {0,1}, {0,1}, {0,2}, {3}
    # D(0)=3, D(1)=2, D(2)=1; D(0,1)=2, D(0,2)=1, D(1,2)=0.
    DOCS = [[0, 1], [0, 1], [0, 2], [3]]

    def test_hand_computed_value(self):
        # Topic [0, 1, 2]: pairs (1,0), (2,0), (2,1)
        # log((2+1)/3) + log((1+1)/3) + log((0+1)/2)
        expected = math.log(3 / 3) + math.log(2 / 3) + math.log(1 / 2)
        self.assertAlmostEqual(
            umass_coherence([0, 1, 2], self.DOCS), expected, places=12
        )

    def test_cooccurring_words_score_higher(self):
        together = umass_coherence([0, 1], self.DOCS)
        apart = umass_coherence([1, 3], self.DOCS)  # never co-occur
        self.assertGreater(together, apart)

    def test_single_word_topic_is_zero(self):
        self.assertEqual(umass_coherence([0], self.DOCS), 0.0)
        self.assertEqual(umass_coherence([], self.DOCS), 0.0)

    def test_epsilon_must_be_positive(self):
        with self.assertRaises(ValueError):
            umass_coherence([0, 1], self.DOCS, epsilon=0)

    def test_unseen_word_does_not_crash(self):
        score = umass_coherence([0, 99], self.DOCS)
        self.assertTrue(math.isfinite(score))

    def test_topic_coherences_and_mean(self):
        scores = topic_coherences([[0, 1], [1, 3]], self.DOCS)
        self.assertEqual(len(scores), 2)
        self.assertAlmostEqual(
            mean_coherence([[0, 1], [1, 3]], self.DOCS),
            sum(scores) / 2,
            places=12,
        )
        self.assertEqual(mean_coherence([], self.DOCS), 0.0)

    def test_learned_topics_more_coherent_than_random_words(self):
        synthetic = generate_synthetic_corpus(
            n_docs=60, doc_length=30, n_topics=3, seed=42
        )
        corpus = build_corpus(synthetic.texts, stopwords=None)
        model = LDAModel(n_topics=3, iterations=120, seed=42).fit_corpus(corpus)
        learned = [model.top_word_ids(k, 8) for k in range(3)]
        # A "topic" mixing the top word of each learned topic round-robin
        # should be far less coherent.
        scrambled = [[learned[k % 3][k // 3] for k in range(8)]]
        self.assertGreater(
            mean_coherence(learned, corpus.encoded),
            mean_coherence(scrambled, corpus.encoded),
        )


class TestSyntheticCorpus(unittest.TestCase):
    def test_deterministic_given_seed(self):
        first = generate_synthetic_corpus(n_docs=20, seed=5)
        second = generate_synthetic_corpus(n_docs=20, seed=5)
        self.assertEqual(first.texts, second.texts)
        self.assertEqual(first.doc_topics, second.doc_topics)

    def test_different_seed_differs(self):
        first = generate_synthetic_corpus(n_docs=20, seed=5)
        second = generate_synthetic_corpus(n_docs=20, seed=6)
        self.assertNotEqual(first.texts, second.texts)

    def test_shape_and_balance(self):
        corpus = generate_synthetic_corpus(n_docs=90, doc_length=25, n_topics=3)
        self.assertEqual(len(corpus.texts), 90)
        self.assertTrue(all(len(doc) == 25 for doc in corpus.tokenized))
        for topic in range(3):
            self.assertEqual(corpus.doc_topics.count(topic), 30)

    def test_tokens_come_from_planted_or_background(self):
        corpus = generate_synthetic_corpus(n_docs=30, n_topics=3, seed=1)
        allowed = set(corpus.background_words)
        for words in corpus.planted_topics:
            allowed.update(words)
        for doc in corpus.tokenized:
            self.assertTrue(set(doc) <= allowed)

    def test_dominant_topic_words_dominate(self):
        corpus = generate_synthetic_corpus(
            n_docs=60, doc_length=40, n_topics=3, seed=42
        )
        for doc, dominant in zip(corpus.tokenized, corpus.doc_topics):
            planted = set(corpus.planted_topics[dominant])
            fraction = sum(1 for tok in doc if tok in planted) / len(doc)
            self.assertGreater(fraction, 0.5)

    def test_pure_documents_when_dominant_weight_one(self):
        corpus = generate_synthetic_corpus(
            n_docs=15,
            doc_length=20,
            n_topics=3,
            seed=2,
            dominant_weight=1.0,
            background_prob=0.0,
        )
        for doc, dominant in zip(corpus.tokenized, corpus.doc_topics):
            self.assertTrue(set(doc) <= set(corpus.planted_topics[dominant]))

    def test_custom_topics(self):
        corpus = generate_synthetic_corpus(
            n_docs=10,
            n_topics=2,
            topics={"alpha": ["apple", "ant"], "beta": ["bear", "bee"]},
            background_prob=0.0,
        )
        self.assertEqual(corpus.topic_names, ["alpha", "beta"])
        self.assertEqual(corpus.planted_topics[0], ["apple", "ant"])

    def test_invalid_arguments_raise(self):
        for kwargs in (
            {"n_docs": 0},
            {"doc_length": 0},
            {"n_topics": 0},
            {"n_topics": 99},
            {"dominant_weight": 0},
            {"dominant_weight": 1.5},
            {"background_prob": 1.0},
            {"background_prob": -0.1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    generate_synthetic_corpus(**kwargs)


if __name__ == "__main__":
    unittest.main()
