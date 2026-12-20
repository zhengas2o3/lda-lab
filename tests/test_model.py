"""Tests for the LDA model: Gibbs sampling, inference and persistence."""

import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path

from lda_lab import LDAModel, build_corpus, generate_synthetic_corpus
from lda_lab.corpus import DEMO_DOCUMENTS


def train_synthetic(iterations=150, seed=42, **kwargs):
    """Train on the seeded planted-topic corpus used across tests."""
    synthetic = generate_synthetic_corpus(
        n_docs=60, doc_length=30, n_topics=3, seed=42
    )
    corpus = build_corpus(synthetic.texts, stopwords=None)
    model = LDAModel(n_topics=3, iterations=iterations, seed=seed, **kwargs)
    model.fit_corpus(corpus)
    return synthetic, corpus, model


class TestHyperparameterValidation(unittest.TestCase):
    def test_invalid_values_raise(self):
        for kwargs in (
            {"n_topics": 0},
            {"alpha": 0},
            {"alpha": -1},
            {"beta": 0},
            {"iterations": 0},
            {"burn_in": 300},
            {"burn_in": -1},
            {"thin": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    LDAModel(**kwargs)

    def test_default_burn_in_is_third_of_iterations(self):
        self.assertEqual(LDAModel(iterations=300).burn_in, 100)
        self.assertEqual(LDAModel(iterations=90, burn_in=0).burn_in, 0)

    def test_unfitted_model_raises(self):
        model = LDAModel()
        self.assertFalse(model.is_fitted)
        with self.assertRaises(RuntimeError):
            model.top_words(0)
        with self.assertRaises(RuntimeError):
            model.infer("some text here")


class TestFitInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.synthetic, cls.corpus, cls.model = train_synthetic()

    def test_theta_rows_sum_to_one(self):
        for row in self.model.theta_:
            self.assertAlmostEqual(sum(row), 1.0, places=9)
            self.assertTrue(all(0.0 < p < 1.0 for p in row))

    def test_phi_rows_sum_to_one(self):
        for row in self.model.phi_:
            self.assertAlmostEqual(sum(row), 1.0, places=9)
            self.assertTrue(all(p > 0 for p in row))

    def test_shapes(self):
        self.assertEqual(len(self.model.theta_), 60)
        self.assertTrue(all(len(row) == 3 for row in self.model.theta_))
        self.assertEqual(len(self.model.phi_), 3)
        self.assertTrue(
            all(len(row) == self.corpus.vocab_size for row in self.model.phi_)
        )

    def test_gibbs_counts_invariant(self):
        # Every token is assigned to exactly one topic, in every view.
        total = self.corpus.n_tokens
        self.assertEqual(sum(self.model.n_topic_), total)
        self.assertEqual(
            sum(sum(row) for row in self.model.n_doc_topic_), total
        )
        self.assertEqual(
            sum(sum(row) for row in self.model.n_topic_word_), total
        )
        for d, doc in enumerate(self.corpus.encoded):
            self.assertEqual(sum(self.model.n_doc_topic_[d]), len(doc))
            self.assertEqual(len(self.model.assignments_[d]), len(doc))
        for k in range(3):
            self.assertEqual(
                sum(self.model.n_topic_word_[k]), self.model.n_topic_[k]
            )

    def test_assignments_match_counts(self):
        recount = [[0] * 3 for _ in self.corpus.encoded]
        for d, doc_assignments in enumerate(self.model.assignments_):
            for topic in doc_assignments:
                recount[d][topic] += 1
        self.assertEqual(recount, self.model.n_doc_topic_)

    def test_deterministic_given_seed(self):
        _, _, again = train_synthetic()
        self.assertEqual(self.model.theta_, again.theta_)
        self.assertEqual(self.model.phi_, again.phi_)
        self.assertEqual(self.model.assignments_, again.assignments_)

    def test_different_seed_usually_differs(self):
        _, _, other = train_synthetic(seed=7)
        self.assertNotEqual(self.model.assignments_, other.assignments_)

    def test_samples_collected_after_burn_in(self):
        self.assertGreater(self.model.n_samples_, 1)

    def test_history_recorded(self):
        history = self.model.history_
        self.assertEqual(history[0]["iteration"], 0)
        self.assertEqual(history[-1]["iteration"], 150)
        self.assertEqual(len(self.model.perplexity_history_), len(history))


class TestPlantedTopicRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.synthetic, cls.corpus, cls.model = train_synthetic()

    def test_top_words_recover_planted_topics(self):
        # Each learned topic's top 10 words should be (almost) exactly one
        # planted topic's vocabulary, and the three topics must cover three
        # different planted topics.
        planted = [set(words) for words in self.synthetic.planted_topics]
        matched = set()
        for k in range(3):
            top = {word for word, _ in self.model.top_words(k, 10)}
            overlaps = [len(top & p) for p in planted]
            best = max(range(3), key=lambda i: overlaps[i])
            self.assertGreaterEqual(overlaps[best], 9)
            matched.add(best)
        self.assertEqual(matched, {0, 1, 2})

    def test_dominant_topics_match_planted_labels(self):
        predicted = self.model.dominant_topics()
        truth = self.synthetic.doc_topics
        best_accuracy = max(
            sum(1 for pred, true in zip(predicted, truth) if perm[pred] == true)
            / len(truth)
            for perm in itertools.permutations(range(3))
        )
        self.assertGreaterEqual(best_accuracy, 0.95)

    def test_theta_is_concentrated(self):
        # Documents are 85% one topic, so theta should be peaked.
        peaks = [max(row) for row in self.model.theta_]
        self.assertGreater(sum(peaks) / len(peaks), 0.8)


class TestPerplexity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.synthetic, cls.corpus, cls.model = train_synthetic()

    def test_perplexity_below_uniform_baseline(self):
        perplexity = self.model.perplexity(self.corpus.encoded)
        self.assertLess(perplexity, self.corpus.vocab_size)
        self.assertGreater(perplexity, 1.0)

    def test_perplexity_decreases_during_training(self):
        history = self.model.perplexity_history_
        self.assertLess(history[-1], history[0])

    def test_more_iterations_beat_few(self):
        _, _, few = train_synthetic(iterations=3)
        self.assertLess(
            self.model.perplexity(self.corpus.encoded),
            few.perplexity(self.corpus.encoded),
        )

    def test_log_likelihood_negative_and_consistent(self):
        loglik = self.model.log_likelihood(self.corpus.encoded)
        self.assertLess(loglik, 0)
        expected = math.exp(-loglik / self.corpus.n_tokens)
        self.assertAlmostEqual(
            self.model.perplexity(self.corpus.encoded), expected, places=9
        )

    def test_held_out_perplexity_reasonable(self):
        held_out = generate_synthetic_corpus(
            n_docs=30, doc_length=30, n_topics=3, seed=999
        )
        encoded = [
            self.corpus.vocabulary.encode(doc) for doc in held_out.tokenized
        ]
        perplexity = self.model.held_out_perplexity(encoded)
        self.assertLess(perplexity, self.corpus.vocab_size)
        # Held-out should be in the same ballpark as training perplexity.
        train_ppl = self.model.perplexity(self.corpus.encoded)
        self.assertLess(perplexity, train_ppl * 1.5)

    def test_perplexity_empty_raises(self):
        with self.assertRaises(ValueError):
            self.model.perplexity([[], []])


class TestInfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.synthetic, cls.corpus, cls.model = train_synthetic()
        # Map learned topic -> planted topic name via top-word overlap.
        cls.topic_name = {}
        for k in range(3):
            top = {word for word, _ in cls.model.top_words(k, 10)}
            overlaps = [
                len(top & set(words)) for words in cls.synthetic.planted_topics
            ]
            cls.topic_name[k] = cls.synthetic.topic_names[
                max(range(3), key=lambda i: overlaps[i])
            ]

    def dominant_name(self, theta):
        return self.topic_name[max(range(3), key=lambda k: theta[k])]

    def test_infer_sport_document(self):
        theta = self.model.infer("goal match team striker stadium fans league")
        self.assertAlmostEqual(sum(theta), 1.0, places=9)
        self.assertEqual(self.dominant_name(theta), "sport")
        self.assertGreater(max(theta), 0.7)

    def test_infer_cooking_document(self):
        theta = self.model.infer("recipe garlic oven sauce kitchen chef bread")
        self.assertEqual(self.dominant_name(theta), "cooking")

    def test_infer_accepts_tokens_and_ids(self):
        by_text = self.model.infer("goal match team goal")
        by_tokens = self.model.infer(["goal", "match", "team", "goal"])
        ids = self.corpus.vocabulary.encode(["goal", "match", "team", "goal"])
        by_ids = self.model.infer(ids)
        self.assertEqual(by_text, by_tokens)
        self.assertEqual(by_text, by_ids)

    def test_infer_oov_document_is_uniform(self):
        theta = self.model.infer("zebra xylophone quokka")
        self.assertEqual(theta, [1 / 3, 1 / 3, 1 / 3])

    def test_infer_empty_document_is_uniform(self):
        self.assertEqual(self.model.infer(""), [1 / 3, 1 / 3, 1 / 3])

    def test_infer_deterministic(self):
        first = self.model.infer("software code server data computer")
        second = self.model.infer("software code server data computer")
        self.assertEqual(first, second)

    def test_infer_many(self):
        thetas = self.model.infer_many(
            ["goal match team", "recipe oven garlic", "software code data"]
        )
        self.assertEqual(len(thetas), 3)
        names = {self.dominant_name(theta) for theta in thetas}
        self.assertEqual(names, {"sport", "cooking", "technology"})

    def test_infer_invalid_id_raises(self):
        with self.assertRaises(ValueError):
            self.model.infer([10_000])


class TestFitVariants(unittest.TestCase):
    def test_fit_texts_demo_corpus(self):
        model = LDAModel(n_topics=3, iterations=200, seed=42)
        model.fit_texts(DEMO_DOCUMENTS, min_df=2)
        self.assertTrue(model.is_fitted)
        self.assertIsNotNone(model.corpus_)
        # The three demo themes should each dominate 10 documents.
        counts = [model.dominant_topics().count(k) for k in range(3)]
        self.assertEqual(sorted(counts), [10, 10, 10])

    def test_fit_with_integer_vocabulary(self):
        model = LDAModel(n_topics=2, iterations=30, seed=1)
        model.fit([[0, 1, 0, 1], [2, 3, 2, 3], [0, 0, 1], [3, 2, 3]], vocabulary=4)
        self.assertEqual(model.vocab_size, 4)
        self.assertEqual(model.top_words(0, 2)[0][0] in {"w0", "w1", "w2", "w3"}, True)

    def test_fit_infers_vocabulary_size(self):
        model = LDAModel(n_topics=2, iterations=30, seed=1)
        model.fit([[0, 1], [2, 3], [0, 1], [2, 3]])
        self.assertEqual(model.vocab_size, 4)

    def test_fit_rejects_bad_input(self):
        model = LDAModel(n_topics=2, iterations=10)
        with self.assertRaises(ValueError):
            model.fit([])
        with self.assertRaises(ValueError):
            model.fit([[], []])
        with self.assertRaises(ValueError):
            model.fit([[0, 5]], vocabulary=3)

    def test_single_topic_model(self):
        model = LDAModel(n_topics=1, iterations=20, seed=3)
        model.fit_texts(["cat dog bird", "dog fish cat", "bird cat dog"])
        self.assertEqual(model.theta_[0], [1.0])
        self.assertEqual(model.dominant_topics(), [0, 0, 0])

    def test_top_words_sorted_by_probability(self):
        _, _, model = train_synthetic(iterations=60)
        probs = [prob for _, prob in model.top_words(0, 10)]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_top_words_invalid_topic(self):
        _, _, model = train_synthetic(iterations=30)
        with self.assertRaises(IndexError):
            model.top_words(3)
        with self.assertRaises(ValueError):
            model.top_words(0, 0)


class TestPersistence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.synthetic, cls.corpus, cls.model = train_synthetic(iterations=80)

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            self.model.save(path)
            loaded = LDAModel.load(path)
        self.assertEqual(loaded.phi_, self.model.phi_)
        self.assertEqual(loaded.theta_, self.model.theta_)
        self.assertEqual(loaded.vocabulary_.words, self.model.vocabulary_.words)
        self.assertEqual(loaded.n_topics, self.model.n_topics)
        self.assertEqual(loaded.alpha, self.model.alpha)
        self.assertEqual(loaded.top_words(0, 5), self.model.top_words(0, 5))

    def test_loaded_model_can_infer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            self.model.save(path)
            loaded = LDAModel.load(path)
        self.assertEqual(
            loaded.infer("goal match team striker"),
            self.model.infer("goal match team striker"),
        )

    def test_saved_file_is_valid_json_with_format_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            self.model.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["format"], "lda-lab-model")
        self.assertIn("vocabulary", data)
        self.assertIn("phi", data)
        self.assertIn("hyperparameters", data)

    def test_stopwords_survive_round_trip(self):
        model = LDAModel(n_topics=2, iterations=30, seed=1)
        model.fit_texts(["the cat and the dog", "the bird and the fish"])
        self.assertIn("the", model.stopwords_)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            loaded = LDAModel.load(path)
        self.assertEqual(loaded.stopwords_, model.stopwords_)

    def test_from_dict_rejects_foreign_data(self):
        with self.assertRaises(ValueError):
            LDAModel.from_dict({"format": "something-else", "version": 1})
        with self.assertRaises(ValueError):
            LDAModel.from_dict({"format": "lda-lab-model", "version": 999})


if __name__ == "__main__":
    unittest.main()
