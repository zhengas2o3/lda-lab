"""Tests for tokenisation, vocabulary building and corpus loading."""

import tempfile
import unittest
from pathlib import Path

from lda_lab.corpus import (
    DEMO_DOCUMENTS,
    STOPWORDS,
    Vocabulary,
    build_corpus,
    build_vocabulary,
    load_texts,
    tokenize,
)


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_strips_punctuation(self):
        self.assertEqual(tokenize("The Quick, brown FOX!"), ["the", "quick", "brown", "fox"])

    def test_digits_are_separators(self):
        self.assertEqual(tokenize("abc123def 42"), ["abc", "def"])

    def test_apostrophe_kept_inside_word(self):
        self.assertEqual(tokenize("don't stop"), ["don't", "stop"])

    def test_min_length_filter(self):
        self.assertEqual(tokenize("a bb ccc", min_length=2), ["bb", "ccc"])
        self.assertEqual(tokenize("a bb ccc", min_length=1), ["a", "bb", "ccc"])

    def test_min_length_validation(self):
        with self.assertRaises(ValueError):
            tokenize("hello", min_length=0)

    def test_stopwords_removed(self):
        self.assertEqual(tokenize("the cat and the dog", stopwords=STOPWORDS), ["cat", "dog"])

    def test_custom_stopwords(self):
        self.assertEqual(tokenize("cat dog bird", stopwords={"dog"}), ["cat", "bird"])

    def test_empty_text(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("123 !!!"), [])

    def test_case_preserved_when_requested(self):
        self.assertEqual(tokenize("Hello World", lowercase=False), ["Hello", "World"])


class TestVocabulary(unittest.TestCase):
    DOCS = [["cat", "dog", "cat"], ["dog", "bird"], ["cat", "fish"], ["cat", "dog", "bird"]]

    def test_ids_alphabetical_and_unique(self):
        vocab = build_vocabulary(self.DOCS)
        self.assertEqual(vocab.words, ["bird", "cat", "dog", "fish"])
        self.assertEqual(len(vocab), 4)

    def test_doc_and_term_freq(self):
        vocab = build_vocabulary(self.DOCS)
        self.assertEqual(vocab.doc_freq["cat"], 3)
        self.assertEqual(vocab.term_freq["cat"], 4)
        self.assertEqual(vocab.doc_freq["fish"], 1)

    def test_min_df_count(self):
        vocab = build_vocabulary(self.DOCS, min_df=2)
        self.assertEqual(vocab.words, ["bird", "cat", "dog"])

    def test_min_df_fraction(self):
        # 0.5 * 4 docs = 2, same as min_df=2.
        vocab = build_vocabulary(self.DOCS, min_df=0.5)
        self.assertEqual(vocab.words, ["bird", "cat", "dog"])

    def test_max_df_count(self):
        vocab = build_vocabulary(self.DOCS, max_df=2)
        self.assertEqual(vocab.words, ["bird", "fish"])

    def test_max_df_fraction(self):
        # Words in more than half the documents are dropped.
        vocab = build_vocabulary(self.DOCS, max_df=0.5)
        self.assertEqual(vocab.words, ["bird", "fish"])

    def test_stopwords_excluded(self):
        vocab = build_vocabulary(self.DOCS, stopwords={"cat"})
        self.assertNotIn("cat", vocab)

    def test_max_vocab_keeps_most_frequent(self):
        vocab = build_vocabulary(self.DOCS, max_vocab=2)
        self.assertEqual(vocab.words, ["cat", "dog"])

    def test_invalid_bounds_raise(self):
        with self.assertRaises(ValueError):
            build_vocabulary(self.DOCS, min_df=3, max_df=1)
        with self.assertRaises(ValueError):
            build_vocabulary(self.DOCS, min_df=1.5)
        with self.assertRaises(ValueError):
            build_vocabulary([])
        with self.assertRaises(ValueError):
            build_vocabulary(self.DOCS, max_vocab=0)

    def test_encode_decode_round_trip_and_oov(self):
        vocab = build_vocabulary(self.DOCS)
        ids = vocab.encode(["cat", "zebra", "dog"])
        self.assertEqual(vocab.decode(ids), ["cat", "dog"])
        self.assertEqual(vocab.count_oov(["cat", "zebra", "yak"]), 2)
        self.assertIsNone(vocab.id_of("zebra"))
        self.assertIn("cat", vocab)

    def test_duplicate_words_rejected(self):
        with self.assertRaises(ValueError):
            Vocabulary(words=["cat", "cat"])

    def test_word_of_out_of_range(self):
        vocab = build_vocabulary(self.DOCS)
        with self.assertRaises(IndexError):
            vocab.word_of(99)


class TestBuildCorpus(unittest.TestCase):
    def test_stopwords_removed_by_default(self):
        corpus = build_corpus(["the cat sat", "the dog ran"])
        self.assertNotIn("the", corpus.vocabulary)
        self.assertIn("cat", corpus.vocabulary)

    def test_stopwords_can_be_disabled(self):
        corpus = build_corpus(["the cat", "the dog"], stopwords=None)
        self.assertIn("the", corpus.vocabulary)

    def test_encoded_matches_tokenized(self):
        corpus = build_corpus(["cat dog cat", "dog bird"], stopwords=None)
        self.assertEqual(corpus.n_docs, 2)
        self.assertEqual(corpus.n_tokens, 5)
        self.assertEqual(corpus.vocabulary.decode(corpus.encoded[0]), ["cat", "dog", "cat"])

    def test_empty_document_kept_for_alignment(self):
        corpus = build_corpus(["cat dog", "the and of", "bird fish"])
        self.assertEqual(corpus.encoded[1], [])
        self.assertEqual(len(corpus.non_empty()), 2)

    def test_empty_vocabulary_raises(self):
        with self.assertRaises(ValueError):
            build_corpus(["the and of", "a an the"])

    def test_zero_documents_raises(self):
        with self.assertRaises(ValueError):
            build_corpus([])

    def test_demo_corpus_shape(self):
        self.assertEqual(len(DEMO_DOCUMENTS), 30)
        corpus = build_corpus(DEMO_DOCUMENTS, min_df=2)
        self.assertTrue(all(corpus.encoded))


class TestLoadTexts(unittest.TestCase):
    def test_file_one_doc_per_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "docs.txt"
            path.write_text("first doc\n\nsecond doc\n  \nthird doc\n", encoding="utf-8")
            self.assertEqual(load_texts(path), ["first doc", "second doc", "third doc"])

    def test_directory_of_txt_files_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "b.txt").write_text("bee document", encoding="utf-8")
            Path(tmp, "a.txt").write_text("aye document\nwith two lines", encoding="utf-8")
            Path(tmp, "ignore.md").write_text("not loaded", encoding="utf-8")
            docs = load_texts(tmp)
            self.assertEqual(docs, ["aye document\nwith two lines", "bee document"])

    def test_missing_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_texts("/nonexistent/path/docs.txt")

    def test_empty_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.txt"
            path.write_text("\n\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_texts(path)

    def test_empty_directory_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_texts(tmp)


if __name__ == "__main__":
    unittest.main()
