"""Command-line interface for lda-lab.

Subcommands:

* ``demo``     -- train on the built-in demo corpus and show the topics
* ``train``    -- train on a text file (one document per line) or a
  directory of ``.txt`` files, optionally saving the model as JSON
* ``topics``   -- show the top words of a saved model
* ``infer``    -- fold-in inference for a new document
* ``generate`` -- write a synthetic corpus with planted topics
* ``evaluate`` -- held-out perplexity and coherence on a corpus

Every subcommand accepts ``--json`` for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from . import __version__
from .coherence import topic_coherences
from .corpus import DEMO_DOCUMENTS, STOPWORDS, build_corpus, load_texts, tokenize
from .model import LDAModel
from .synthetic import generate_synthetic_corpus

__all__ = ["main", "build_parser"]


def _df_value(text: str) -> int | float:
    """Parse a document-frequency bound: ``3`` is a count, ``0.5`` a fraction."""
    try:
        return int(text)
    except ValueError:
        return float(text)


def _add_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--topics", type=int, default=3, help="number of topics K (default: 3)")
    parser.add_argument("--alpha", type=float, default=0.1, help="document-topic prior (default: 0.1)")
    parser.add_argument("--beta", type=float, default=0.01, help="topic-word prior (default: 0.01)")
    parser.add_argument("--iterations", type=int, default=300, help="Gibbs sweeps (default: 300)")
    parser.add_argument("--burn-in", type=int, default=None, help="sweeps discarded before averaging (default: iterations/3)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--top-words", type=int, default=8, help="top words shown per topic (default: 8)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")


def _model_from_args(args: argparse.Namespace) -> LDAModel:
    return LDAModel(
        n_topics=args.topics,
        alpha=args.alpha,
        beta=args.beta,
        iterations=args.iterations,
        burn_in=args.burn_in,
        seed=args.seed,
    )


def _summary(model: LDAModel, corpus, top_words: int) -> dict:
    top_ids = [model.top_word_ids(k, top_words) for k in range(model.n_topics)]
    coherences = topic_coherences(top_ids, corpus.encoded)
    dominant = Counter(model.dominant_topics())
    return {
        "n_docs": corpus.n_docs,
        "n_tokens": corpus.n_tokens,
        "vocab_size": corpus.vocab_size,
        "n_topics": model.n_topics,
        "perplexity": model.perplexity(corpus.encoded),
        "mean_coherence": sum(coherences) / len(coherences) if coherences else 0.0,
        "topics": [
            {
                "topic": k,
                "coherence": coherences[k],
                "dominant_docs": dominant.get(k, 0),
                "top_words": [
                    {"word": word, "prob": prob}
                    for word, prob in model.top_words(k, top_words)
                ],
            }
            for k in range(model.n_topics)
        ],
    }


def _print_summary(summary: dict, heading: str) -> None:
    print(heading)
    print(
        f"documents: {summary['n_docs']}  tokens: {summary['n_tokens']}  "
        f"vocabulary: {summary['vocab_size']}  topics: {summary['n_topics']}"
    )
    print(
        f"perplexity: {summary['perplexity']:.2f}  "
        f"mean UMass coherence: {summary['mean_coherence']:.3f}"
    )
    for topic in summary["topics"]:
        words = ", ".join(
            f"{entry['word']} ({entry['prob']:.3f})" for entry in topic["top_words"]
        )
        print(
            f"Topic {topic['topic']} "
            f"[{topic['dominant_docs']} docs, coherence {topic['coherence']:.3f}]: {words}"
        )


def _emit(payload: dict, as_json: bool, heading: str) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_summary(payload, heading)


def cmd_demo(args: argparse.Namespace) -> int:
    # min_df=2 drops one-off words, which dominate a 30-document corpus and
    # carry no topical signal.
    corpus = build_corpus(DEMO_DOCUMENTS, min_df=2)
    model = _model_from_args(args).fit_corpus(corpus)
    if args.out:
        model.save(args.out)
    payload = _summary(model, corpus, args.top_words)
    if args.out:
        payload["model_out"] = args.out
    _emit(payload, args.json, "lda-lab demo (built-in corpus: sport / technology / cooking)")
    if args.out and not args.json:
        print(f"model saved to {args.out}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    texts = load_texts(args.input)
    if args.no_stopwords:
        stopwords = None
    elif args.stopwords_file:
        stopwords = set(
            Path(args.stopwords_file).read_text(encoding="utf-8").split()
        )
    else:
        stopwords = STOPWORDS
    corpus = build_corpus(
        texts,
        min_df=args.min_df,
        max_df=args.max_df,
        stopwords=stopwords,
        max_vocab=args.max_vocab,
    )
    model = _model_from_args(args).fit_corpus(corpus)
    if args.out:
        model.save(args.out)
    payload = _summary(model, corpus, args.top_words)
    payload["input"] = args.input
    if args.out:
        payload["model_out"] = args.out
    _emit(payload, args.json, f"lda-lab train ({args.input})")
    if args.out and not args.json:
        print(f"model saved to {args.out}")
    return 0


def cmd_topics(args: argparse.Namespace) -> int:
    model = LDAModel.load(args.model)
    topics = [
        {
            "topic": k,
            "top_words": [
                {"word": word, "prob": prob}
                for word, prob in model.top_words(k, args.top_words)
            ],
        }
        for k in range(model.n_topics)
    ]
    if args.json:
        print(json.dumps({"model": args.model, "topics": topics}, indent=2))
    else:
        print(f"topics from {args.model} (vocabulary: {model.vocab_size} words)")
        for topic in topics:
            words = ", ".join(
                f"{entry['word']} ({entry['prob']:.3f})"
                for entry in topic["top_words"]
            )
            print(f"Topic {topic['topic']}: {words}")
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    model = LDAModel.load(args.model)
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8").strip()
    elif args.text:
        text = " ".join(args.text)
    else:
        print("error: provide document text or --file", file=sys.stderr)
        return 2
    # Stopwords excluded at training time are not "out of vocabulary".
    tokens = [tok for tok in tokenize(text) if tok not in model.stopwords_]
    assert model.vocabulary_ is not None
    oov = model.vocabulary_.count_oov(tokens)
    theta = model.infer(text, iterations=args.iterations)
    dominant = max(range(len(theta)), key=lambda k: theta[k])
    payload = {
        "model": args.model,
        "tokens": len(tokens),
        "oov_tokens": oov,
        "theta": theta,
        "dominant_topic": dominant,
        "dominant_top_words": [
            {"word": word, "prob": prob}
            for word, prob in model.top_words(dominant, args.top_words)
        ],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"tokens: {len(tokens)}  out-of-vocabulary: {oov}")
        print("theta: " + ", ".join(f"topic {k}={p:.3f}" for k, p in enumerate(theta)))
        words = ", ".join(w for w, _ in model.top_words(dominant, args.top_words))
        print(f"dominant topic: {dominant} ({words})")
        if oov == len(tokens) and tokens:
            print("note: no in-vocabulary words; theta is uniform")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    corpus = generate_synthetic_corpus(
        n_docs=args.docs,
        doc_length=args.doc_length,
        n_topics=args.topics,
        seed=args.seed,
        dominant_weight=args.dominant_weight,
        background_prob=args.background_prob,
    )
    if args.out:
        Path(args.out).write_text("\n".join(corpus.texts) + "\n", encoding="utf-8")
    payload = {
        "n_docs": len(corpus.texts),
        "doc_length": args.doc_length,
        "seed": args.seed,
        "topic_names": corpus.topic_names,
        "planted_topics": corpus.planted_topics,
        "doc_topics": corpus.doc_topics,
    }
    if args.out:
        payload["out"] = args.out
    if args.json:
        if not args.out:
            payload["texts"] = corpus.texts
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.out:
        print(f"wrote {len(corpus.texts)} documents to {args.out}")
        for name, words in zip(corpus.topic_names, corpus.planted_topics):
            print(f"planted topic '{name}': {', '.join(words)}")
    else:
        for text in corpus.texts:
            print(text)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    model = LDAModel.load(args.model)
    texts = load_texts(args.input)
    assert model.vocabulary_ is not None
    tokenized = [
        [tok for tok in tokenize(text) if tok not in model.stopwords_]
        for text in texts
    ]
    encoded = [model.vocabulary_.encode(doc) for doc in tokenized]
    total_tokens = sum(len(doc) for doc in tokenized)
    kept_tokens = sum(len(doc) for doc in encoded)
    if kept_tokens == 0:
        print("error: no in-vocabulary tokens in evaluation corpus", file=sys.stderr)
        return 2
    top_ids = [model.top_word_ids(k, args.top_words) for k in range(model.n_topics)]
    coherences = topic_coherences(top_ids, encoded)
    payload = {
        "model": args.model,
        "input": args.input,
        "n_docs": len(texts),
        "tokens": total_tokens,
        "in_vocabulary_tokens": kept_tokens,
        "oov_tokens": total_tokens - kept_tokens,
        "held_out_perplexity": model.held_out_perplexity(
            encoded, iterations=args.iterations
        ),
        "uniform_baseline_perplexity": float(model.vocab_size),
        "mean_coherence": sum(coherences) / len(coherences) if coherences else 0.0,
        "topic_coherences": coherences,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"lda-lab evaluate ({args.input} against {args.model})")
        print(
            f"documents: {payload['n_docs']}  tokens: {total_tokens}  "
            f"in-vocabulary: {kept_tokens}  out-of-vocabulary: {total_tokens - kept_tokens}"
        )
        print(
            f"held-out perplexity: {payload['held_out_perplexity']:.2f} "
            f"(uniform baseline: {payload['uniform_baseline_perplexity']:.2f})"
        )
        print(f"mean UMass coherence: {payload['mean_coherence']:.3f}")
        for k, score in enumerate(coherences):
            print(f"Topic {k} coherence: {score:.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lda-lab",
        description="Latent Dirichlet Allocation topic modelling (pure Python, collapsed Gibbs sampling).",
    )
    parser.add_argument("--version", action="version", version=f"lda-lab {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    demo = sub.add_parser("demo", help="train on the built-in demo corpus")
    _add_training_args(demo)
    demo.add_argument("--out", help="also save the trained model to this JSON file")
    demo.set_defaults(func=cmd_demo)

    train = sub.add_parser("train", help="train on a text file or directory of .txt files")
    train.add_argument("input", help="text file (one document per line) or directory of .txt files")
    _add_training_args(train)
    train.add_argument("--out", help="save the trained model to this JSON file")
    train.add_argument("--min-df", type=_df_value, default=1, help="minimum document frequency: count or fraction (default: 1)")
    train.add_argument("--max-df", type=_df_value, default=1.0, help="maximum document frequency: count or fraction (default: 1.0)")
    train.add_argument("--max-vocab", type=int, default=None, help="keep at most this many words")
    train.add_argument("--no-stopwords", action="store_true", help="keep built-in stopwords")
    train.add_argument("--stopwords-file", help="file with whitespace-separated stopwords to use instead of the built-in list")
    train.set_defaults(func=cmd_train)

    topics = sub.add_parser("topics", help="show top words of a saved model")
    topics.add_argument("--model", required=True, help="model JSON written by train/demo --out")
    topics.add_argument("--top-words", type=int, default=10)
    topics.add_argument("--json", action="store_true")
    topics.set_defaults(func=cmd_topics)

    infer = sub.add_parser("infer", help="fold-in inference for a new document")
    infer.add_argument("--model", required=True, help="model JSON written by train/demo --out")
    infer.add_argument("text", nargs="*", help="document text")
    infer.add_argument("--file", help="read the document from this file instead")
    infer.add_argument("--iterations", type=int, default=100, help="fold-in Gibbs sweeps (default: 100)")
    infer.add_argument("--top-words", type=int, default=8)
    infer.add_argument("--json", action="store_true")
    infer.set_defaults(func=cmd_infer)

    generate = sub.add_parser("generate", help="generate a synthetic corpus with planted topics")
    generate.add_argument("--docs", type=int, default=90)
    generate.add_argument("--doc-length", type=int, default=40)
    generate.add_argument("--topics", type=int, default=3)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--dominant-weight", type=float, default=0.85)
    generate.add_argument("--background-prob", type=float, default=0.05)
    generate.add_argument("--out", help="write documents (one per line) to this file")
    generate.add_argument("--json", action="store_true")
    generate.set_defaults(func=cmd_generate)

    evaluate = sub.add_parser("evaluate", help="held-out perplexity and coherence")
    evaluate.add_argument("--model", required=True, help="model JSON written by train/demo --out")
    evaluate.add_argument("input", help="text file (one document per line) or directory of .txt files")
    evaluate.add_argument("--iterations", type=int, default=100, help="fold-in Gibbs sweeps per document (default: 100)")
    evaluate.add_argument("--top-words", type=int, default=10, help="top words per topic for coherence (default: 10)")
    evaluate.add_argument("--json", action="store_true")
    evaluate.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
