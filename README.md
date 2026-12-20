# lda-lab

Latent Dirichlet Allocation (LDA) topic modelling in pure Python — collapsed
Gibbs sampling, perplexity and UMass coherence evaluation, fold-in inference
for new documents, and a planted-topic synthetic corpus generator. Zero
third-party dependencies: if you have Python 3.10+, you can run it.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Tests](https://img.shields.io/badge/tests-unittest-orange)

## Features

- **Collapsed Gibbs sampling** for LDA (Blei, Ng & Jordan, 2003) with
  symmetric Dirichlet priors `alpha` (document–topic) and `beta`
  (topic–word), burn-in, and posterior sample averaging for stable
  `theta`/`phi` estimates.
- **Deterministic**: the same seed and corpus always produce the same model,
  which makes experiments and tests reproducible.
- **Corpus handling**: tokeniser, small built-in English stopword list (or
  your own), vocabulary building with `min_df` / `max_df` document-frequency
  filters (counts or fractions) and `max_vocab` truncation.
- **Evaluation**: training perplexity / log-likelihood (recorded during
  training), held-out perplexity via fold-in inference, and UMass topic
  coherence (Mimno et al., 2011) from document co-occurrence.
- **Fold-in inference** for unseen documents with `phi` held fixed.
- **Synthetic corpora with planted topics**, seeded and balanced, so topic
  recovery can be measured against ground truth.
- **JSON model persistence**: vocabulary, `phi`, `theta`, hyperparameters,
  counts and training history round-trip through a single file.
- **CLI + library**: six subcommands (`demo`, `train`, `topics`, `infer`,
  `generate`, `evaluate`), each with a `--json` mode, plus a small Python API.

## Installation

```bash
git clone https://github.com/zhengas2o3/lda-lab.git
cd lda-lab
pip install .
```

Or run it straight from the checkout without installing:

```bash
python3 -m lda_lab demo
```

## Quickstart

### 1. Built-in demo

The demo trains three topics on 30 short invented documents about sport,
technology and cooking (words occurring in only one document are dropped,
`min_df=2`):

```bash
$ python3 -m lda_lab demo
lda-lab demo (built-in corpus: sport / technology / cooking)
documents: 30  tokens: 127  vocabulary: 46  topics: 3
perplexity: 16.18  mean UMass coherence: -17.432
Topic 0 [10 docs, coherence -11.378]: chef (0.051), cook (0.051), cooked (0.051), cream (0.051), garlic (0.051), herbs (0.051), kitchen (0.051), oil (0.051)
Topic 1 [10 docs, coherence -17.281]: match (0.148), goal (0.111), team (0.111), football (0.093), fans (0.074), ball (0.056), goalkeeper (0.056), striker (0.056)
Topic 2 [10 docs, coherence -23.636]: software (0.235), data (0.147), code (0.117), server (0.117), computers (0.059), update (0.059), engineer (0.056), computer (0.055)
```

Each theme is recovered cleanly: every topic dominates exactly the 10
documents of one theme. (UMass coherence is a sum of log-ratios over word
pairs, so it is negative and its magnitude grows with the number of top
words and the rarity of co-occurrence in a tiny corpus; values closer to
zero mean more coherent topics.)

### 2. Planted topics: generate, train, infer

Generate a synthetic corpus whose ground-truth topics are known, train on
it, and check that the learned topics match the planted ones:

```bash
$ python3 -m lda_lab generate --docs 90 --doc-length 40 --seed 42 --out synthetic.txt
wrote 90 documents to synthetic.txt
planted topic 'sport': goal, match, team, player, stadium, coach, league, ball, fans, score, striker, tournament, penalty, pitch
planted topic 'technology': software, computer, code, server, data, developer, network, device, program, chip, website, security, laptop, database
planted topic 'cooking': recipe, kitchen, chef, oven, garlic, sauce, bread, soup, vegetables, pan, herbs, dinner, butter, pasta

$ python3 -m lda_lab train synthetic.txt --topics 3 --iterations 200 --seed 42 --out model.json
lda-lab train (synthetic.txt)
documents: 90  tokens: 3600  vocabulary: 54  topics: 3
perplexity: 22.38  mean UMass coherence: -12.025
Topic 0 [30 docs, coherence -11.718]: recipe (0.188), kitchen (0.126), chef (0.100), oven (0.070), bread (0.063), sauce (0.056), garlic (0.054), vegetables (0.048)
Topic 1 [30 docs, coherence -12.603]: software (0.204), computer (0.107), code (0.079), server (0.073), data (0.061), developer (0.058), device (0.055), network (0.055)
Topic 2 [30 docs, coherence -11.753]: goal (0.190), match (0.115), team (0.102), player (0.075), stadium (0.067), coach (0.058), ball (0.058), league (0.054)
model saved to model.json
```

The top words of each learned topic are exactly the planted vocabularies.
Now fold in a new document and evaluate the saved model:

```bash
$ python3 -m lda_lab infer --model model.json "the striker scored a goal and the fans celebrated the match"
tokens: 6  out-of-vocabulary: 2
theta: topic 0=0.023, topic 1=0.023, topic 2=0.953
dominant topic: 2 (goal, match, team, player, stadium, coach, ball, league)

$ python3 -m lda_lab evaluate --model model.json synthetic.txt --top-words 8
lda-lab evaluate (synthetic.txt against model.json)
documents: 90  tokens: 3600  in-vocabulary: 3600  out-of-vocabulary: 0
held-out perplexity: 22.39 (uniform baseline: 54.00)
mean UMass coherence: -12.025
Topic 0 coherence: -11.718
Topic 1 coherence: -12.603
Topic 2 coherence: -11.753
```

Held-out perplexity (22.39) is far below the uniform baseline, which for a
vocabulary of size `V` is exactly `V` (here 54).

### 3. Train on your own text

Input is either a text file with one document per line, or a directory of
`.txt` files (one document per file). A small example corpus is included:

```bash
python3 -m lda_lab train examples/documents.txt --topics 3 --min-df 2 --out model.json
python3 -m lda_lab topics --model model.json --top-words 10
python3 -m lda_lab train documents.txt --topics 10 --alpha 0.05 --beta 0.01 \
    --iterations 500 --min-df 3 --max-df 0.5 --json
```

`--min-df` / `--max-df` accept either an absolute document count (`3`) or a
fraction of the corpus (`0.5`). Use `--no-stopwords` to keep the built-in
stopwords, or `--stopwords-file` to supply your own list.

### 4. Python API

```python
from lda_lab import LDAModel, DEMO_DOCUMENTS

model = LDAModel(n_topics=3, iterations=300, seed=42)
model.fit_texts(DEMO_DOCUMENTS, min_df=2)
for topic, words in enumerate(model.all_top_words(5)):
    print(f"Topic {topic}:", ", ".join(word for word, _ in words))
print("theta[0] =", [round(p, 3) for p in model.theta_[0]])
print("perplexity =", round(model.perplexity(model.corpus_.encoded), 2))
```

Output:

```text
Topic 0: chef, cook, cooked, cream, garlic
Topic 1: match, goal, team, football, fans
Topic 2: software, data, code, server, computers
theta[0] = [0.012, 0.976, 0.012]
perplexity = 16.18
```

Useful model attributes and methods: `theta_` (document–topic matrix),
`phi_` (topic–word matrix), `assignments_`, `n_doc_topic_` /
`n_topic_word_` / `n_topic_` (Gibbs counts), `history_` and
`perplexity_history_` (recorded during training), `top_words(k, n)`,
`dominant_topics()`, `infer(document)` / `infer_many(documents)`,
`log_likelihood(docs)`, `perplexity(docs)`, `held_out_perplexity(docs)`,
and `save(path)` / `LDAModel.load(path)`.

## How it works

LDA assumes each document mixes `K` topics (`theta_d`) and each topic is a
distribution over the vocabulary (`phi_k`). lda-lab integrates out `theta`
and `phi` and Gibbs-samples only the per-token topic assignments `z`
(Griffiths & Steyvers, 2004):

```text
p(z_i = k | rest)  ∝  (n_{d,k}^{-i} + alpha)
                       * (n_{k,w}^{-i} + beta) / (n_k^{-i} + V * beta)
```

where `n_{d,k}` counts tokens of document `d` assigned to topic `k`,
`n_{k,w}` counts assignments of word `w` to topic `k`, `n_k` is the total
tokens in topic `k`, and `V` is the vocabulary size. Smaller `alpha` makes
documents focus on fewer topics; smaller `beta` makes topics focus on fewer
words. After a burn-in period (default: the first third of the sweeps),
`theta`/`phi` point estimates are averaged over samples collected every
`thin` sweeps, which is more stable than using the final sample alone.

**Fold-in inference** for a new document keeps `phi` fixed and samples only
that document's assignments:

```text
p(z_i = k | rest)  ∝  (n_{d,k}^{-i} + alpha) * phi[k][w_i]
```

**Perplexity** is `exp(-loglik / N)` over `N` tokens; lower is better, and
a uniform model scores exactly the vocabulary size. **UMass coherence** of a
topic with ranked top words `w_1..w_M` is
`sum_{i>j} log((D(w_i, w_j) + 1) / D(w_j))`, where `D(w)` counts documents
containing `w`; closer to zero means the top words co-occur more.

The synthetic generator plants `K` topic vocabularies (sport, technology,
cooking, nature, music), gives each document one dominant topic (balanced
across topics), and draws tokens from the dominant topic with probability
`dominant_weight` (default 0.85), from another topic otherwise, plus a
small background-word rate. Within a topic, word probabilities decay
Zipf-style, so a few characteristic words dominate as in real text.

## CLI reference

| Command | Purpose | Key options |
| --- | --- | --- |
| `demo` | Train on the built-in demo corpus | `--topics --iterations --seed --out --json` |
| `train INPUT` | Train on a file (one doc/line) or directory of `.txt` files | `--topics --alpha --beta --iterations --burn-in --seed --min-df --max-df --max-vocab --no-stopwords --stopwords-file --out --json` |
| `topics` | Show top words of a saved model | `--model --top-words --json` |
| `infer TEXT...` | Fold-in inference for a new document | `--model --file --iterations --json` |
| `generate` | Write a planted-topic synthetic corpus | `--docs --doc-length --topics --seed --dominant-weight --background-prob --out --json` |
| `evaluate INPUT` | Held-out perplexity + coherence against a saved model | `--model --iterations --top-words --json` |

Run `python3 -m lda_lab <command> --help` for full option details. After
`pip install .`, the same commands are available as `lda-lab <command>`.

## Project structure

```text
lda-lab/
├── lda_lab/
│   ├── __init__.py      # public API re-exports
│   ├── __main__.py      # python3 -m lda_lab
│   ├── cli.py           # argparse CLI (demo/train/topics/infer/generate/evaluate)
│   ├── corpus.py        # tokeniser, stopwords, vocabulary, corpus loading, demo corpus
│   ├── model.py         # LDAModel: collapsed Gibbs, fold-in, perplexity, JSON I/O
│   ├── coherence.py     # UMass topic coherence
│   └── synthetic.py     # planted-topic corpus generator
├── examples/
│   └── documents.txt    # small example corpus (one document per line)
├── tests/
│   ├── test_corpus.py
│   ├── test_model.py
│   ├── test_coherence_synthetic.py
│   └── test_cli.py
├── pyproject.toml
├── LICENSE
└── README.md
```

## Testing

```bash
python3 -m unittest discover -s tests
```

The suite (100+ tests, a few seconds) covers tokenisation and vocabulary
filtering, Gibbs-count invariants (`theta`/`phi` rows sum to 1; topic counts
sum to the token count), planted-topic recovery on the seeded synthetic
corpus, perplexity decreasing with training and beating the uniform
baseline, hand-computed UMass coherence on a tiny corpus, fold-in inference,
JSON save/load round-trips, and CLI smoke tests for every subcommand.

## Roadmap

- Asymmetric `alpha` (learned or per-topic) and `eta` optimisation
- Variational inference (mean-field) as an alternative to Gibbs sampling
- NPMI / C_v coherence alongside UMass
- Held-out likelihood via document completion (Wallach et al., 2009)
- Optional stemming / lemmatisation hooks in the tokeniser
- Sparse count storage for larger vocabularies

## Limitations

Pure-Python Gibbs sampling is aimed at teaching, prototyping and small to
medium corpora (thousands of documents); it will not match the throughput
of compiled implementations on web-scale data. The tokeniser targets
English-like alphabetic text. Topic labels are arbitrary integers — topic
order carries no meaning, and different seeds may permute topics.

## References

- Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet
  Allocation. *Journal of Machine Learning Research*, 3, 993–1022.
- Griffiths, T. L., & Steyvers, M. (2004). Finding scientific topics.
  *PNAS*, 101(suppl 1), 5228–5235.
- Mimno, D., Wallach, H. M., Talley, E., Leenders, M., & McCallum, A.
  (2011). Optimizing semantic coherence in topic models. *EMNLP*.

## License

MIT — see [LICENSE](LICENSE).
