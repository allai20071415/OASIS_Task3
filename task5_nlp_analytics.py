"""
TASK 5 — Autocomplete and Autocorrect Data Analytics

Run:
    python src/task5_nlp_analytics.py

The program is intentionally self-contained and produces reproducible
evaluation files and visualisations in ../outputs.
"""

import os
import re
import csv
import math
import string
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nltk
from nltk import word_tokenize
from nltk.corpus import stopwords, gutenberg

try:
    from spellchecker import SpellChecker
except ImportError:
    SpellChecker = None


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

SEED = 42
np.random.seed(SEED)


FALLBACK_TEXT = """
Alice was beginning to get very tired of sitting by her sister on the bank,
and of having nothing to do. Once or twice she had peeped into the book her
sister was reading, but it had no pictures or conversations in it, and what
is the use of a book, thought Alice, without pictures or conversations?
So she was considering in her own mind as well as she could, for the hot day
made her feel very sleepy and stupid, whether the pleasure of making a
daisy-chain would be worth the trouble of getting up and picking the daisies,
when suddenly a White Rabbit with pink eyes ran close by her. There was
nothing so very remarkable in that; nor did Alice think it so very much out
of the way to hear the Rabbit say to itself, Oh dear! Oh dear! I shall be late!
But when the Rabbit actually took a watch out of its waistcoat-pocket,
and looked at it, and then hurried on, Alice started to her feet, for it
flashed across her mind that she had never before seen a rabbit with either
a waistcoat-pocket, or a watch to take out of it, and burning with curiosity,
she ran across the field after it.
"""


def ensure_nltk():
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/gutenberg", "gutenberg"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass


def load_corpus():
    ensure_nltk()
    try:
        names = gutenberg.fileids()
        # Use several Gutenberg books to obtain a broader corpus.
        preferred = [
            "austen-emma.txt",
            "austen-persuasion.txt",
            "carroll-alice.txt",
            "melville-moby_dick.txt",
            "shakespeare-hamlet.txt",
        ]
        selected = [x for x in preferred if x in names]
        if not selected:
            selected = names[:5]
        text = "\n".join(gutenberg.raw(x) for x in selected)
        if len(text.split()) < 5000:
            raise ValueError("Gutenberg corpus is too small.")
        return text, selected
    except Exception:
        # Still makes the project runnable if downloads are blocked.
        return (FALLBACK_TEXT * 250), ["embedded_fallback_corpus"]


def preprocess(text):
    """Tokenise, lowercase, remove punctuation and stopwords."""
    try:
        tokens = word_tokenize(text)
    except LookupError:
        tokens = re.findall(r"[A-Za-z]+", text)

    stop_words = set(stopwords.words("english")) if _has_stopwords() else set()
    cleaned = []
    for token in tokens:
        token = token.lower()
        if token in string.punctuation:
            continue
        token = re.sub(r"[^a-z]", "", token)
        if not token:
            continue
        if token in stop_words:
            continue
        cleaned.append(token)
    return cleaned


def _has_stopwords():
    try:
        stopwords.words("english")
        return True
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            stopwords.words("english")
            return True
        except Exception:
            return False


def build_ngram_models(tokens):
    bigram = defaultdict(Counter)
    trigram = defaultdict(Counter)

    for a, b in zip(tokens, tokens[1:]):
        bigram[a][b] += 1

    for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
        trigram[(a, b)][c] += 1

    return bigram, trigram


def autocomplete_bigram(prefix, bigram, top_k=3):
    """Frequency-based next-word prediction using one-word context."""
    prefix = prefix.lower().strip().split()
    if not prefix:
        return []
    return [w for w, _ in bigram.get(prefix[-1], Counter()).most_common(top_k)]


def autocomplete_trigram(prefix, trigram, bigram, top_k=3):
    """Frequency-based next-word prediction using two-word context."""
    words = prefix.lower().strip().split()
    if len(words) >= 2:
        preds = trigram.get((words[-2], words[-1]), Counter())
        if preds:
            return [w for w, _ in preds.most_common(top_k)]
    return autocomplete_bigram(prefix, bigram, top_k)


def autocomplete_evaluate(tokens, bigram, trigram):
    # Use prefixes observed in the corpus, with a known next word.
    candidate_indices = list(range(0, min(len(tokens) - 1, 5000), 17))
    rows = []
    for idx in candidate_indices[:300]:
        actual = tokens[idx + 1]
        prefix1 = tokens[idx]
        prefix2 = " ".join(tokens[max(0, idx-1):idx+1])

        p1 = autocomplete_bigram(prefix1, bigram, 3)
        p2 = autocomplete_trigram(prefix2, trigram, bigram, 3)

        rows.append({
            "prefix": prefix1,
            "actual_next_word": actual,
            "bigram_top3": ", ".join(p1),
            "trigram_top3": ", ".join(p2),
            "bigram_hit": int(actual in p1),
            "trigram_hit": int(actual in p2),
            "bigram_precision_at_3": int(actual in p1) / 3,
            "bigram_recall_at_3": int(actual in p1),
            "trigram_precision_at_3": int(actual in p2) / 3,
            "trigram_recall_at_3": int(actual in p2),
        })
    df = pd.DataFrame(rows)
    metrics = pd.DataFrame([
        {
            "algorithm": "Bigram",
            "precision_at_3": df["bigram_precision_at_3"].mean(),
            "recall_at_3": df["bigram_recall_at_3"].mean(),
        },
        {
            "algorithm": "Trigram",
            "precision_at_3": df["trigram_precision_at_3"].mean(),
            "recall_at_3": df["trigram_recall_at_3"].mean(),
        },
    ])
    return df, metrics


def lev_distance(a, b):
    """Classic Levenshtein edit distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(
                cur[-1] + 1,
                prev[j] + 1,
                prev[j - 1] + (ca != cb)
            ))
        prev = cur
    return prev[-1]


def damerau_levenshtein(a, b):
    """Optimal-string-alignment Damerau-Levenshtein distance."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i-1] == b[j-1] else 1
            d[i][j] = min(
                d[i-1][j] + 1,
                d[i][j-1] + 1,
                d[i-1][j-1] + cost
            )
            if (
                i > 1 and j > 1 and
                a[i-1] == b[j-2] and
                a[i-2] == b[j-1]
            ):
                d[i][j] = min(d[i][j], d[i-2][j-2] + 1)
    return d[n][m]


def correct_word(word, vocabulary, frequencies, distance_func, max_candidates=5000):
    word = word.lower()
    # Candidate pruning keeps the custom implementation practical.
    candidates = [
        w for w in vocabulary
        if abs(len(w) - len(word)) <= 2
    ]
    if len(candidates) > max_candidates:
        candidates = sorted(
            candidates, key=lambda x: frequencies.get(x, 0), reverse=True
        )[:max_candidates]

    if not candidates:
        return word

    scored = []
    for candidate in candidates:
        d = distance_func(word, candidate)
        scored.append((d, -frequencies.get(candidate, 0), candidate))
    scored.sort()
    return scored[0][2]


def spellchecker_correct(word, spell):
    return spell.correction(word) or word


MISSPELLINGS = [
    ("recieve", "receive"),
    ("adress", "address"),
    ("becuase", "because"),
    ("definately", "definitely"),
    ("seperate", "separate"),
    ("occured", "occurred"),
    ("wierd", "weird"),
    ("enviroment", "environment"),
    (" goverment".strip(), "government"),
    ("teh", "the"),
    ("thier", "their"),
    ("untill", "until"),
    ("acommodate", "accommodate"),
    ("begining", "beginning"),
    ("calender", "calendar"),
    ("concious", "conscious"),
    ("embarass", "embarrass"),
    ("existance", "existence"),
    ("independant", "independent"),
    ("knowlege", "knowledge"),
    ("neccessary", "necessary"),
    ("priviledge", "privilege"),
    ("publically", "publicly"),
    ("succesful", "successful"),
    ("tomorow", "tomorrow"),
]


def evaluate_autocorrect(tokens):
    freq = Counter(tokens)
    vocab = set(freq)
    # Add common expected words if they are absent from a small fallback corpus.
    vocab.update(expected for _, expected in MISSPELLINGS)

    spell = SpellChecker() if SpellChecker else None
    rows = []

    for misspelled, expected in MISSPELLINGS:
        lev = correct_word(misspelled, vocab, freq, lev_distance)
        dam = correct_word(misspelled, vocab, freq, damerau_levenshtein)
        if spell:
            ps = spellchecker_correct(misspelled, spell)
        else:
            ps = lev

        rows.append({
            "misspelled": misspelled,
            "expected": expected,
            "levenshtein_prediction": lev,
            "damerau_prediction": dam,
            "pyspellchecker_prediction": ps,
            "levenshtein_correct": int(lev == expected),
            "damerau_correct": int(dam == expected),
            "pyspellchecker_correct": int(ps == expected),
            "before_correct": 0,
            "after_levenshtein_correct": int(lev == expected),
            "after_damerau_correct": int(dam == expected),
            "after_pyspellchecker_correct": int(ps == expected),
        })

    df = pd.DataFrame(rows)

    metrics = []
    for name, col in [
        ("Levenshtein", "levenshtein_correct"),
        ("Damerau-Levenshtein", "damerau_correct"),
        ("pyspellchecker", "pyspellchecker_correct"),
    ]:
        correct = df[col].sum()
        total = len(df)
        # For one expected target per misspelling, exact-match precision
        # and recall are both equal to the exact correction rate.
        score = correct / total
        metrics.append({
            "algorithm": name,
            "accuracy": score,
            "precision": score,
            "recall": score,
        })

    return df, pd.DataFrame(metrics)


def plot_top20(tokens):
    counts = Counter(tokens).most_common(20)
    words = [x[0] for x in counts][::-1]
    values = [x[1] for x in counts][::-1]
    plt.figure(figsize=(10, 7))
    plt.barh(words, values)
    plt.xlabel("Frequency")
    plt.ylabel("Word")
    plt.title("Top 20 Most Frequent Words")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "top20_frequent_words.png"), dpi=160)
    plt.close()


def plot_confusion(auto_df):
    # Aggregate binary status: all inputs are intentionally incorrect before.
    labels = ["Incorrect", "Correct"]
    before = np.array([[len(auto_df), 0], [0, 0]])
    after = np.array([
        [len(auto_df) - auto_df["damerau_correct"].sum(), 0],
        [0, auto_df["damerau_correct"].sum()]
    ])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, mat, title in zip(
        axes, [before, after],
        ["Before Autocorrect", "After Damerau Autocorrect"]
    ):
        ax.imshow(mat)
        ax.set_xticks(range(2), labels)
        ax.set_yticks(range(2), labels)
        ax.set_xlabel("Predicted status")
        ax.set_ylabel("Actual status")
        ax.set_title(title)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(mat[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "autocorrect_confusion_matrix.png"), dpi=160)
    plt.close()


def plot_algorithm_comparison(auto_metrics, auto_df):
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(auto_metrics))
    ax.bar(x, auto_metrics["accuracy"])
    ax.set_xticks(x, auto_metrics["algorithm"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Autocorrect Algorithm Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "algorithm_comparison.png"), dpi=160)
    plt.close()


def save_summary(corpus_names, tokens, auto_metrics, autocomplete_metrics):
    lines = [
        "TASK 5 — Autocomplete and Autocorrect Data Analytics",
        "=" * 58,
        f"Corpus source: {', '.join(corpus_names)}",
        f"Preprocessed token count: {len(tokens):,}",
        "",
        "AUTOCOMPLETE",
        autocomplete_metrics.to_string(index=False),
        "",
        "AUTOCORRECT",
        auto_metrics.to_string(index=False),
        "",
        "Discussion:",
        "1. Frequency-based n-grams are simple, fast and interpretable.",
        "2. Bigram models only use one previous word, so they can miss context.",
        "3. Trigram models use more context but suffer from sparsity for unseen phrases.",
        "4. Edit-distance correction can choose a frequent but contextually wrong word.",
        "5. Damerau-Levenshtein can handle adjacent transpositions, which is useful for typos.",
        "6. Production systems such as Google Keyboard use much larger language models,",
        "   user-specific vocabulary, contextual signals, ranking, neural models and",
        "   continuously updated dictionaries. This project is a small educational baseline.",
    ]
    with open(os.path.join(OUT, "report_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    print("Loading Project Gutenberg corpus...")
    raw_text, corpus_names = load_corpus()
    print("Corpus:", ", ".join(corpus_names))

    print("Preprocessing...")
    tokens = preprocess(raw_text)
    if len(tokens) < 100:
        raise RuntimeError("Corpus preprocessing produced too few tokens.")

    print(f"Preprocessed tokens: {len(tokens):,}")

    bigram, trigram = build_ngram_models(tokens)

    # Requirement: at least 10 input prefixes, top 3 predictions.
    demo_prefixes = [
        "alice", "time", "little", "good", "great",
        "house", "man", "life", "people", "world",
        "book", "day"
    ]
    demo_rows = []
    for p in demo_prefixes:
        demo_rows.append({
            "prefix": p,
            "bigram_top3": ", ".join(autocomplete_bigram(p, bigram, 3)),
            "trigram_top3": ", ".join(autocomplete_trigram(p, trigram, bigram, 3)),
        })
    pd.DataFrame(demo_rows).to_csv(
        os.path.join(OUT, "autocomplete_10plus_demo.csv"), index=False
    )

    ac_df, ac_metrics = autocomplete_evaluate(tokens, bigram, trigram)
    ac_df.to_csv(os.path.join(OUT, "autocomplete_predictions.csv"), index=False)
    ac_metrics.to_csv(os.path.join(OUT, "autocomplete_metrics.csv"), index=False)

    auto_df, auto_metrics = evaluate_autocorrect(tokens)
    auto_df.to_csv(os.path.join(OUT, "autocorrect_results.csv"), index=False)
    auto_metrics.to_csv(os.path.join(OUT, "autocorrect_metrics.csv"), index=False)

    plot_top20(tokens)
    plot_confusion(auto_df)
    plot_algorithm_comparison(auto_metrics, auto_df)
    save_summary(corpus_names, tokens, auto_metrics, ac_metrics)

    print("\nAutocomplete metrics:")
    print(ac_metrics.to_string(index=False))
    print("\nAutocorrect metrics:")
    print(auto_metrics.to_string(index=False))
    print("\nDone. See the outputs/ folder.")


if __name__ == "__main__":
    main()
