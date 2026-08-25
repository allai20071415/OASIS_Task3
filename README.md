# TASK 5 — Autocomplete and Autocorrect Data Analytics

A runnable NLP project implementing and comparing autocomplete and autocorrect algorithms.

## Features
- Downloads/loads a Project Gutenberg corpus using NLTK.
- NLP preprocessing: tokenisation, lowercasing, punctuation removal, stopword removal.
- Frequency-based bigram and trigram autocomplete.
- Top-3 predictions for at least 10 prefixes.
- Custom Levenshtein and Damerau-Levenshtein autocorrect.
- Evaluation on 20+ deliberately misspelled words.
- Precision, recall, accuracy, and confusion matrix.
- Top-20 frequent-word bar chart.
- Autocomplete comparison chart.
- Autocorrect comparison chart.
- Jupyter Notebook version.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python -m nltk.downloader punkt stopwords gutenberg
python src/task5_nlp_analytics.py
```

The script creates all evaluation results and charts inside `outputs/`.

If the NLTK Gutenberg corpus cannot be downloaded, the program automatically uses an embedded fallback corpus so the project remains runnable.

## Main output files
- `outputs/top20_frequent_words.png`
- `outputs/autocomplete_predictions.csv`
- `outputs/autocomplete_metrics.csv`
- `outputs/autocorrect_results.csv`
- `outputs/autocorrect_metrics.csv`
- `outputs/autocorrect_confusion_matrix.png`
- `outputs/algorithm_comparison.png`
- `outputs/report_summary.txt`

## Dataset
The preferred corpus is the NLTK Project Gutenberg collection. This follows the task's self-sourcing requirement and uses public-domain text.

## Notes
The uploaded `creditcard.csv` file is unrelated to Task 5 and is intentionally not used.
