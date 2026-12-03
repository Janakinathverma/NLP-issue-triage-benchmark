# Technical Issue & Bug Triage: Classical NLP vs. Compact Transformer Benchmarking

## Overview

A self-contained Natural Language Processing (NLP) benchmarking study evaluating classical sparse text representations against compact pretrained Transformer architectures for automated software issue and ticket triage. Rather than treating model selection purely as a leaderboard exercise, this experiment systematically measures the trade-offs between classification quality, inference latency, model footprint, and concrete linguistic failure modes.

## Motivation & Problem Statement

In software engineering and technical support workflows, incoming issues (e.g., bug reports, feature requests, documentation gaps, and usage questions) require rapid routing. While large pretrained language models offer strong semantic representations, lightweight linear baselines over n-gram features often achieve competitive performance at a fraction of the computational cost.

This project investigates three core questions:

1. **Representation & Model Trade-offs:** How much Macro-F1 gain does fine-tuning a compact Transformer (**DistilBERT** / **MiniLM**) provide over a tuned **TF-IDF + Linear SVM / Logistic Regression** baseline on technical text?
2. **Compute & Latency Efficiency:** What is the inference latency (milliseconds per sample on CPU) and memory footprint gap between sparse linear models and compact neural models?
3. **Failure Modes & Ambiguity:** Which text patterns (e.g., stack traces, code snippets, short descriptions, or overlapping bug vs. question phrasing) cause consistent misclassifications across both model families?

## Tech Stack

* **Language & Core Data Tools:** Python, Pandas, NumPy
* **Classical NLP & Baselines:** Scikit-learn (`TfidfVectorizer`, `LinearSVC`, `LogisticRegression`)
* **Neural NLP & Transformers:** PyTorch, Hugging Face `transformers` & `datasets` (e.g., `distilbert-base-uncased` or `microsoft/MiniLM-L12-H384-uncased`)
* **Evaluation & Visualization:** Matplotlib / Seaborn, Scikit-learn metrics

## Methodology & Experimental Design

### 1. Dataset Preparation & Leakage-Free Splitting

* Use a public multi-class technical issue, support ticket, or categorized text dataset (e.g., GitHub Issue Classification / Stack Overflow tag subset) normalized into clean, well-defined triage categories.
* Deduplicate identical or near-duplicate issue titles/bodies prior to splitting to prevent train-test leakage.
* Create stratified train, validation, and held-out test splits with fixed random seeds, fitting all TF-IDF vocabularies and scalers strictly on the training split.

### 2. Baselines & Model Suite

* **Majority / Heuristic Keyword Baseline:** Simple rule-based baseline matching common lexical cues (e.g., `"error"`, `"exception"`, `"feature"`, `"docs"`) to establish a lower performance bound.
* **Classical Sparse Baselines:**
  * **TF-IDF (word + character n-grams) + Logistic Regression**
  * **TF-IDF (word + character n-grams) + Linear SVM** (with `C` and class-weighting tuned on validation)
* **Compact Pretrained Transformers:**
  * Fine-tuned **DistilBERT** (`distilbert-base-uncased`) with controlled sequence truncation (e.g., `max_length = 256`), AdamW optimizer, linear warmup/decay schedule, and early stopping on validation Macro-F1.
  * *(Optional comparison)* **MiniLM** (`nreimers/MiniLM-L6-H384-uncased`) to evaluate a smaller Transformer checkpoint.

### 3. Quantitative Evaluation Metrics

Models are evaluated across both predictive quality and deployment efficiency on the held-out test set:

* **Macro-$F_1$ Score** (primary metric to weight minority and majority issue categories equally):
  $$
  \text{Macro-}F_1 = \frac{1}{C} \sum_{c=1}^{C} \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}
  $$
* **Per-Class Precision, Recall, and Support** to detect class-specific weaknesses
* **Confusion Matrix** to quantify systematic cross-category confusion
* **CPU Inference Latency (ms/sample)** measured over batch size `1` and batch size `32` after warmup runs
* **Model Artifact Size (MB)** on disk

### 4. Structured Error & Ablation Analysis

Beyond aggregate metrics, the study includes a dedicated diagnostic breakdown:

* **Input Representation Ablation:** Compare *title-only* vs. *title + body* inputs to measure how much signal comes from concise summaries versus longer descriptions containing stack traces or logs.
* **Text Length Sensitivity:** Bucket test samples by token length (short `< 20` tokens, medium `20–128` tokens, long `> 128` tokens) to see where truncation or sparse features degrade.
* **Qualitative Failure Taxonomy:** Manually inspect 20–30 misclassified test examples and group errors into clear categories (e.g., *ambiguous user intent*, *code/log noise*, *multi-label overlap*, and *domain jargon*).

## Repository Structure

```text
nlp-issue-triage-benchmark/
├── data/                   # Dataset download script and preprocessing notes
├── src/
│   ├── prepare_data.py     # Deduplication, cleaning, and stratified splitting
│   ├── train_classical.py  # TF-IDF + Logistic Regression / Linear SVM pipeline
│   ├── train_transformer.py# Hugging Face DistilBERT / MiniLM fine-tuning script
│   ├── evaluate.py         # Macro-F1, confusion matrix, and CPU latency benchmark
│   └── error_analysis.py   # Length-bucket slicing and misclassified sample export
├── results/                # Saved metrics tables, plots, and error inspection CSVs
├── notebooks/              # Exploratory data analysis and error taxonomy review
├── requirements.txt
└── README.md
```

## Reproducibility & Next Steps

* Fix random seeds across Python, NumPy, and PyTorch (`torch.manual_seed`), and save all validation/test metrics and latency measurements to structured JSON/CSV files.
* Extend the benchmark with confidence calibration (temperature scaling) and selective abstention so low-confidence tickets can be routed to human triage.