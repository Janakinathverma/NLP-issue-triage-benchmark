
# Technical Issue & Bug Triage: Classical NLP vs. Compact Transformer Benchmarking

A self-contained Natural Language Processing (NLP) benchmarking study evaluating classical sparse text representations against compact pretrained Transformer architectures for automated software issue and ticket triage. Rather than treating model selection purely as a leaderboard exercise, this project systematically measures trade-offs across **Macro-**$F_1$, **CPU inference latency**, **model artifact footprint**, **input representation ablations**, and **linguistic failure modes**.

## Core Research Questions

1. **Representation & Model Trade-offs:** How much Macro-$F_1$ gain does fine-tuning a compact Transformer (`distilbert-base-uncased` / `nreimers/MiniLM-L6-H384-uncased`) provide over tuned **TF-IDF + Logistic Regression / Linear SVM** baselines on technical issue text?

2. **Compute & Latency Efficiency:** What is the CPU inference latency gap ($\text{ms/sample}$ at batch sizes `1` and `32`) and disk footprint difference between sparse linear pipelines and compact neural models?

3. **Failure Modes & Input Sensitivity:** How much signal comes from the issue title alone versus title + body, and where do models fail across short (`< 20` tokens), medium (`20–128` tokens), and long (`> 128` tokens) tickets?

## Held-Out Test Benchmark Results (`text_title_body`)

| Model | Family | Test Macro-$F_1$ | Test Weighted-$F_1$ | CPU Latency `bs=1` (ms/sample) | CPU Latency `bs=32` (ms/sample) | Artifact Size (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Linear SVM** | Classical Sparse | **0.8794** | **0.9388** | **8.80** | 1.75 | **6.60** |
| **TF-IDF + Logistic Regression** | Classical Sparse | 0.8559 | 0.9261 | 8.97 | **1.75** | **6.60** |
| **DistilBERT (`distilbert-base-uncased`)** | Compact Transformer | 0.8423 | 0.9233 | 89.99 | 92.30 | 256.12 |

### Key Empirical Findings

* **Sparse Linear Models Beat Fine-Tuned DistilBERT on Technical Issue Text:** **TF-IDF (word + character n-grams) + Linear SVM** achieved the strongest **Test Macro-**$F_1$ (**0.8794**) and **Weighted-**$F_1$ (**0.9388**), outperforming fine-tuned **DistilBERT** (**0.8423** Macro-$F_1$) while running **~10.2× faster** at single-sample CPU inference (`8.80 ms` vs. `89.99 ms`) and using **~38.8× less disk space** (`6.60 MB` vs. `256.12 MB`). Because software issue reports contain exact lexical signals, error identifiers, and file/API tokens—and minority categories (`docs`: 36 test samples, `question`: 38 test samples) have limited training examples—regularized character + word n-grams generalize better than dense subword embeddings here.
* **Per-Class Performance (`linear_svm_text_title_body`):** Majority classes `bug` ($F_1 = 0.9614$, support `452`) and `feature` ($F_1 = 0.9347$, support `198`) achieve high precision and recall, whereas `question` ($F_1 = 0.8611$, support `38`) and `docs` ($F_1 = 0.7606$, support `36`) account for most cross-class confusion (most notably true `docs` tickets misclassified as `bug`).
* **Length Sensitivity:** Short issues (`< 20` tokens) reach **0.9530** Macro-$F_1$, whereas medium (`20–128` tokens: **0.8671**) and long issues (`> 128` tokens: **0.8542**) see lower Macro-$F_1$ due to issue-template boilerplate, stack traces, and multi-intent descriptions.

## Repository Structure

```text
NLP-issue-triage-benchmark/
├── data/
│   └── processed/              # Stratified train.csv, val.csv, test.csv (generated)
├── models/
│   ├── classical/              # Saved TF-IDF + LinearSVC / LogisticRegression pipelines
│   └── transformers/           # Saved fine-tuned DistilBERT / MiniLM checkpoints
├── notebooks/                  # Exploratory data analysis & qualitative error inspection
├── results/                    # Benchmark JSONs, confusion matrix PNGs, and error CSVs
├── src/
│   ├── prepare_data.py         # Label normalization, deduplication, and stratified splitting
│   ├── train_classical.py      # Keyword heuristic + TF-IDF (word + char n-grams) models
│   ├── train_transformer.py    # Hugging Face DistilBERT / MiniLM fine-tuning script
│   ├── evaluate.py             # Test Macro-F1, confusion matrices, CPU latency & disk size
│   └── error_analysis.py       # Length-bucket slicing, title vs. body ablation & error export
├── app.py                      # Interactive Streamlit benchmark & live triage dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

## Environment Setup

Create and activate a Python virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Tip for CPU Training:** If running on a laptop without a dedicated GPU, run training and Streamlit commands directly from an Ubuntu terminal using `.venv/bin/python` (or `nohup`) to avoid IDE memory pressure.

## End-to-End Experimental Workflow

### 1. Data Preparation & Leakage-Free Splitting

Normalizes triage labels (`bug`, `feature`, `question`, `docs`), deduplicates identical/near-duplicate issues **prior** to splitting, and generates stratified `70% / 15% / 15%` splits:

```bash
python src/prepare_data.py --output-dir data/processed --seed 42
```

*(Pass `--input-csv path/to/issues.csv` if using a local dataset.)*

### 2. Classical Sparse Baselines (Heuristic, Logistic Regression & Linear SVM)

Fits word `(1, 2)` and character `char_wb (3, 5)` TF-IDF features strictly on `train.csv` and tunes regularization `C` on `val.csv` using Macro-$F_1$:

```bash
# Full text (Title + Body)
python src/train_classical.py --input-col text_title_body

# Title-only ablation
python src/train_classical.py --input-col text_title_only
```

### 3. Compact Pretrained Transformer Fine-Tuning

Fine-tunes `distilbert-base-uncased` (or `nreimers/MiniLM-L6-H384-uncased`) with AdamW, linear warmup/decay, and early stopping on validation Macro-$F_1$:

```bash
# DistilBERT on Title + Body
python src/train_transformer.py \
  --model-name distilbert-base-uncased \
  --input-col text_title_body \
  --max-length 256 \
  --batch-size 16 \
  --epochs 4

# Optional: Title-only ablation or MiniLM comparison
python src/train_transformer.py \
  --model-name nreimers/MiniLM-L6-H384-uncased \
  --input-col text_title_body
```

### 4. Quantitative Evaluation & CPU Latency Benchmarking

Evaluates all saved classical and neural artifacts on `test.csv`, generating confusion matrices, per-class precision/recall/$F_1$, model artifact sizes (MB), and warmed-up CPU inference latency ($\text{ms/sample}$ for batch sizes `1` and `32`):

```bash
python src/evaluate.py --input-col text_title_body
python src/evaluate.py --input-col text_title_only
```

### 5. Structured Error & Ablation Analysis

Slices test predictions across token-length buckets (`<20`, `20-128`, `>128`), compares *title-only* vs. *title + body* Macro-$F_1$, and exports misclassified samples to `results/errors_*.csv`:

```bash
python src/error_analysis.py --input-col text_title_body
python src/error_analysis.py --input-col text_title_only
```

## Interactive Streamlit Dashboard

Launch the Streamlit dashboard to inspect model trade-offs, confusion matrices, length-bucket sensitivity, misclassified tickets, and live predictions:

```bash
streamlit run app.py
```

## Evaluation Metrics Summary

* **Macro-**$F_1$ **Score** (primary metric weighting minority and majority issue categories equally):
  $$
  \text{Macro-}F_1 = \frac{1}{C} \sum_{c=1}^{C} \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}
  $$
* **Deployment Efficiency:** CPU latency ($\text{ms/sample}$ at `batch_size=1` and `batch_size=32`) and serialized artifact footprint on disk ($\text{MB}$).
* **Diagnostic Slices:** Input representation ablation (`text_title_only` vs. `text_title_body`), token-length sensitivity (`<20`, `20-128`, `>128`), and qualitative error categorization.


## Results

<img width="1050" height="750" alt="cm_logreg_text_title_only" src="https://github.com/user-attachments/assets/8a8c511c-72ea-4188-a9b6-b93a5bf2c72b" />

<img width="1050" height="750" alt="cm_logreg_text_title_body" src="https://github.com/user-attachments/assets/1fe5a563-2ee9-4119-bb98-905da796df98" />

<img width="1050" height="750" alt="cm_linear_svm_text_title_only" src="https://github.com/user-attachments/assets/a6061f99-2ac0-4c22-b271-6584eb060c06" />

<img width="1050" height="750" alt="cm_linear_svm_text_title_body" src="https://github.com/user-attachments/assets/655e7435-5f81-4f6c-8f33-c693cdf1603d" />
