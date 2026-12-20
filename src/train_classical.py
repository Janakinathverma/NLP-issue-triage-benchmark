import argparse
import json
import os
import re
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

EXPERIMENT_NAME = "nlp-issue-triage-benchmark"

KEYWORD_RULES: list[tuple[str, list[str]]] = [
    (
        "bug",
        [
            "error",
            "exception",
            "traceback",
            "crash",
            "crashes",
            "failed",
            "fail",
            "bug",
            "broken",
            "issue",
            "stack trace",
            "segfault",
        ],
    ),
    (
        "feature",
        [
            "feature",
            "request",
            "support for",
            "add support",
            "enhancement",
            "proposal",
            "allow",
            "ability to",
        ],
    ),
    (
        "docs",
        [
            "docs",
            "documentation",
            "readme",
            "typo",
            "example",
            "examples",
            "docstring",
            "guide",
        ],
    ),
    (
        "question",
        [
            "how do i",
            "how to",
            "why does",
            "why is",
            "question",
            "help",
            "?",
            "clarify",
        ],
    ),
]


def predict_heuristic_row(text: str, fallback_label: str) -> str:
    lower = text.lower()
    scores: dict[str, int] = {}
    for label, keywords in KEYWORD_RULES:
        score = 0
        for kw in keywords:
            if kw == "?":
                score += lower.count("?")
            else:
                pattern = r"\b" + re.escape(kw) + r"\b"
                score += len(re.findall(pattern, lower))
        scores[label] = score

    best_label = max(scores, key=lambda k: scores[k])
    return best_label if scores[best_label] > 0 else fallback_label


def predict_heuristic(texts: pd.Series, fallback_label: str) -> np.ndarray:
    return np.array([predict_heuristic_row(t, fallback_label) for t in texts])


def build_tfidf_vectorizer() -> FeatureUnion:
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=50000,
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class_f1": {
            label: round(metrics["f1-score"], 4)
            for label, metrics in report.items()
            if isinstance(metrics, dict) and "f1-score" in metrics
        },
    }


def run_classical_benchmark(
    data_dir: Path,
    model_dir: Path,
    results_dir: Path,
    input_col: str,
    c_grid: list[float],
    seed: int = 42,
    use_mlflow: bool = True,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if use_mlflow:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT_NAME)

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    for df in (train_df, val_df, test_df):
        df[input_col] = df[input_col].fillna("")

    X_train, y_train = train_df[input_col], train_df["label"].to_numpy()
    X_val, y_val = val_df[input_col], val_df["label"].to_numpy()
    X_test, y_test = test_df[input_col], test_df["label"].to_numpy()

    majority_label = str(train_df["label"].mode().iloc[0])
    metrics_summary: dict[str, dict] = {}

    # 1. Heuristic baseline
    val_heur_pred = predict_heuristic(X_val, majority_label)
    test_heur_pred = predict_heuristic(X_test, majority_label)
    val_heur_metrics = evaluate_predictions(y_val, val_heur_pred)
    test_heur_metrics = evaluate_predictions(y_test, test_heur_pred)
    metrics_summary["heuristic_baseline"] = {
        "val": val_heur_metrics,
        "test": test_heur_metrics,
    }
    print(
        f"[Heuristic] val Macro-F1: {val_heur_metrics['macro_f1']:.4f} | "
        f"test Macro-F1: {test_heur_metrics['macro_f1']:.4f}"
    )

    if use_mlflow:
        with mlflow.start_run(run_name=f"train_heuristic_{input_col}"):
            mlflow.log_param("stage", "training")
            mlflow.log_param("model_family", "heuristic")
            mlflow.log_param("model_name", "heuristic_baseline")
            mlflow.log_param("input_col", input_col)
            mlflow.log_metric("val_macro_f1", float(val_heur_metrics["macro_f1"]))
            mlflow.log_metric("val_weighted_f1", float(val_heur_metrics["weighted_f1"]))
            mlflow.log_metric("test_macro_f1", float(test_heur_metrics["macro_f1"]))
            mlflow.log_metric("test_weighted_f1", float(test_heur_metrics["weighted_f1"]))

    # 2. Tune TF-IDF + Logistic Regression & Linear SVM on validation Macro-F1
    model_specs = {
        "logreg": lambda c: LogisticRegression(
            C=c,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        "linear_svm": lambda c: LinearSVC(
            C=c,
            class_weight="balanced",
            random_state=seed,
        ),
    }

    for name, clf_builder in model_specs.items():
        best_c = None
        best_val_f1 = -1.0
        best_pipe = None

        for c in c_grid:
            pipe = Pipeline(
                [
                    ("tfidf", build_tfidf_vectorizer()),
                    ("clf", clf_builder(c)),
                ]
            )
            pipe.fit(X_train, y_train)
            val_pred = pipe.predict(X_val)
            val_macro_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
            print(f"[{name} | C={c}] val Macro-F1: {val_macro_f1:.4f}")

            if val_macro_f1 > best_val_f1:
                best_val_f1 = val_macro_f1
                best_c = c
                best_pipe = pipe

        assert best_pipe is not None and best_c is not None
        artifact_path = model_dir / f"{name}_{input_col}.joblib"
        joblib.dump(best_pipe, artifact_path)

        val_pred = best_pipe.predict(X_val)
        test_pred = best_pipe.predict(X_test)
        val_metrics = evaluate_predictions(y_val, val_pred)
        test_metrics = evaluate_predictions(y_test, test_pred)
        metrics_summary[name] = {
            "best_c": best_c,
            "artifact_path": str(artifact_path),
            "val": val_metrics,
            "test": test_metrics,
        }
        print(
            f"--> Best [{name}] C={best_c} | "
            f"val Macro-F1: {val_metrics['macro_f1']:.4f} | "
            f"test Macro-F1: {test_metrics['macro_f1']:.4f}\n"
        )

        if use_mlflow:
            with mlflow.start_run(run_name=f"train_{name}_{input_col}"):
                mlflow.log_param("stage", "training")
                mlflow.log_param("model_family", "classical_sparse")
                mlflow.log_param("model_name", name)
                mlflow.log_param("input_col", input_col)
                mlflow.log_param("best_c", best_c)
                mlflow.log_param("seed", seed)
                mlflow.log_param(
                    "artifact_size_mb",
                    round(artifact_path.stat().st_size / (1024 * 1024), 2),
                )
                mlflow.log_metric("val_macro_f1", float(val_metrics["macro_f1"]))
                mlflow.log_metric("val_weighted_f1", float(val_metrics["weighted_f1"]))
                mlflow.log_metric("test_macro_f1", float(test_metrics["macro_f1"]))
                mlflow.log_metric("test_weighted_f1", float(test_metrics["weighted_f1"]))
                mlflow.sklearn.log_model(best_pipe, artifact_path="model")

    out_file = results_dir / f"classical_metrics_{input_col}.json"
    out_file.write_text(json.dumps(metrics_summary, indent=2))
    print(f"Saved metrics to {out_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train heuristic and TF-IDF linear baselines.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/classical"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--input-col",
        type=str,
        default="text_title_body",
        choices=["text_title_body", "text_title_only"],
    )
    parser.add_argument(
        "--c-grid",
        type=float,
        nargs="+",
        default=[0.1, 0.5, 1.0, 2.0, 5.0],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_classical_benchmark(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        results_dir=args.results_dir,
        input_col=args.input_col,
        c_grid=args.c_grid,
        seed=args.seed,
        use_mlflow=not args.no_mlflow,
    )
