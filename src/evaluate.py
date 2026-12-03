import argparse
import json
import time
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def get_dir_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total_bytes / (1024 * 1024), 2)


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def benchmark_classical_model(
    model_path: Path,
    texts: list[str],
    y_true: np.ndarray,
    labels: list[str],
    results_dir: Path,
    batch_sizes: list[int],
    warmup_batches: int = 5,
    timed_batches: int = 50,
) -> dict:
    pipe = joblib.load(model_path)
    y_pred = pipe.predict(texts)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_path = results_dir / f"cm_{model_path.stem}.png"
    save_confusion_matrix_plot(
        cm=cm,
        labels=labels,
        title=f"Confusion Matrix: {model_path.stem}",
        out_path=cm_path,
    )

    latency_ms_per_sample: dict[str, float] = {}
    for bs in batch_sizes:
        batch = texts[:bs] if len(texts) >= bs else texts
        for _ in range(warmup_batches):
            _ = pipe.predict(batch)

        start = time.perf_counter()
        for _ in range(timed_batches):
            _ = pipe.predict(batch)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        ms_per_sample = elapsed_ms / (timed_batches * len(batch))
        latency_ms_per_sample[f"bs_{bs}"] = round(ms_per_sample, 4)

    return {
        "model_type": "classical",
        "artifact_path": str(model_path),
        "artifact_size_mb": get_dir_size_mb(model_path),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "per_class": {
            lbl: {
                "precision": round(report[lbl]["precision"], 4),
                "recall": round(report[lbl]["recall"], 4),
                "f1": round(report[lbl]["f1-score"], 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
        "cpu_latency_ms_per_sample": latency_ms_per_sample,
        "confusion_matrix_path": str(cm_path),
    }


def benchmark_transformer_model(
    best_model_dir: Path,
    texts: list[str],
    y_true: np.ndarray,
    labels: list[str],
    results_dir: Path,
    max_length: int,
    batch_sizes: list[int],
    warmup_batches: int = 3,
    timed_batches: int = 20,
) -> dict:
    cpu_device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(best_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(best_model_dir).to(cpu_device)
    model.eval()

    pred_batches: list[np.ndarray] = []
    eval_bs = 32
    for i in range(0, len(texts), eval_bs):
        enc = tokenizer(
            texts[i : i + eval_bs],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(cpu_device)
        with torch.no_grad():
            logits = model(**enc).logits
            pred_batches.append(torch.argmax(logits, dim=-1).numpy())

    pred_indices = np.concatenate(pred_batches, axis=0)
    id2label = model.config.id2label
    y_pred = np.array([id2label[int(idx)] for idx in pred_indices])

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    run_tag = f"{best_model_dir.parent.name}"
    cm_path = results_dir / f"cm_{run_tag}.png"
    save_confusion_matrix_plot(
        cm=cm,
        labels=labels,
        title=f"Confusion Matrix: {run_tag}",
        out_path=cm_path,
    )

    latency_ms_per_sample: dict[str, float] = {}
    for bs in batch_sizes:
        batch = texts[:bs] if len(texts) >= bs else texts
        enc = tokenizer(
            batch,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        ).to(cpu_device)

        for _ in range(warmup_batches):
            with torch.no_grad():
                _ = model(**enc).logits

        start = time.perf_counter()
        for _ in range(timed_batches):
            with torch.no_grad():
                _ = model(**enc).logits
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        ms_per_sample = elapsed_ms / (timed_batches * len(batch))
        latency_ms_per_sample[f"bs_{bs}"] = round(ms_per_sample, 4)

    return {
        "model_type": "transformer",
        "artifact_path": str(best_model_dir),
        "artifact_size_mb": get_dir_size_mb(best_model_dir),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "per_class": {
            lbl: {
                "precision": round(report[lbl]["precision"], 4),
                "recall": round(report[lbl]["recall"], 4),
                "f1": round(report[lbl]["f1-score"], 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
        "cpu_latency_ms_per_sample": latency_ms_per_sample,
        "confusion_matrix_path": str(cm_path),
    }


def run_evaluation(
    data_dir: Path,
    classical_dir: Path,
    transformer_dir: Path,
    results_dir: Path,
    input_col: str,
    max_length: int = 256,
    batch_sizes: list[int] | None = None,
) -> None:
    if batch_sizes is None:
        batch_sizes = [1, 32]
    results_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(data_dir / "test.csv")
    test_df[input_col] = test_df[input_col].fillna("")
    texts = test_df[input_col].tolist()
    y_true = test_df["label"].to_numpy()
    labels = sorted(test_df["label"].unique())

    all_results: dict[str, dict] = {}

    if classical_dir.exists():
        for model_file in sorted(classical_dir.glob(f"*_{input_col}.joblib")):
            key = model_file.stem
            print(f"Evaluating classical model: {key}")
            all_results[key] = benchmark_classical_model(
                model_path=model_file,
                texts=texts,
                y_true=y_true,
                labels=labels,
                results_dir=results_dir,
                batch_sizes=batch_sizes,
            )

    if transformer_dir.exists():
        for best_dir in sorted(transformer_dir.glob(f"*_{input_col}/best_model")):
            key = best_dir.parent.name
            print(f"Evaluating transformer model: {key}")
            all_results[key] = benchmark_transformer_model(
                best_model_dir=best_dir,
                texts=texts,
                y_true=y_true,
                labels=labels,
                results_dir=results_dir,
                max_length=max_length,
                batch_sizes=batch_sizes,
            )

    out_json = results_dir / f"evaluation_benchmark_{input_col}.json"
    out_json.write_text(json.dumps(all_results, indent=2))
    print(f"Saved evaluation benchmark to {out_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Macro-F1, confusion matrices, CPU latency, and model sizes."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--classical-dir", type=Path, default=Path("models/classical"))
    parser.add_argument("--transformer-dir", type=Path, default=Path("models/transformers"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--input-col",
        type=str,
        default="text_title_body",
        choices=["text_title_body", "text_title_only"],
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        data_dir=args.data_dir,
        classical_dir=args.classical_dir,
        transformer_dir=args.transformer_dir,
        results_dir=args.results_dir,
        input_col=args.input_col,
        max_length=args.max_length,
        batch_sizes=args.batch_sizes,
    )