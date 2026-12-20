import argparse
import json
import os
import random
from pathlib import Path
from typing import Any
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

EXPERIMENT_NAME = "nlp-issue-triage-benchmark"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_dir_size_mb(path: Path) -> float:
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total_bytes / (1024 * 1024), 2)


class IssueTriageDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: Any,
        max_length: int = 256,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item: dict[str, torch.Tensor] = {
            key: torch.tensor(val[idx]) for key, val in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def build_compute_metrics():
    def compute_metrics(eval_pred) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        macro_f1 = float(f1_score(labels, predictions, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(labels, predictions, average="weighted", zero_division=0))
        return {
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
        }

    return compute_metrics


def evaluate_split_metrics(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    y_true_idx: np.ndarray,
    id2label: dict[int, str],
    max_length: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict:
    model.eval()
    all_predictions: list[int] = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            batch_preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_predictions.extend(batch_preds.tolist())

    y_pred_arr = np.array(all_predictions)
    target_names = [id2label[i] for i in sorted(id2label.keys())]
    report = classification_report(
        y_true_idx,
        y_pred_arr,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    assert isinstance(report, dict)

    per_class_f1: dict[str, float] = {}
    for label in target_names:
        entry = report.get(label)
        if isinstance(entry, dict) and "f1-score" in entry:
            per_class_f1[label] = round(float(entry["f1-score"]), 4)

    return {
        "macro_f1": round(
            float(f1_score(y_true_idx, y_pred_arr, average="macro", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(y_true_idx, y_pred_arr, average="weighted", zero_division=0)), 4
        ),
        "per_class_f1": per_class_f1,
    }


def train_transformer(
    data_dir: Path,
    output_root: Path,
    results_dir: Path,
    model_name: str,
    input_col: str,
    max_length: int = 256,
    batch_size: int = 16,
    epochs: int = 4,
    lr: float = 3e-5,
    seed: int = 42,
    use_mlflow: bool = True,
) -> None:
    seed_everything(seed)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if use_mlflow:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT_NAME)

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    for df in (train_df, val_df, test_df):
        df[input_col] = df[input_col].fillna("")

    labels_sorted: list[str] = sorted(str(x) for x in train_df["label"].unique())
    label2id: dict[str, int] = {lbl: idx for idx, lbl in enumerate(labels_sorted)}
    id2label: dict[int, str] = {idx: lbl for lbl, idx in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_name)  # type: ignore[no-untyped-call]
    train_labels = [label2id[str(val)] for val in train_df["label"]]
    val_labels = [label2id[str(val)] for val in val_df["label"]]

    train_ds = IssueTriageDataset(
        texts=[str(t) for t in train_df[input_col].tolist()],
        labels=train_labels,
        tokenizer=tokenizer,
        max_length=max_length,
    )
    val_ds = IssueTriageDataset(
        texts=[str(t) for t in val_df[input_col].tolist()],
        labels=val_labels,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    model = AutoModelForSequenceClassification.from_pretrained(  # type: ignore[no-untyped-call]
        model_name,
        num_labels=len(labels_sorted),
        id2label=id2label,
        label2id=label2id,
    )

    safe_model_tag = model_name.replace("/", "__")
    run_dir = output_root / f"{safe_model_tag}_{input_col}"
    run_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    steps_per_epoch = max(1, len(train_ds) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    use_fp16 = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=epochs,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=use_fp16,
        seed=seed,
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=build_compute_metrics(),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    best_model_dir = run_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))  # type: ignore[union-attr]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)  # type: ignore[union-attr]

    val_metrics = evaluate_split_metrics(
        model=model,
        tokenizer=tokenizer,
        texts=[str(t) for t in val_df[input_col].tolist()],
        y_true_idx=np.array(val_labels),
        id2label=id2label,
        max_length=max_length,
        device=device,
    )
    test_labels = np.array([label2id[str(val)] for val in test_df["label"]])
    test_metrics = evaluate_split_metrics(
        model=model,
        tokenizer=tokenizer,
        texts=[str(t) for t in test_df[input_col].tolist()],
        y_true_idx=test_labels,
        id2label=id2label,
        max_length=max_length,
        device=device,
    )

    summary = {
        "model_name": model_name,
        "input_col": input_col,
        "best_model_dir": str(best_model_dir),
        "val": val_metrics,
        "test": test_metrics,
    }
    out_file = results_dir / f"transformer_{safe_model_tag}_{input_col}.json"
    out_file.write_text(json.dumps(summary, indent=2))

    if use_mlflow:
        with mlflow.start_run(run_name=f"train_{safe_model_tag}_{input_col}"):
            mlflow.log_param("stage", "training")
            mlflow.log_param("model_family", "compact_transformer")
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("input_col", input_col)
            mlflow.log_param("max_length", max_length)
            mlflow.log_param("batch_size", batch_size)
            mlflow.log_param("epochs", epochs)
            mlflow.log_param("lr", lr)
            mlflow.log_param("seed", seed)
            mlflow.log_param("best_model_dir", str(best_model_dir))
            mlflow.log_param("artifact_size_mb", get_dir_size_mb(best_model_dir))

            mlflow.log_metric("val_macro_f1", float(val_metrics["macro_f1"]))
            mlflow.log_metric("val_weighted_f1", float(val_metrics["weighted_f1"]))
            mlflow.log_metric("test_macro_f1", float(test_metrics["macro_f1"]))
            mlflow.log_metric("test_weighted_f1", float(test_metrics["weighted_f1"]))

            for lbl, score in test_metrics.get("per_class_f1", {}).items():
                mlflow.log_metric(f"test_f1_{lbl}", float(score))

            mlflow.log_artifact(str(out_file), artifact_path="summaries")

    print(f"Saved best model to {best_model_dir}")
    print(f"Saved metrics to {out_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune compact Transformer for issue triage.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-root", type=Path, default=Path("models/transformers"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--model-name",
        type=str,
        default="distilbert-base-uncased",
        help="e.g. distilbert-base-uncased or nreimers/MiniLM-L6-H384-uncased",
    )
    parser.add_argument(
        "--input-col",
        type=str,
        default="text_title_body",
        choices=["text_title_body", "text_title_only"],
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_transformer(
        data_dir=args.data_dir,
        output_root=args.output_root,
        results_dir=args.results_dir,
        model_name=args.model_name,
        input_col=args.input_col,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        use_mlflow=not args.no_mlflow,
    )
