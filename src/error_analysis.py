import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def assign_length_bucket(text: str) -> str:
    token_count = len(str(text).split())
    if token_count < 20:
        return "<20"
    if token_count <= 128:
        return "20-128"
    return ">128"


def compute_bucket_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    buckets: np.ndarray,
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for bucket in ["<20", "20-128", ">128"]:
        mask = buckets == bucket
        if np.sum(mask) == 0:
            result[bucket] = None
        else:
            score = float(
                f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)
            )
            result[bucket] = round(score, 4)
    return result


def predict_classical(model_path: Path, texts: list[str]) -> np.ndarray:
    pipe = joblib.load(model_path)
    return np.asarray(pipe.predict(texts))


def predict_transformer(
    best_model_dir: Path,
    texts: list[str],
    max_length: int = 256,
    batch_size: int = 32,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(best_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(best_model_dir).to(device)
    model.eval()
    id2label = model.config.id2label

    preds_all: list[str] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            batch_idx = torch.argmax(logits, dim=-1).cpu().numpy()
        preds_all.extend([id2label[int(i)] for i in batch_idx])
    return np.asarray(preds_all)


def export_misclassified(
    test_df: pd.DataFrame,
    text_col: str,
    y_pred: np.ndarray,
    buckets: np.ndarray,
    out_csv: Path,
) -> int:
    y_true = test_df["label"].to_numpy()
    wrong_mask = y_true != y_pred

    err_df = pd.DataFrame(
        {
            "row_index": test_df.index[wrong_mask],
            "length_bucket": buckets[wrong_mask],
            "token_count": [len(str(t).split()) for t in test_df[text_col].to_numpy()[wrong_mask]],
            "true_label": y_true[wrong_mask],
            "pred_label": y_pred[wrong_mask],
            "title": test_df["title"].fillna("").to_numpy()[wrong_mask]
            if "title" in test_df.columns
            else "",
            "text": test_df[text_col].to_numpy()[wrong_mask],
        }
    )
    err_df.to_csv(out_csv, index=False)
    return int(len(err_df))


def build_ablation_summary(results_dir: Path) -> dict | None:
    body_path = results_dir / "evaluation_benchmark_text_title_body.json"
    title_path = results_dir / "evaluation_benchmark_text_title_only.json"
    if not (body_path.exists() and title_path.exists()):
        return None

    body_data = json.loads(body_path.read_text())
    title_data = json.loads(title_path.read_text())

    common_models = sorted(set(body_data.keys()) & set(title_data.keys()))
    ablation: dict[str, dict] = {}
    for model_key in common_models:
        body_f1 = body_data[model_key]["test_macro_f1"]
        title_f1 = title_data[model_key]["test_macro_f1"]
        ablation[model_key] = {
            "title_only_macro_f1": title_f1,
            "title_plus_body_macro_f1": body_f1,
            "delta_body_minus_title": round(body_f1 - title_f1, 4),
        }

    ablation_file = results_dir / "ablation_title_vs_body.json"
    ablation_file.write_text(json.dumps(ablation, indent=2))
    return ablation


def run_error_analysis(
    data_dir: Path,
    classical_dir: Path,
    transformer_dir: Path,
    results_dir: Path,
    input_col: str,
    max_length: int = 256,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(data_dir / "test.csv")
    test_df[input_col] = test_df[input_col].fillna("")
    texts = test_df[input_col].tolist()
    y_true = test_df["label"].to_numpy()
    buckets = np.array([assign_length_bucket(t) for t in texts])

    bucket_counts = {
        b: int(np.sum(buckets == b)) for b in ["<20", "20-128", ">128"]
    }
    report: dict[str, dict] = {
        "input_col": input_col,
        "test_bucket_counts": bucket_counts,
        "models": {},
    }

    if classical_dir.exists():
        for model_file in sorted(classical_dir.glob(f"*_{input_col}.joblib")):
            key = model_file.stem
            y_pred = predict_classical(model_file, texts)
            err_csv = results_dir / f"errors_{key}.csv"
            num_errors = export_misclassified(test_df, input_col, y_pred, buckets, err_csv)
            report["models"][key] = {
                "bucket_macro_f1": compute_bucket_macro_f1(y_true, y_pred, buckets),
                "misclassified_count": num_errors,
                "errors_csv": str(err_csv),
            }
            print(f"[{key}] misclassified: {num_errors} -> {err_csv}")

    if transformer_dir.exists():
        for best_dir in sorted(transformer_dir.glob(f"*_{input_col}/best_model")):
            key = best_dir.parent.name
            y_pred = predict_transformer(best_dir, texts, max_length=max_length)
            err_csv = results_dir / f"errors_{key}.csv"
            num_errors = export_misclassified(test_df, input_col, y_pred, buckets, err_csv)
            report["models"][key] = {
                "bucket_macro_f1": compute_bucket_macro_f1(y_true, y_pred, buckets),
                "misclassified_count": num_errors,
                "errors_csv": str(err_csv),
            }
            print(f"[{key}] misclassified: {num_errors} -> {err_csv}")

    ablation = build_ablation_summary(results_dir)
    if ablation is not None:
        report["title_vs_body_ablation"] = ablation

    out_json = results_dir / f"error_analysis_{input_col}.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved error analysis to {out_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run length-bucket slicing, ablation check, and error CSV export."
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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_error_analysis(
        data_dir=args.data_dir,
        classical_dir=args.classical_dir,
        transformer_dir=args.transformer_dir,
        results_dir=args.results_dir,
        input_col=args.input_col,
        max_length=args.max_length,
    )