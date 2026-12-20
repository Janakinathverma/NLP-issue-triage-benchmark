import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_LABEL_MAP = {
    "bug": "bug",
    "type: bug": "bug",
    "kind/bug": "bug",
    "enhancement": "feature",
    "feature": "feature",
    "type: feature": "feature",
    "kind/feature": "feature",
    "question": "question",
    "type: question": "question",
    "support": "question",
    "documentation": "docs",
    "docs": "docs",
    "type: docs": "docs",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_whitespace(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def canonical_dedup_key(title: str, body: str) -> str:
    combined = f"{title} {body}".lower()
    combined = re.sub(r"[^a-z0-9\s]", " ", combined)
    return re.sub(r"\s+", " ", combined).strip()


def load_raw_data(input_csv: Path | None) -> pd.DataFrame:
    if input_csv is not None:
        df = pd.read_csv(input_csv)
    else:
        from datasets import load_dataset

        ds = load_dataset("sharjeelyunus/github-issues-dataset", split="train")
        df = ds.to_pandas()
    return df


def prepare_dataset(
    input_csv: Path | None,
    output_dir: Path,
    manifest_path: Path = Path("data/manifest.json"),
    seed: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw_data(input_csv)

    # Standardize expected columns if dataset uses variant names
    col_map = {}
    for candidate in ["title", "issue_title", "summary"]:
        if candidate in df.columns:
            col_map["title"] = candidate
            break
    for candidate in ["body", "description", "text", "issue_body"]:
        if candidate in df.columns:
            col_map["body"] = candidate
            break
    for candidate in ["label", "labels", "category", "issue_type", "tag"]:
        if candidate in df.columns:
            col_map["label"] = candidate
            break

    missing = {"title", "body", "label"} - set(col_map.keys())
    if missing:
        raise ValueError(
            f"Missing required columns {missing}. Found columns: {list(df.columns)}"
        )

    clean_df = pd.DataFrame(
        {
            "title": df[col_map["title"]].map(normalize_whitespace),
            "body": df[col_map["body"]].map(normalize_whitespace),
            "raw_label": df[col_map["label"]].astype(str).str.strip().str.lower(),
        }
    )

    clean_df["label"] = clean_df["raw_label"].map(DEFAULT_LABEL_MAP)
    clean_df = clean_df.dropna(subset=["label"])
    clean_df = clean_df[(clean_df["title"] != "") | (clean_df["body"] != "")].copy()

    # Deduplicate prior to train/val/test split to prevent leakage
    before_dedup = len(clean_df)
    clean_df["dedup_key"] = [
        canonical_dedup_key(t, b)
        for t, b in zip(clean_df["title"], clean_df["body"])
    ]
    clean_df = clean_df.drop_duplicates(subset=["dedup_key"]).drop(columns=["dedup_key"])
    after_dedup = len(clean_df)

    clean_df["text_title_only"] = clean_df["title"]
    clean_df["text_title_body"] = (
        clean_df["title"] + "\n\n" + clean_df["body"]
    ).str.strip()
    clean_df = clean_df[["title", "body", "text_title_only", "text_title_body", "label"]]
    clean_df = clean_df.reset_index(drop=True)

    # Stratified split into train, val, and test
    temp_size = val_size + test_size
    train_df, temp_df = train_test_split(
        clean_df,
        test_size=temp_size,
        stratify=clean_df["label"],
        random_state=seed,
    )
    relative_test_size = test_size / temp_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(input_csv) if input_csv else "sharjeelyunus/github-issues-dataset",
        "seed": seed,
        "rows_before_dedup": before_dedup,
        "rows_after_dedup": after_dedup,
        "duplicates_removed": before_dedup - after_dedup,
        "splits": {
            "train": {
                "path": str(train_path),
                "rows": len(train_df),
                "sha256": file_sha256(train_path),
                "label_counts": train_df["label"].value_counts().to_dict(),
            },
            "val": {
                "path": str(val_path),
                "rows": len(val_df),
                "sha256": file_sha256(val_path),
                "label_counts": val_df["label"].value_counts().to_dict(),
            },
            "test": {
                "path": str(test_path),
                "rows": len(test_df),
                "sha256": file_sha256(test_path),
                "label_counts": test_df["label"].value_counts().to_dict(),
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Saved splits to {output_dir} (train={len(train_df)}, val={len(val_df)}, test={len(test_df)})")
    print(f"Saved manifest to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deduplicated issue triage dataset splits.")
    parser.add_argument("--input-csv", type=Path, default=None, help="Optional local CSV path")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--manifest-path", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    args = parser.parse_args()

    prepare_dataset(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        manifest_path=args.manifest_path,
        seed=args.seed,
        val_size=args.val_size,
        test_size=args.test_size,
    )


if __name__ == "__main__":
    main()
