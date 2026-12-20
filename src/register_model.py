import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

BASE_DIR = Path(__file__).resolve().parent.parent
CLASSICAL_DIR = BASE_DIR / "models" / "classical"
RESULTS_DIR = BASE_DIR / "results"

EXPERIMENT_NAME = "nlp-issue-triage-benchmark"
REGISTERED_MODEL_NAME = "issue-triage-classifier"


def find_best_classical_artifact() -> Path:
    candidates = sorted(CLASSICAL_DIR.glob("*linear_svm*text_title_body*"))
    if not candidates:
        candidates = sorted(CLASSICAL_DIR.glob("*linear_svm*"))
    if not candidates:
        raise FileNotFoundError(f"linear_svm artifact not found in {CLASSICAL_DIR}")
    return candidates[0]


def load_benchmark_metrics() -> dict:
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "macro_f1" in data:
            return data
        if isinstance(data, dict) and "linear_svm_text_title_body" in data:
            return data["linear_svm_text_title_body"]
    return {}


def main():
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    artifact_path = find_best_classical_artifact()
    model = joblib.load(artifact_path)
    metrics = load_benchmark_metrics()

    with mlflow.start_run(run_name="register_linear_svm_best") as run:
        mlflow.log_param("model_family", "classical_sparse")
        mlflow.log_param("model_name", "linear_svm")
        mlflow.log_param("input_col", "text_title_body")
        mlflow.log_param("artifact_file", artifact_path.name)
        mlflow.log_param("artifact_size_mb", round(artifact_path.stat().st_size / (1024 * 1024), 2))

        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, float(v))

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
        )

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    latest_version = max(versions, key=lambda v: int(v.version)).version

    try:
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "production", latest_version)
        print(f"Registered {REGISTERED_MODEL_NAME} v{latest_version} with alias 'production'")
    except Exception:
        client.transition_model_version_stage(
            name=REGISTERED_MODEL_NAME,
            version=latest_version,
            stage="Production",
            archive_existing_versions=True,
        )
        print(f"Registered {REGISTERED_MODEL_NAME} v{latest_version} in stage 'Production'")

    print(f"Run ID: {run.info.run_id} | Model URI: {model_info.model_uri}")


if __name__ == "__main__":
    main()
