import json
import os
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Issue Triage Benchmark Dashboard",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text())
    return None


def map_model_key_for_api(model_key: str) -> str:
    key = model_key.lower()
    if "svm" in key:
        return "linear_svm"
    if "logreg" in key or "logistic" in key:
        return "logreg"
    if "distilbert" in key or "transformer" in key:
        return "distilbert"
    return "linear_svm"


def predict_via_api(text: str, model_key: str) -> dict | None:
    api_model = map_model_key_for_api(model_key)
    payload = {
        "title": text.strip(),
        "body": "",
        "model": api_model,
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


@st.cache_resource
def load_classical_model(model_path_str: str):
    return joblib.load(Path(model_path_str))


@st.cache_resource
def load_transformer_model(model_dir_str: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cpu")
    model_dir = Path(model_dir_str)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    return tokenizer, model, device


def predict_single_text(
    text: str,
    model_key: str,
    model_meta: dict,
    max_length: int = 256,
) -> tuple[str, dict[str, float] | None]:
    artifact_path = model_meta.get("artifact_path", "")
    model_type = model_meta.get("model_type", "")

    if model_type == "classical" and artifact_path and Path(artifact_path).exists():
        pipe = load_classical_model(artifact_path)
        pred = str(pipe.predict([text])[0])
        probs: dict[str, float] | None = None
        if hasattr(pipe, "predict_proba"):
            raw_probs = pipe.predict_proba([text])[0]
            classes = [str(c) for c in pipe.classes_]
            probs = {cls: round(float(p), 4) for cls, p in zip(classes, raw_probs)}
        return pred, probs

    if model_type == "transformer" and artifact_path and Path(artifact_path).exists():
        try:
            import torch
        except ImportError:
            return (
                "(Transformer inference is disabled in the lightweight container; install torch & transformers to run locally.)",
                None,
            )

        tokenizer, model, device = load_transformer_model(artifact_path)
        enc = tokenizer(
            [text],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            soft_probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        pred_idx = int(np.argmax(soft_probs))
        id2label = model.config.id2label
        pred = str(id2label[pred_idx])
        probs = {
            str(id2label[i]): round(float(p), 4) for i, p in enumerate(soft_probs)
        }
        return pred, probs

    return f"(Artifact not loaded for {model_key})", None


def plot_f1_comparison(comp_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")

    models = comp_df["Model"].tolist()
    macro_scores = comp_df["Test Macro-F1"].astype(float).tolist()
    weighted_scores = comp_df["Test Weighted-F1"].astype(float).tolist()

    x = np.arange(len(models))
    width = 0.35

    rects1 = ax.bar(x - width / 2, macro_scores, width, label="Test Macro-F1", color="#4DA8DA")
    rects2 = ax.bar(x + width / 2, weighted_scores, width, label="Test Weighted-F1", color="#1F6FEB")

    ax.set_ylabel("F1 Score", color="white")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", color="white", fontsize=9)
    ax.tick_params(axis="y", colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")
    ax.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="white")

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="white",
            fontsize=8,
        )
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="white",
            fontsize=8,
        )

    fig.tight_layout()
    return fig


def plot_latency_comparison(comp_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")

    models = comp_df["Model"].tolist()
    latencies = comp_df["Latency bs=1 (ms/sample)"].astype(float).tolist()

    x = np.arange(len(models))
    bars = ax.bar(x, latencies, width=0.45, color="#58A6FF")

    ax.set_ylabel("ms / sample (log/linear scale)", color="white")
    ax.set_ylim(0, max(latencies) * 1.18 if latencies else 100)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", color="white", fontsize=9)
    ax.tick_params(axis="y", colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#888888")

    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f} ms",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="white",
            fontsize=8.5,
        )

    fig.tight_layout()
    return fig


st.title("Technical Issue & Bug Triage: Classical vs. Transformer Benchmark")
st.caption(
    "Compare Macro-F1, CPU latency, model size, input ablations, length buckets, and error modes."
)

input_col = st.sidebar.selectbox(
    "Input Representation",
    options=["text_title_body", "text_title_only"],
    index=0,
)

eval_data = load_json_if_exists(RESULTS_DIR / f"evaluation_benchmark_{input_col}.json")
error_data = load_json_if_exists(RESULTS_DIR / f"error_analysis_{input_col}.json")
ablation_data = load_json_if_exists(RESULTS_DIR / "ablation_title_vs_body.json")

if not eval_data:
    st.warning(
        f"No evaluation JSON found for `{input_col}` yet at `results/evaluation_benchmark_{input_col}.json`. "
        "Run `src/evaluate.py` first (or check another input representation in the sidebar)."
    )
    st.stop()

# 1. Model Comparison Table & Charts
st.header("1. Test Performance & Efficiency Overview")

rows = []
for model_name, metrics in eval_data.items():
    lat = metrics.get("cpu_latency_ms_per_sample", {})
    rows.append(
        {
            "Model": model_name,
            "Type": metrics.get("model_type", ""),
            "Test Macro-F1": metrics.get("test_macro_f1"),
            "Test Weighted-F1": metrics.get("test_weighted_f1"),
            "Latency bs=1 (ms/sample)": lat.get("bs_1"),
            "Latency bs=32 (ms/sample)": lat.get("bs_32"),
            "Artifact Size (MB)": metrics.get("artifact_size_mb"),
        }
    )

comp_df = pd.DataFrame(rows)
st.dataframe(comp_df, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Test Macro-F1 & Weighted-F1 by Model")
    fig_f1 = plot_f1_comparison(comp_df)
    st.pyplot(fig_f1, use_container_width=True)
    plt.close(fig_f1)

with col2:
    st.subheader("CPU Latency (ms/sample, batch size = 1)")
    fig_lat = plot_latency_comparison(comp_df)
    st.pyplot(fig_lat, use_container_width=True)
    plt.close(fig_lat)

# 2. Confusion Matrix & Per-Class Metrics
st.header("2. Confusion Matrix & Per-Class Breakdown")
selected_model = st.selectbox("Select Model for Detailed Inspection", options=list(eval_data.keys()))
selected_metrics = eval_data[selected_model]

cm_col, cls_col = st.columns([1, 1.2])
with cm_col:
    cm_path_str = selected_metrics.get("confusion_matrix_path", "")
    if cm_path_str and Path(cm_path_str).exists():
        st.image(cm_path_str, caption=f"Confusion Matrix — {selected_model}", use_container_width=True)
    else:
        st.info("Confusion matrix image not found for this model.")

with cls_col:
    per_class = selected_metrics.get("per_class", {})
    if per_class:
        cls_df = pd.DataFrame.from_dict(per_class, orient="index")
        cls_df.index.name = "Class"
        st.dataframe(cls_df, use_container_width=True)

# 3. Length Buckets & Ablation
st.header("3. Length Buckets & Title vs. Title+Body Ablation")
ab_col1, ab_col2 = st.columns(2)

with ab_col1:
    st.subheader("Length Bucket Macro-F1")
    if error_data and selected_model in error_data.get("models", {}):
        bucket_scores = error_data["models"][selected_model].get("bucket_macro_f1", {})
        b_df = pd.DataFrame(
            [{"Bucket": k, "Macro-F1": v} for k, v in bucket_scores.items()]
        )
        st.dataframe(b_df, use_container_width=True)
    else:
        st.info("Run `src/error_analysis.py` to populate length-bucket Macro-F1.")

with ab_col2:
    st.subheader("Title-Only vs. Title+Body Ablation")
    if ablation_data:
        abl_rows = [
            {
                "Model": m,
                "Title-Only F1": vals["title_only_macro_f1"],
                "Title+Body F1": vals["title_plus_body_macro_f1"],
                "Delta": vals["delta_body_minus_title"],
            }
            for m, vals in ablation_data.items()
        ]
        st.dataframe(pd.DataFrame(abl_rows), use_container_width=True)
    else:
        st.info("Run both `text_title_only` and `text_title_body` evaluations to generate ablation summary.")

# 4. Misclassified Sample Inspector
st.header("4. Misclassified Sample Inspector")
err_csv_path = None
if error_data and selected_model in error_data.get("models", {}):
    err_csv_path = Path(error_data["models"][selected_model].get("errors_csv", ""))

if err_csv_path and err_csv_path.exists():
    err_df = pd.read_csv(err_csv_path)
    st.write(f"Total misclassified test samples for `{selected_model}`: **{len(err_df)}**")

    if not err_df.empty:
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            bucket_filter = st.multiselect(
                "Filter by Length Bucket",
                options=sorted(err_df["length_bucket"].dropna().unique().tolist()),
                default=sorted(err_df["length_bucket"].dropna().unique().tolist()),
            )
        with f_col2:
            true_filter = st.multiselect(
                "Filter by True Label",
                options=sorted(err_df["true_label"].dropna().unique().tolist()),
                default=sorted(err_df["true_label"].dropna().unique().tolist()),
            )

        filtered_err = err_df[
            err_df["length_bucket"].isin(bucket_filter)
            & err_df["true_label"].isin(true_filter)
        ]
        st.dataframe(filtered_err.head(30), use_container_width=True)
else:
    st.info("No error CSV found yet for this selection.")

# 5. Interactive Triage Tester
st.header("5. Live Issue Triage Tester")
sample_text = st.text_area(
    "Enter an issue title or title + body",
    value="TypeError: Cannot read properties of undefined (reading 'map') when rendering table",
    height=110,
)
use_api = st.checkbox("Send request via FastAPI (tracks metrics in Prometheus/Grafana)", value=True)

if st.button("Predict Category"):
    if not sample_text.strip():
        st.warning("Please enter some issue text first.")
    else:
        api_result = predict_via_api(sample_text, selected_model) if use_api else None
        if api_result:
            st.success(
                f"Predicted Label ({api_result['model']} via FastAPI): "
                f"**{api_result['predicted_label']}** | Latency: `{api_result['latency_ms']} ms`"
            )
            if api_result.get("confidence") is not None:
                st.caption(f"Confidence: {api_result['confidence']}")
        else:
            if use_api:
                st.info(f"FastAPI unreachable at `{API_URL}` — falling back to local artifact inference.")
            pred_label, pred_probs = predict_single_text(
                text=sample_text,
                model_key=selected_model,
                model_meta=selected_metrics,
            )
            st.success(f"Predicted Label ({selected_model}): **{pred_label}**")
            if pred_probs:
                st.json(pred_probs)
