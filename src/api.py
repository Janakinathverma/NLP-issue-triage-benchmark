import time
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
CLASSICAL_DIR = BASE_DIR / "models" / "classical"
TRANSFORMER_DIR = BASE_DIR / "models" / "transformers"

REQUEST_COUNT = Counter(
    "triage_requests_total",
    "Total prediction requests",
    ["model", "predicted_label"],
)
REQUEST_LATENCY = Histogram(
    "triage_request_latency_seconds",
    "Prediction latency in seconds",
    ["model"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
REQUEST_ERRORS = Counter(
    "triage_request_errors_total",
    "Total prediction errors",
    ["model"],
)

app = FastAPI(title="NLP Issue Triage API", version="1.0.0")

_classical_models = {}
_transformer_cache = {}


class PredictRequest(BaseModel):
    title: str = Field(..., min_length=1)
    body: str = Field(default="")
    model: Literal["linear_svm", "logreg", "distilbert"] = "linear_svm"


class PredictResponse(BaseModel):
    model: str
    predicted_label: str
    latency_ms: float
    confidence: float | None = None


def _find_classical_artifact(model_key: str) -> Path:
    candidates = sorted(CLASSICAL_DIR.glob(f"*{model_key}*text_title_body*"))
    if not candidates:
        candidates = sorted(CLASSICAL_DIR.glob(f"*{model_key}*"))
    if not candidates:
        raise FileNotFoundError(f"No artifact found for '{model_key}' in {CLASSICAL_DIR}")
    return candidates[0]


def _get_classical_model(model_key: str):
    if model_key not in _classical_models:
        path = _find_classical_artifact(model_key)
        _classical_models[model_key] = joblib.load(path)
    return _classical_models[model_key]


def _find_transformer_dir() -> Path:
    if not TRANSFORMER_DIR.exists():
        raise FileNotFoundError(f"Transformer directory not found: {TRANSFORMER_DIR}")
    candidates = sorted(p for p in TRANSFORMER_DIR.iterdir() if p.is_dir() and "distilbert" in p.name.lower())
    if not candidates:
        candidates = sorted(p for p in TRANSFORMER_DIR.iterdir() if p.is_dir())
    if not candidates:
        raise FileNotFoundError(f"No transformer checkpoint found in {TRANSFORMER_DIR}")
    return candidates[0]


def _get_transformer():
    if "distilbert" not in _transformer_cache:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = _find_transformer_dir()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        model.eval()
        _transformer_cache["distilbert"] = (tokenizer, model)
    return _transformer_cache["distilbert"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = f"{req.title.strip()} {req.body.strip()}".strip()
    start = time.perf_counter()

    try:
        confidence = None
        if req.model in ("linear_svm", "logreg"):
            model = _get_classical_model(req.model)
            pred = model.predict([text])[0]
            predicted_label = str(pred)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([text])[0]
                confidence = round(float(max(probs)), 4)
        else:
            try:
                import torch
            except ImportError as exc:
                raise HTTPException(
                    status_code=501,
                    detail="Transformer inference is disabled in the lightweight serving container (install torch & transformers).",
                ) from exc

            tokenizer, model = _get_transformer()
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=256,
                padding=True,
            )
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                idx = int(torch.argmax(probs).item())
                confidence = round(float(probs[idx].item()), 4)
            predicted_label = str(model.config.id2label.get(idx, idx))

        elapsed = time.perf_counter() - start
        REQUEST_COUNT.labels(model=req.model, predicted_label=predicted_label).inc()
        REQUEST_LATENCY.labels(model=req.model).observe(elapsed)

        return PredictResponse(
            model=req.model,
            predicted_label=predicted_label,
            latency_ms=round(elapsed * 1000, 2),
            confidence=confidence,
        )
    except HTTPException:
        REQUEST_ERRORS.labels(model=req.model).inc()
        raise
    except Exception as exc:
        REQUEST_ERRORS.labels(model=req.model).inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
