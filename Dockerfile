# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

COPY requirements-docker.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements-docker.txt

COPY . .

EXPOSE 8000 8501 5000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
