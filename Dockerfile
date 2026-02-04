# Smart OCR API - Dockerfile
# FastAPI сервер (легковесный)

FROM python:3.11-slim

LABEL maintainer="Smart OCR"
LABEL description="FastAPI сервер для Smart OCR"

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

# Минимальные системные зависимости для API
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python зависимости (только для API)
COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --retries 10 --timeout 120 -r requirements-api.txt

# Код приложения
COPY src/ ./src/

EXPOSE 8000

CMD ["uvicorn", "src.api_server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
