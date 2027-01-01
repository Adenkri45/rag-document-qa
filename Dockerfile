# RAG Document Q&A API
# Build:  docker build -t rag-document-qa .
# Run:    docker run --rm -p 8000:8000 -e GROQ_API_KEY=... rag-document-qa
# Then visit http://localhost:8000/docs  (health check: /health)

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so this layer is cached
# unless requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY api/ ./api/
COPY src/ ./src/
COPY app/ ./app/
COPY evals/ ./evals/

# Uploads are written at runtime (api/main.py: data/uploads)
RUN mkdir -p data/uploads \
    && useradd --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
