FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_HOST=0.0.0.0 \
    PORT=8000

# Install third-party production dependencies in a cached layer before copying src/
COPY requirements.prod.txt pyproject.toml ./
RUN grep -vE '^\s*(-e\s|\#|$)' requirements.prod.txt > /tmp/reqs-third-party.txt && \
    pip install --no-cache-dir -r /tmp/reqs-third-party.txt && \
    rm -f /tmp/reqs-third-party.txt

COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

COPY data/labeled ./data/labeled
COPY data/processed/indices ./data/processed/indices
COPY db ./db
COPY models ./models

# Allow non-root container users (e.g., Hugging Face Spaces UID 1000) to write local fallback logs & feedback
RUN mkdir -p /app/logs && chmod -R 777 /app/logs /app/data/labeled

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/api/v1/health')" || exit 1

CMD ["sh", "-c", "uvicorn catalogsearch.deployment.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
