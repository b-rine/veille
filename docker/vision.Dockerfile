FROM python:3.14-slim

LABEL org.veille.project=veille

WORKDIR /app

# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/vision.txt requirements/
RUN pip install --no-cache-dir -r requirements/vision.txt

COPY app/ ./app/
COPY models/ ./models/
COPY drift/ ./drift/

RUN adduser --disabled-password --gecos '' appuser \
    && chown appuser:appuser /app
USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.vision_main:app", "--host", "0.0.0.0", "--port", "8000"]
