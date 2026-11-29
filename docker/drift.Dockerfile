FROM python:3.14-slim

LABEL org.veille.project=veille

WORKDIR /app

COPY requirements/drift.txt requirements/
RUN pip install --no-cache-dir -r requirements/drift.txt

COPY app/__init__.py ./app/__init__.py
COPY app/db.py ./app/db.py
COPY app/config.py ./app/config.py
COPY app/regression_db.py ./app/regression_db.py
COPY models/ ./models/
COPY drift/ ./drift/

RUN adduser --disabled-password --gecos '' appuser
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD pidof python || exit 1

CMD ["python", "-m", "drift.detector"]
