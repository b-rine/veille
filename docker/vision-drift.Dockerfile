FROM python:3.14-slim

LABEL org.veille.project=veille

WORKDIR /app

COPY requirements/vision-drift.txt requirements/
RUN pip install --no-cache-dir -r requirements/vision-drift.txt

COPY app/__init__.py ./app/__init__.py
COPY app/db.py ./app/db.py
COPY app/vision_db.py ./app/vision_db.py
COPY drift/__init__.py ./drift/__init__.py
COPY drift/vision_detector.py ./drift/vision_detector.py

RUN adduser --disabled-password --gecos '' appuser
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD pidof python || exit 1

CMD ["python", "-m", "drift.vision_detector"]
