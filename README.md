# Veille

A monitoring layer for a deployed ML model. The model itself is intentionally
trivial (a small sklearn classifier on tabular data) — the engineering value
is in the infrastructure around it: serving, logging, drift detection, and
visualization.

> *Veille* (French: "watch" / "monitoring") — is my model still behaving the
> way it should in production?

## Architecture

```
incoming request → FastAPI → model inference → log to Postgres
                                                      ↓
                              Grafana dashboard ← Postgres ← drift detection job
```

- **API** — FastAPI app serving a `RandomForestClassifier` trained on Iris
- **Storage** — Postgres logs every prediction, holds the reference (training)
  distribution, and stores drift alerts
- **Drift detection** — a background job comparing recent input/output
  distributions against the reference distribution (KS test, chi-squared)
- **Dashboard** — Grafana, pre-provisioned, reading directly from Postgres
- **Simulation** — a traffic generator that sends in-distribution data, then
  deliberately shifted data, to prove drift detection fires

## Status

Phases 1–2 are implemented. See [CLAUDE.md](./CLAUDE.md) for the full
phase-by-phase build log and what's left.

| Phase | Status |
|---|---|
| 1. Model + FastAPI `/predict` | ✅ done |
| 2. Postgres logging + Docker Compose | ✅ done |
| 3. Traffic simulation script | ⬜ not started |
| 4. Drift detection job | ⬜ not started |
| 5. Grafana dashboard | ⬜ not started |
| 6. Polish + deployment | ⬜ not started |

## Quickstart

Requires Docker and Docker Compose.

```bash
docker compose up --build
```

This builds the app image, starts Postgres (applying `sql/init.sql` on first
boot), waits for Postgres to report healthy, then starts the FastAPI app.
The reference distribution (150 Iris rows) is seeded automatically on first
startup.

Send a prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
# {"prediction":0,"class_name":"setosa","confidence":1.0}
```

Check it was logged:

```bash
docker compose exec postgres psql -U veille -c "SELECT * FROM predictions;"
```

Interactive API docs (Swagger UI): http://localhost:8000/docs

## Running without Docker

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python model/train.py        # trains + serializes model/iris_rf.pkl
uvicorn app.main:app --reload
```

Without `POSTGRES_DSN` set, the app skips DB logging entirely and just
serves predictions — useful for quick local iteration on the model/API layer.

> **Note:** always train the model with the same environment that runs the
> app (i.e. `pip install -r requirements.txt`, not an ad-hoc `pip install
> scikit-learn`). A mismatched sklearn version between training and serving
> will unpickle but throw `InconsistentVersionWarning` and may silently
> produce different results.

## Project structure

```
veille/
├── app/
│   ├── main.py       # FastAPI app — /predict, /health
│   ├── model.py      # Model loading + predict()
│   ├── db.py         # Postgres connection pool + insert/seed helpers
│   └── schemas.py    # Pydantic request/response models
├── model/
│   └── train.py      # Trains + serializes RandomForestClassifier on Iris
├── sql/
│   └── init.sql      # Schema: predictions, reference_samples, alerts
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## Environment variables

| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `POSTGRES_DSN` | `app/db.py` | unset (DB logging disabled) | Postgres connection string, e.g. `postgresql://veille:veille@postgres:5432/veille` |

## Tech stack

FastAPI · scikit-learn · Postgres · psycopg2 · Docker Compose · Grafana (planned)
