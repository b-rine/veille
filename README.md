# Veille

An ML observability platform demonstrating prediction serving, structured logging, statistical drift detection, and live dashboarding — containerized with Docker Compose.

> _Veille_ (French: "watch" / "monitoring") — is my model still behaving the way it should in production?

Generalized via a **task-type adapter** architecture: any scikit-learn-style tabular classifier (starting with an example Iris `RandomForestClassifier`), tabular regression (a `RandomForestRegressor` on the diabetes dataset), and real-time object detection (YOLOv8n via `ultralytics`) — each with its own request schema, DB tables, drift logic, and Grafana dashboard while sharing the same underlying Postgres/Grafana/drift-job infrastructure. Only one adapter runs at a time, selected via a Docker Compose profile. See the Roadmap below for what's next.

## Architecture

```text
incoming request → FastAPI → model inference → log to Postgres
                                                      ↓
                              Grafana dashboard ← Postgres ← drift detection job
```

| Component       | Technology                    | Role                                                                     |
| --------------- | ----------------------------- | ------------------------------------------------------------------------ |
| API             | FastAPI                       | Serves predictions; exposes `/predict`, `/health`, and `/metrics`        |
| Storage         | Postgres                      | Logs every prediction, holds the reference distribution, stores alerts   |
| Drift detection | APScheduler + scipy           | Runs KS test and chi-squared against the reference distribution          |
| Dashboard       | Grafana (provisioned as code) | Visualizes throughput, latency, class distribution, and drift scores     |
| Simulator       | Python (stdlib only)          | Sends in-distribution then deliberately shifted traffic to trigger drift |

Three adapters implement this pipeline today: **tabular classification** (any scikit-learn-style model), **tabular regression** (any scikit-learn-style regressor), and **object detection** (YOLOv8n). They're mutually exclusive at deploy time — pick one via a Compose profile — but share the same Postgres tables (`alerts`/`drift_scores`), drift-job scheduling pattern, and Docker Compose setup. See [Object detection](#object-detection)/[Regression](#regression) below and `models/<name>/config.yaml` for how a model declares which adapter it uses.

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) ≥ 24 with the Compose plugin
- Python 3.11+ (to train the model or run the simulator outside Docker)

## Getting Started

```bash
# 1. Set up the Python environment and train the model
make setup                     # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python model/train.py

# 2. Configure environment
cp .env.example .env           # defaults are fine for local development

# 3. Start the stack
docker compose up --build
```

| Service  | URL                     | Notes                                                     |
| -------- | ----------------------- | --------------------------------------------------------- |
| FastAPI  | <http://localhost:8000> | Swagger UI at `/docs`                                     |
| Grafana  | <http://localhost:3000> | No login required                                         |
| Postgres | localhost:5432          | Connect via `docker compose exec postgres psql -U veille` |

The reference distribution (150 Iris training rows) is seeded automatically on first startup.

## Usage

### Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

```json
{ "prediction": 0, "class_name": "setosa", "confidence": 1.0 }
```

### Triggering drift

The simulator sends requests in two phases to demonstrate the drift detection pipeline end-to-end:

```bash
# Normal traffic — drawn from the real Iris distribution
python scripts/simulate_traffic.py --phase normal

# Shifted traffic — petal features scaled ×3, causing distribution shift
python scripts/simulate_traffic.py --phase shifted
```

After the shifted phase, wait up to 5 minutes for the drift job to fire. Check the **Feature Drift Scores** and **Active Alerts** panels in Grafana; widen the time range to **Last 24h** if panels show "No data".

For a live demo, `--continuous` sends traffic indefinitely at a configurable rate instead of stopping after `--count` requests — stop it with Ctrl+C:

```bash
python scripts/simulate_traffic.py --phase normal --continuous --rate 5
```

### Object detection

The object detection adapter runs as a separate Compose profile:

```bash
docker compose --profile vision up --build
```

```bash
curl -X POST http://localhost:8000/predict -F "file=@path/to/image.jpg"
```

Each request also computes a whole-image embedding (a pretrained
`torchvision` ResNet18, classification head removed), stored alongside
the detection results. The drift job compares recent embeddings against a
small reference set to catch visual distribution shift the output-level
stats (detection count, confidence, class mix) can't see on their own.
That reference set is currently just 2 images, which is too small for a
reliable drift/no-drift signal — see `CLAUDE.md` for details.

### Regression

The regression adapter runs as a separate Compose profile:

```bash
python model/train_regression.py  # trains models/diabetes/model.pkl (gitignored, not committed)
docker compose --profile regression up --build
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":0.038,"sex":0.05,"bmi":0.062,"bp":0.022,"s1":-0.044,"s2":-0.035,"s3":-0.043,"s4":-0.003,"s5":0.02,"s6":-0.018}'
```

```json
{ "prediction": 142.5, "uncertainty": 12.3 }
```

## Project Structure

```text
veille/
├── app/
│   ├── main.py              # Tabular FastAPI app — /predict, /health, /metrics
│   ├── model.py             # Tabular model singleton
│   ├── config.py            # Shared model config loader (models/<name>/config.yaml)
│   ├── db.py                # Shared connection pool + tabular query helpers
│   ├── schemas.py           # Tabular Pydantic request/response models
│   ├── regression_main.py   # Regression FastAPI app — /predict, /health, /metrics
│   ├── regression_model.py  # Regression model singleton
│   ├── regression_db.py     # Regression query helpers + reference-set seeding
│   ├── regression_schemas.py # Regression Pydantic request/response models
│   ├── vision_main.py       # Vision FastAPI app — /predict (multipart), /health, /metrics
│   ├── vision_model.py      # YOLOv8n inference wrapper (lazy ultralytics import)
│   └── vision_db.py         # Vision query helpers + reference-set seeding
├── drift/
│   ├── detector.py          # Tabular drift — KS + chi-squared checks
│   ├── regression_detector.py # Regression drift — KS on predictions
│   └── vision_detector.py   # Vision drift — detection count/confidence/class-mix
├── grafana/
│   └── provisioning/        # Datasource + three dashboards' JSON (provisioned as code)
├── model/
│   ├── train.py             # Trains the example Iris RandomForestClassifier
│   └── train_regression.py  # Trains the example diabetes RandomForestRegressor
├── models/
│   ├── iris/                # Tabular model package (see "Adding a new model")
│   │   ├── config.yaml      # task_type, feature_names, class_names
│   │   └── model.pkl        # joblib-dumped classifier (gitignored)
│   ├── diabetes/            # Regression model package
│   │   ├── config.yaml      # task_type, feature_names
│   │   └── model.pkl        # joblib-dumped regressor (gitignored)
│   └── yolov8n/
│       └── config.yaml      # task_type: object_detection, model_file
├── scripts/
│   ├── simulate_traffic.py          # Tabular load generator (--phase normal | shifted)
│   ├── simulate_regression_traffic.py # Regression load generator (--phase normal | shifted)
│   └── simulate_vision_traffic.py   # Vision load generator (--phase normal | shifted)
├── sql/
│   └── init.sql              # Schema: predictions/detection_requests/alerts/drift_scores/...
├── .env.example
├── docker-compose.yml         # tabular/vision/regression Compose profiles
├── Dockerfile                 # tabular app image
├── Dockerfile.drift           # tabular drift image (leaner — no FastAPI/scikit-learn)
├── Dockerfile.vision           # vision app image (torch/ultralytics)
├── Dockerfile.vision-drift     # vision drift image (leaner — no torch/ultralytics)
├── requirements.txt
├── requirements-drift.txt
├── requirements-vision.txt
└── requirements-vision-drift.txt
```

## Configuration

All variables are read from `.env` (gitignored). Copy `.env.example` to get started — the defaults work out of the box for local development.

| Variable                      | Service                                                                                               | Default                         | Description                                                                |
| ----------------------------- | ----------------------------------------------------------------------------------------------------- | ------------------------------- | -------------------------------------------------------------------------- |
| `COMPOSE_PROFILES`            | docker compose (client-side)                                                                          | `tabular`                       | Which adapter to run: `tabular` (default), `vision`, or `regression`       |
| `ACTIVE_MODEL`                | app(-vision/-regression), drift(-vision/-regression)                                                  | `iris` / `yolov8n` / `diabetes` | Which `models/<name>/` package to load (default depends on active profile) |
| `POSTGRES_DB`                 | postgres, grafana(-tabular/-vision/-regression), app(-vision/-regression), drift(-vision/-regression) | `veille`                        | Postgres database name; also used to build `POSTGRES_DSN`                  |
| `POSTGRES_USER`               | postgres, grafana(-tabular/-vision/-regression), app(-vision/-regression), drift(-vision/-regression) | `veille`                        | Postgres role; also used to build `POSTGRES_DSN`                           |
| `POSTGRES_PASSWORD`           | postgres, grafana(-tabular/-vision/-regression), app(-vision/-regression), drift(-vision/-regression) | `veille`                        | Postgres password; also used to build `POSTGRES_DSN`                       |
| `DRIFT_WINDOW`                | drift                                                                                                 | `100`                           | Number of recent predictions compared against the reference                |
| `DRIFT_INTERVAL_SECONDS`      | drift                                                                                                 | `300`                           | Drift job run interval (seconds)                                           |
| `DRIFT_KS_THRESHOLD`          | drift                                                                                                 | `0.3`                           | KS statistic above which a feature drift alert is written                  |
| `DRIFT_CHI_PVALUE`            | drift                                                                                                 | `0.05`                          | Chi-squared p-value below which a prediction drift alert is written        |
| `ALERT_COOLDOWN_SECONDS`      | drift                                                                                                 | `1800`                          | Minimum time between repeat alert writes for the same breach               |
| `DRIFT_SCORES_RETENTION_DAYS` | drift                                                                                                 | `30`                            | How long `drift_scores` rows are kept before being pruned                  |

## Adding a new model

Any scikit-learn-compatible classifier can be swapped in without touching the serving/logging/drift/dashboard layers:

1. Create `models/<name>/config.yaml`:
   ```yaml
   task_type: tabular_classification
   feature_names: [feature_a, feature_b, ...] # exact order the model expects
   class_names: [class_a, class_b, ...] # indexed by the model's predicted class integer
   ```
2. Produce `models/<name>/model.pkl` — a `joblib.dump()`-serialized classifier trained on features in that exact order (see `model/train.py` for a working example).
3. Set `ACTIVE_MODEL=<name>` in `.env`.
4. Restart the stack (`docker compose up --build`).

Note: the reference distribution auto-seed (used by drift detection) only has a built-in dataset for the `iris` model; a new model starts with an empty `reference_samples` table until you seed it yourself.

## Local Development

To run the API without Docker:

```bash
uvicorn app.main:app --reload
```

Without `POSTGRES_DSN` set, the app skips DB logging entirely — useful for quick iteration on the model or API layer.

## Roadmap

**Done:**

- [x] Object detection adapter (real pretrained detector, proving the platform generalizes beyond tabular data)
- [x] Tabular classification adapter (any scikit-learn-style model, configurable feature set, not just Iris)
- [x] Tabular regression adapter (third task-type adapter, proving the architecture generalizes)
- [x] Pin the Grafana image tag
- [x] Chi-squared score panel in Grafana
- [x] Confidence score panel in Grafana
- [x] Alert deduplication cooldown
- [x] Remove `sys.path` hack in `drift/detector.py`
- [x] `make setup` target for onboarding
- [x] Unit test suite (pytest — schemas, model, API, drift logic)
- [x] Integration tests for drift logic (real Postgres, see `tests/test_drift_integration.py`)
- [x] Basic CI (GitHub Actions)
- [x] Grafana datasource credentials via env vars
- [x] Continuous traffic mode (`--continuous` flag on the simulator)
- [x] Separate drift Dockerfile
- [x] Deploy automation script (`deploy.sh`)
- [x] Prometheus `/metrics` endpoint (instrumentation only — no Prometheus server)
- [x] Index on `detections.request_id`
- [x] Idempotent schema re-apply on every deploy
- [x] Rate limiting on the object detection `/predict` endpoint
- [x] Startup validation that `ACTIVE_MODEL`'s `task_type` matches the running adapter
- [x] Split Grafana into profile-gated services (no more empty dashboard for the inactive profile)
- [x] Embeddings-based drift detection for the object detection adapter

**Next steps:**

- [ ] Configure the Oracle VM deploy secrets — CI's `deploy` job is wired up but currently fails immediately (no live host configured yet)

See `CLAUDE.md`'s "Next steps" section for the full, more detailed list.

## License

This project is licensed under the [MIT License](LICENSE).
