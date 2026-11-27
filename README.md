# Veille

ML observability platform with prediction serving, structured logging, drift detection and live dashboards

## Overview

_Veille_ means “watch” or “monitoring” in French. The project asks whether a model is still behaving as expected in production.

The [Live demo](https://veille.nguyenbrian.dev/) will redirect to the shared Iris dashboard once deployed.

### Architecture

```text
incoming request → FastAPI → model inference → log to Postgres
                                                      ↓
                              Grafana dashboard ← Postgres ← drift detection job
```

Veille serves tabular classification with an Iris random forest, tabular regression with a diabetes random forest, and object detection with YOLOv8n. Each adapter has its own inputs, prediction tables, drift checks, and dashboard. Adapters share the `alerts` and `drift_scores` tables and the same scheduling pattern. See [Object detection](#object-detection), [Regression](#regression), and the task type in each `models/<name>/config.yaml`.

### Roadmap

Implemented work includes profile-specific Grafana dashboards, pinned Grafana images, chi-squared and confidence panels, alert deduplication, continuous traffic simulation, and separate drift images. All adapters expose Prometheus metrics and apply rate limits to prediction requests. Startup checks validate the model task type, and the detection schema indexes `detections.request_id`. The project also includes unit and Postgres integration tests, CI, and a deployment script that reapplies the idempotent schema.

See [Next steps](CLAUDE.md#next-steps--ideas-to-enhance-or-extend-this-project) for planned extensions.

## Tech stack

| Component       | Technology                        | Role                                                                                                           |
| --------------- | --------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| API             | Python 3.14, FastAPI, Uvicorn     | Serves predictions, health checks, and Prometheus metrics                                                      |
| Models          | scikit-learn, joblib, Ultralytics | Trains and loads tabular random forests and runs YOLOv8n inference                                             |
| Storage         | PostgreSQL                        | Stores prediction logs, reference samples, drift scores, and alerts                                            |
| Drift detection | APScheduler, SciPy                | Schedules comparisons against reference data using Kolmogorov–Smirnov and, where applicable, chi-squared tests |
| Dashboards      | Grafana                           | Provisions dashboards for prediction activity, latency, and drift                                              |
| Simulation      | Python, NumPy, scikit-learn       | Generates normal and shifted Iris requests                                                                     |

### Project structure

```text
veille/
├── app/
│   ├── main.py              # Tabular FastAPI app — /predict, /health, /metrics
│   ├── model.py             # Tabular model singleton
│   ├── config.py            # Shared model config loader (models/<name>/config.yaml)
│   ├── db.py                # Shared connection pool + tabular query helpers
│   ├── schemas.py           # Tabular feature validation and response schema
│   ├── regression_main.py   # Regression FastAPI app — /predict, /health, /metrics
│   ├── regression_model.py  # Regression model singleton
│   ├── regression_db.py     # Regression query helpers + reference-set seeding
│   ├── regression_schemas.py # Regression feature validation and response schema
│   ├── vision_main.py       # Vision FastAPI app — /predict (multipart), /health, /metrics
│   ├── vision_model.py      # YOLOv8n inference wrapper (lazy ultralytics import)
│   └── vision_db.py         # Vision query helpers + reference-set seeding
├── drift/
│   ├── detector.py          # Tabular drift — KS + chi-squared checks
│   ├── regression_detector.py # Regression drift — KS on predictions
│   └── vision_detector.py   # Vision drift — detection count, confidence, class mix, embeddings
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
├── requirements-dev.txt
└── requirements-vision-drift.txt
```

## Getting started

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with the Compose plugin.
- GNU Make and Python 3.14 for local setup and model training.

If you are upgrading an installation from before Postgres 19, keep your existing `.env`, Compose project name, and `VEILLE_BACKUP_DIR`. Before your first `docker compose up` with the new configuration, run `./scripts/upgrade-postgres.sh --check` and proceed only if it passes. If the check reports a pending migration, run `./scripts/upgrade-postgres.sh` first. See [the upgrade and recovery steps](CLAUDE.md#upgrading-an-existing-host-to-postgres-19).

For a fresh installation, run these commands from the repository root. `make setup` creates or clears `.venv`, installs `requirements.txt`, and trains both the Iris classifier and the diabetes regressor.

```bash
make setup
cp .env.example .env
docker compose up --build
```

The copied environment file selects the `tabular` profile. To switch adapters, run `docker compose down` with the current profile configured, then edit `COMPOSE_PROFILES` in `.env` to select `vision` or `regression` and run `docker compose up --build` again. Select one profile at a time because the API and Grafana host ports are shared. If the profile switch is also your first startup after upgrading an installation from before Postgres 19, keep the same Compose project name and `VEILLE_BACKUP_DIR` and pass `./scripts/upgrade-postgres.sh --check` or complete the migration before running `docker compose up`.

| Service    | Address                 | Notes                   |
| ---------- | ----------------------- | ----------------------- |
| FastAPI    | <http://localhost:8000> | Swagger UI at `/docs`   |
| Grafana    | <http://localhost:3000> | Anonymous viewer access |
| PostgreSQL | `localhost:5432`        | Bound to loopback       |

Connect to PostgreSQL using the database and role configured in the container.

```bash
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

The tabular app seeds the Iris reference distribution at startup when the reference table is empty.

### Local development

After `make setup`, run the classification API directly. The app skips database logging when `POSTGRES_DSN` is unset.

```bash
.venv/bin/uvicorn app.main:app --reload
```

### Deploying

Deploy manually after running `make setup`. The script requires SSH and rsync access to a host running Docker Compose.

```bash
./deploy.sh user@host
```

The optional second argument sets the remote checkout path. The script syncs the repo, creates a remote `.env` from `.env.example` when needed, checks the Postgres version, waits for Postgres, reapplies the schema, and then builds and starts the remote Compose stack. Set the profile and credentials in the remote environment file. CI runs Trunk linting and pytest, builds and smoke-tests Docker images, and publishes images to GHCR on pushes to `main`.

### Production live demo

On the arm64 host, select the production Compose override and the `tabular,demo` profiles. Follow the [VM runbook](CLAUDE.md#production-live-demo-on-the-oracle-vm) to prepare the remote environment and Cloudflare Tunnel, then deploy from a clean checkout with trained models.

```bash
./deploy.sh --prebuilt-arm64 user@host
```

The script builds and loads arm64 images from the deployment machine. The production stack publishes the shared Grafana dashboard through the tunnel and gateway with no host ports. Grafana uses a dedicated read-only database role.

## Usage

Each adapter exposes `GET /health`, `GET /metrics`, and `POST /predict`.

### Prediction

With the tabular profile running, send the Iris feature values as JSON.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Example response shape with illustrative values.

```json
{ "prediction": 0, "class_name": "setosa", "confidence": 1.0 }
```

### Triggering drift

Run the two phases sequentially against the tabular API. The delay keeps the simulator below the API's per-client rate limit.

```bash
# Normal traffic — drawn from the real Iris distribution
.venv/bin/python scripts/simulate_traffic.py --phase normal --delay 2500

# Shifted traffic — petal features scaled ×3, causing distribution shift
.venv/bin/python scripts/simulate_traffic.py --phase shifted --delay 2500
```

After the shifted phase, allow one drift job interval (60 seconds for tabular in Compose). Check **Feature Drift Scores** and **Recent Alerts** in Grafana. Widen the time range to **Last 24h** if the panels show "No data".

Use `--continuous` and `--rate` to send traffic indefinitely at a configurable rate. Stop it with Ctrl+C.

```bash
.venv/bin/python scripts/simulate_traffic.py --phase normal --continuous --rate 0.4
```

### Cycling demo traffic

Set `COMPOSE_PROFILES=tabular,demo` in `.env` to run the simulator alongside the Iris app. For an existing stack, apply the current schema before enabling the simulator.

```bash
docker compose up --build -d
```

To run the cycle from the repository root against a local API, use the module invocation. Stop the Compose simulator first to keep one traffic generator active.

```bash
.venv/bin/python -m scripts.simulate_traffic --cycle normal=20m,shifted=10m --rate 0.4
```

With `POSTGRES_DSN` set, cycle mode records phases for the **Current traffic** tile and the **Traffic phase** timeline, which marks each shifted period. The tabular detector scores predictions from the retention window and independently deletes expired predictions and phase records. The default retention is 24 hours.

### Object detection

With the `vision` profile running, upload an image as multipart form data.

```bash
curl -X POST http://localhost:8000/predict -F "file=@path/to/image.jpg"
```

Each request stores a whole-image embedding from a pretrained `torchvision` ResNet18 with its classification head removed. The drift job compares recent embeddings with a reference set to detect visual shifts beyond changes in detection count, confidence, and class mix. The two bundled reference images provide a limited drift signal. See [CLAUDE.md](CLAUDE.md) for details.

### Regression

With the `regression` profile running, send the diabetes feature values as JSON. The response contains a prediction and an uncertainty estimate.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":0.038,"sex":0.05,"bmi":0.062,"bp":0.022,"s1":-0.044,"s2":-0.035,"s3":-0.043,"s4":-0.003,"s5":0.02,"s6":-0.018}'
```

Example response shape with illustrative values.

```json
{ "prediction": 142.5, "uncertainty": 12.3 }
```

### Adding a new model

The classification adapter accepts scikit-learn-compatible classifiers that expose `predict` and `predict_proba`.

1. Create `models/<name>/config.yaml`:
   ```yaml
   task_type: tabular_classification
   feature_names: [feature_a, feature_b, ...] # exact order the model expects
   class_names: [class_a, class_b, ...] # indexed by the model's predicted class integer
   ```
2. Produce `models/<name>/model.pkl` — a `joblib.dump()`-serialized classifier trained on features in that exact order (see `model/train.py` for a working example).
3. Set `ACTIVE_MODEL=<name>` in `.env`.
4. Restart the stack (`docker compose up --build`).

Automatic reference seeding uses the built-in Iris dataset. For a custom classifier, seed `reference_samples` with a matching reference distribution before relying on drift detection.

## Configuration

Compose reads profile, model, and database settings from the environment, including the local `.env` file. Compose builds `POSTGRES_DSN` for the API and drift services from the database settings.

| Variable               | Purpose                                                                          |
| ---------------------- | -------------------------------------------------------------------------------- |
| `COMPOSE_PROFILES`     | Selects the adapter services                                                     |
| `COMPOSE_FILE`         | Selects the Compose file set                                                     |
| `VEILLE_IMAGE_TAG`     | Tags the prebuilt images used in production                                      |
| `GF_ADMIN_PASSWORD`    | Grafana administrator password                                                   |
| `GRAFANA_DB_USER`      | Grafana datasource login for the base Compose profiles                           |
| `GRAFANA_DB_PASSWORD`  | Grafana datasource password                                                      |
| `GRAFANA_PUBLIC_TOKEN` | Shared dashboard link token                                                      |
| `ACTIVE_MODEL`         | Selects a model package under `models/`                                          |
| `POSTGRES_DB`          | PostgreSQL database name                                                         |
| `POSTGRES_USER`        | PostgreSQL role                                                                  |
| `POSTGRES_PASSWORD`    | PostgreSQL password                                                              |
| `POSTGRES_DSN`         | Database connection string used by the API, drift workers, and integration tests |

The drift workers read these variables from their process environment. Set `PREDICTIONS_RETENTION_HOURS` in `.env` for the tabular profile. Other settings can be changed in the relevant service environment in `docker-compose.yml`.

| Variable                      | Purpose                                                                                  |
| ----------------------------- | ---------------------------------------------------------------------------------------- |
| `DRIFT_WINDOW`                | Recent sample window for drift checks                                                    |
| `DRIFT_INTERVAL_SECONDS`      | Interval between drift checks                                                            |
| `DRIFT_KS_THRESHOLD`          | Kolmogorov–Smirnov statistic threshold                                                   |
| `DRIFT_CHI_PVALUE`            | Chi-squared p-value threshold where applicable                                           |
| `ALERT_COOLDOWN_SECONDS`      | Minimum time between repeat alerts for the same breach                                   |
| `PREDICTIONS_RETENTION_HOURS` | Retention and maximum scoring age for tabular predictions, also applied to phase records |
| `DRIFT_SCORES_RETENTION_DAYS` | Retention period for drift scores                                                        |

## Testing

After `make setup`, install the test dependencies and run pytest.

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest tests/ -v --tb=short
```

The offline unit tests cover request validation, models, APIs, drift logic, the simulator, and the deployment scripts. For the drift integration tests, start PostgreSQL with `docker compose up -d postgres`, apply `sql/init.sql` to the test database, and export its connection string as `POSTGRES_DSN` before running pytest. CI provisions and initializes PostgreSQL for this suite.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
