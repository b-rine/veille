# Veille

ML observability platform with prediction serving, structured logging, drift detection and live dashboards

## Overview

_Veille_ means “watch” or “monitoring” in French. The project asks whether a model is still behaving as expected in production.

**[Live demo](https://veille.nguyenbrian.dev/)**: an Iris classifier serving simulated traffic. Every 30 minutes the simulator injects 10 minutes of drifted inputs, and the dashboard shows drift scores crossing their thresholds, alerts firing, and the recovery.

```text
incoming request → FastAPI → model inference → log to Postgres
                                                      ↓
                              Grafana dashboard ← Postgres ← drift detection job
```

Veille supports three task types through interchangeable adapters: tabular classification (Iris random forest), tabular regression (diabetes random forest), and object detection (YOLOv8n). Each adapter has its own inputs, drift checks and dashboard. See [docs/adapters.md](docs/adapters.md).

## Tech stack

| Component       | Technology                        | Role                                                             |
| --------------- | --------------------------------- | ---------------------------------------------------------------- |
| API             | Python 3.14, FastAPI, Uvicorn     | Serves predictions, health checks and Prometheus metrics         |
| Models          | scikit-learn, joblib, Ultralytics | Random forests for tabular data and YOLOv8n for images           |
| Storage         | PostgreSQL                        | Prediction logs, reference samples, drift scores and alerts      |
| Drift detection | APScheduler, SciPy                | Kolmogorov–Smirnov and chi-squared tests against reference data  |
| Dashboards      | Grafana                           | Dashboards for traffic, latency and drift, provisioned as code   |
| Deployment      | Docker Compose, Cloudflare Tunnel | Compose profiles per adapter; the live demo runs behind a tunnel |

## Getting started

You need [Docker](https://docs.docker.com/get-docker/) with the Compose plugin, GNU Make and Python 3.14. From the repository root:

```bash
make setup             # creates .venv and trains the example models
cp .env.example .env   # selects the tabular (Iris) profile
docker compose up --build
```

| Service    | Address                 | Notes                   |
| ---------- | ----------------------- | ----------------------- |
| FastAPI    | <http://localhost:8000> | Swagger UI at `/docs`   |
| Grafana    | <http://localhost:3000> | Anonymous viewer access |
| PostgreSQL | `localhost:5432`        | Bound to loopback       |

Upgrading an install from before Postgres 19? Run `./scripts/upgrade-postgres.sh --check` first; see [docs/deployment.md](docs/deployment.md#upgrading-from-postgres-15).

## Usage

Send a prediction to the tabular API:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

```json
{ "prediction": 0, "class_name": "setosa", "confidence": 1.0 }
```

To watch drift being caught, send normal and then shifted traffic, or run the same 20/10-minute cycle as the live demo with the `demo` profile: see [docs/simulation.md](docs/simulation.md).

More detail:

- [docs/adapters.md](docs/adapters.md): the regression and object-detection adapters, switching profiles, adding your own model
- [docs/simulation.md](docs/simulation.md): traffic simulation, the demo cycle and drift settings
- [docs/deployment.md](docs/deployment.md): deploying to a host, the production live demo and Postgres upgrades

## Configuration

Compose reads these settings from the environment, including the local `.env` file, and builds `POSTGRES_DSN` for the API and drift services from the database settings. Drift settings are in [docs/simulation.md](docs/simulation.md#drift-settings) and production settings in [docs/deployment.md](docs/deployment.md#production-live-demo).

| Variable            | Purpose                                                                         |
| ------------------- | ------------------------------------------------------------------------------- |
| `COMPOSE_PROFILES`  | Selects the adapter services (`tabular`, `regression`, `vision`, plus `demo`)   |
| `ACTIVE_MODEL`      | Selects a model package under `models/`                                         |
| `POSTGRES_DB`       | PostgreSQL database name                                                        |
| `POSTGRES_USER`     | PostgreSQL role                                                                 |
| `POSTGRES_PASSWORD` | PostgreSQL password                                                             |
| `POSTGRES_DSN`      | Database connection string used by the API, drift workers and integration tests |

## Testing

After `make setup`, install the test dependencies and run pytest.

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest tests/ -v --tb=short
```

The offline tests cover request validation, models, APIs, drift logic, the simulator and the deployment scripts. For the Postgres integration tests, start PostgreSQL with `docker compose up -d postgres`, apply `sql/init.sql`, and export its connection string as `POSTGRES_DSN`. CI provisions and initializes PostgreSQL for this suite.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
