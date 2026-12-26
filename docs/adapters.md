# Adapters

Veille runs one adapter at a time, selected by a Compose profile. Each adapter has its own inputs, prediction tables, drift checks and Grafana dashboard. All adapters share the `alerts` and `drift_scores` tables and the same drift-job scheduling, and each exposes `GET /health`, `GET /metrics` and `POST /predict`.

| Profile      | Model                                    | Task type                |
| ------------ | ---------------------------------------- | ------------------------ |
| `tabular`    | Iris `RandomForestClassifier`            | `tabular_classification` |
| `regression` | diabetes `RandomForestRegressor`         | `tabular_regression`     |
| `vision`     | YOLOv8n (with ResNet18 image embeddings) | `object_detection`       |

## Local development

After `make setup`, run the classification API directly with hot reload. The app skips database logging when `POSTGRES_DSN` is unset.

```bash
.venv/bin/uvicorn app.main:app --reload
```

With the Compose stack running, connect to PostgreSQL using the database and role configured in the container. The tabular app seeds the Iris reference distribution at startup when the reference table is empty.

```bash
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

## Switching profiles

Run `docker compose down` with the current profile configured, then edit `COMPOSE_PROFILES` in `.env` to select `vision` or `regression` and run `docker compose up --build` again. Select one profile at a time, because the API and Grafana host ports are shared.

If the profile switch is also your first startup after upgrading an installation from before Postgres 19, keep the same Compose project name and `VEILLE_BACKUP_DIR`, and pass `./scripts/upgrade-postgres.sh --check` or complete the migration before running `docker compose up`. See [deployment.md](deployment.md#upgrading-from-postgres-15).

## Object detection

With the `vision` profile running, upload an image as multipart form data.

```bash
curl -X POST http://localhost:8000/predict -F "file=@path/to/image.jpg"
```

Each request stores a whole-image embedding from a pretrained `torchvision` ResNet18 with its classification head removed. The drift job compares recent embeddings with a reference set to detect visual shifts beyond changes in detection count, confidence and class mix. The two bundled reference images provide a limited drift signal; see [CLAUDE.md](../CLAUDE.md) for details.

## Regression

With the `regression` profile running, send the diabetes feature values as JSON. The response contains a prediction and an uncertainty estimate (the spread across the forest's trees).

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":0.038,"sex":0.05,"bmi":0.062,"bp":0.022,"s1":-0.044,"s2":-0.035,"s3":-0.043,"s4":-0.003,"s5":0.02,"s6":-0.018}'
```

Example response shape with illustrative values.

```json
{ "prediction": 142.5, "uncertainty": 12.3 }
```

## Adding a new model

The classification adapter accepts scikit-learn-compatible classifiers that expose `predict` and `predict_proba`.

1. Create `models/<name>/config.yaml`:
   ```yaml
   task_type: tabular_classification
   feature_names: [feature_a, feature_b, ...] # model order, excluding the reserved name `prediction`
   class_names: [class_a, class_b, ...] # indexed by the model's predicted class integer
   ```
2. Produce `models/<name>/model.pkl`, a `joblib.dump()`-serialized classifier trained on features in that exact order (see `training/train.py` for a working example).
3. Set `ACTIVE_MODEL=<name>` in `.env`.
4. Restart the stack (`docker compose up --build`).

When switching classifiers, replace the old `reference_samples` with representative feature objects and the zero-based class index the deployed model predicts for each one in `label`. Don't use the true class: where the model is often wrong, normal traffic would then look like drift. For Iris, leave the table empty before starting the API so it seeds the built-in dataset.

Classification and regression drift checks wait for a full `DRIFT_WINDOW`. The classifier counts only predictions within the retention period whose feature keys match exactly and whose stored label matches `class_names[prediction]`. Reference rows must have the same feature keys, finite numeric values (no booleans), and an in-range label index. The detector logs a skip if none qualify.

Rows have no model identifier. Two classifiers with the same feature keys and class names are indistinguishable, and reference rows store only numeric labels. If old predictions could still match, let them expire before relying on drift scores.

The classifier compares reference and recent class counts using a two-sample chi-squared test without continuity correction. A seeded Monte Carlo simulation estimates the p-value. Classes absent from both samples are ignored. If only one class remains, the statistic is 0 and the p-value is 1. Prediction alerts report the p-value as the score and fire below `DRIFT_CHI_PVALUE`.

## Repository layout

| Path                    | Contents                                                             |
| ----------------------- | -------------------------------------------------------------------- |
| `app/`                  | FastAPI apps, model loaders and database helpers for each adapter    |
| `drift/`                | Drift detectors for each adapter                                     |
| `models/<name>/`        | Model packages: `config.yaml` plus the trained `model.pkl`           |
| `training/`             | Training scripts for the example models                              |
| `scripts/`              | Traffic simulators, deploy helpers and the Postgres upgrade script   |
| `grafana/provisioning/` | Datasource and the three dashboards, as code                         |
| `sql/init.sql`          | Idempotent schema for all adapters                                   |
| `docker/`               | App and drift images (drift images omit the API and model libraries) |
| `requirements/`         | Pinned dependencies per image, plus `dev.txt` for tests              |
