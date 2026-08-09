# Tabular Regression Adapter Design

Veille's third task-type adapter, proving the task-type adapter architecture
generalizes to a third case (`tabular_classification`, `object_detection`,
and now `tabular_regression`) rather than happening to work for exactly the
two built so far. Chosen over a text classification adapter (this session's
smaller-scoped, faster-to-ship option — see `CLAUDE.md`'s "Next steps") and
over embeddings-based drift for the vision adapter (deliberately deferred at
its own design time as a materially bigger lift).

Unlike the object detection adapter, this one needs **no new inference
dependency** — still plain scikit-learn, same `joblib.dump()`/`joblib.load()`
pattern as the existing tabular classifier. That changes the shape of the
work: no new Dockerfile, no new heavy image, no new Compose-profile-driven
dependency isolation. The real work is entirely at the schema/logic/
dashboard layer — a new response shape, new DB tables, and different drift
math (a continuous target has no discrete classes to run chi-squared over).

Reused as-is, unchanged: `alerts`/`drift_scores` tables, the drift-job
cooldown machinery (`_fire_alert`/`touch_alert`/`insert_alert` in
`app/db.py`), `validate_features()`, the connection-pool pattern, the
FastAPI `lifespan`/rate-limiting/`/metrics` pattern, `ModelConfig`/
`get_config()`/`require_task_type()`, the Docker Compose profile mechanism,
`deploy.sh`/CI's deploy pattern.

## 1. Model & config

New dataset: `sklearn.datasets.load_diabetes()` — bundled with scikit-learn
(no download), 442 rows, 10 features. Same friction profile as the existing
Iris choice; consistent with the project's "small built-in dataset, not
synthetic data" convention.

`model/train_regression.py` (new, sibling to `model/train.py`):

```python
import joblib
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor

data = load_diabetes()
reg = RandomForestRegressor(n_estimators=100, random_state=42)
reg.fit(data.data, data.target)

joblib.dump(reg, "models/diabetes/model.pkl")
```

`models/diabetes/config.yaml` (new):

```yaml
task_type: tabular_regression
feature_names: [age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]
```

No `class_names` — already `Optional[list[str]]` on `ModelConfig`, so no
structural change needed there. `app/config.py`'s `SUPPORTED_TASK_TYPES`
gains `"tabular_regression"`:

```python
SUPPORTED_TASK_TYPES = {"tabular_classification", "object_detection", "tabular_regression"}
```

## 2. Response shape & uncertainty

`app/regression_schemas.py` (new):

```python
from pydantic import BaseModel

class RegressionPredictResponse(BaseModel):
    prediction: float
    uncertainty: float
```

`validate_features()` is imported directly from `app/schemas.py` — it only
checks a features dict against `feature_names`, already task-type-agnostic.

A plain regression prediction has no analog to classification's
`predict_proba()`-derived `confidence`. Since `RandomForestRegressor` is an
ensemble, the standard deviation across its individual trees' predictions is
a real (not fabricated) uncertainty signal, and keeps the model choice
consistent with the existing `RandomForestClassifier`:

`app/regression_model.py` (new):

```python
import joblib
import numpy as np

from app.config import get_config, model_path, require_task_type
from app.regression_schemas import RegressionPredictResponse

_reg = None


def _load():
    global _reg
    if _reg is None:
        _reg = joblib.load(model_path())
    return _reg


def warm_up():
    require_task_type("tabular_regression")
    _load()


def predict(features: dict[str, float]) -> RegressionPredictResponse:
    config = get_config()
    reg = _load()
    vector = np.array([[features[name] for name in config.feature_names]])
    prediction = float(reg.predict(vector)[0])
    tree_predictions = np.array([tree.predict(vector)[0] for tree in reg.estimators_])
    uncertainty = float(tree_predictions.std())
    return RegressionPredictResponse(
        prediction=round(prediction, 4),
        uncertainty=round(uncertainty, 4),
    )
```

## 3. Database — additive only, no volume wipe needed

Own tables, mirroring `predictions`/`reference_samples`'s shape but with a
`FLOAT` target instead of an `INTEGER` label (the schema this task type
actually needs, rather than stretching the classification tables to fit):

```sql
CREATE TABLE IF NOT EXISTS regression_predictions (
    id          SERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    features    JSONB NOT NULL,
    prediction  FLOAT NOT NULL,
    uncertainty FLOAT NOT NULL,
    latency_ms  FLOAT NOT NULL
);

CREATE TABLE IF NOT EXISTS regression_reference_samples (
    id       SERIAL PRIMARY KEY,
    features JSONB NOT NULL,
    target   FLOAT NOT NULL
);
```

Appended to `sql/init.sql`. No existing table is altered — same reasoning
CLAUDE.md already documents for the object detection adapter's tables: an
already-deployed host with a persistent `postgres_data` volume picks these
up via the now-automated idempotent re-apply (`deploy.sh`/CI's `deploy`
job), no `docker compose down -v` needed.

`app/regression_db.py` (new) holds only the prediction/reference-sample
functions specific to this adapter:

- `insert_regression_prediction(features, prediction, uncertainty, latency_ms)`
- `fetch_recent_regression_predictions(window) -> list[dict]` — same shape
  as `fetch_recent_predictions()`, but returns `{**features, "prediction": float}`
- `fetch_regression_reference_samples() -> list[dict]` — features only, for
  the feature-drift KS loop (mirrors `fetch_reference_samples()` exactly:
  `SELECT features FROM regression_reference_samples`)
- `fetch_regression_reference_targets() -> list[float]` — target values only
  (`SELECT target FROM regression_reference_samples`), for the
  prediction-drift KS check described below — tabular_classification has no
  equivalent, since its reference labels are never used in its own drift
  check (its chi-squared test compares recent predictions against a uniform
  expected distribution, not against reference labels)
- `seed_regression_reference_if_empty()` — seeds from `load_diabetes()` when
  `ACTIVE_MODEL == "diabetes"`, mirroring `seed_reference_if_empty()`'s
  guard/print pattern for any other `ACTIVE_MODEL`

Alert/drift-score functions (`insert_alert`, `touch_alert`,
`insert_drift_scores`, `prune_drift_scores`) are imported straight from
`app.db` — already task-type-agnostic, no new code needed.

## 4. API: `app/regression_main.py` (new)

Same structure as `app/main.py`: `lifespan` calls
`regression_model.warm_up()`, `db.init_pool()`,
`regression_db.seed_regression_reference_if_empty()`. Own Prometheus
metrics (`regression_requests_total`, `regression_latency_seconds` —
distinct names from tabular's, even though they run in separate processes,
matching the vision adapter's `detection_requests_total` naming precedent).
`/predict` rate-limited at `30/minute` — same as tabular_classification, not
vision's `10/minute`; a `RandomForestRegressor.predict()` call is exactly as
cheap as `RandomForestClassifier.predict()`, nothing like YOLO inference
cost.

```python
@app.post("/predict", response_model=RegressionPredictResponse)
@limiter.limit("30/minute")
def predict(request: Request, features: dict[str, float]):
    config = get_config()
    validate_features(features, config.feature_names)  # -> 422 on ValueError, same as tabular
    t0 = time.perf_counter()
    result = regression_model.predict(features)
    latency_ms = round((time.perf_counter() - t0) * 1000, 3)
    regression_db.insert_regression_prediction(features, result.prediction, result.uncertainty, latency_ms)
    REGRESSION_REQUESTS.inc()
    REGRESSION_LATENCY.observe(latency_ms / 1000)
    return result
```

## 5. Drift: `drift/regression_detector.py` (new)

Same shape as `drift/detector.py` — own file, not a shared base class,
consistent with how `drift/vision_detector.py` already re-implements its own
`check_drift()`/`main()` independently rather than sharing one with
`drift/detector.py`.

- **Feature drift** — identical per-feature KS-test loop, reusing the same
  `ks_2samp` primitive against `regression_reference_samples`' `features`.
- **Prediction drift** (replaces classification's chi-squared class-count
  check, which doesn't apply to a continuous target) — KS test comparing
  the distribution of recent predicted values against the reference
  dataset's true target values:

```python
ks_stat, _ = ks_2samp(recent_predictions, reference_targets)
scores["ks_prediction"] = round(float(ks_stat), 6)
if ks_stat > DRIFT_KS_THRESHOLD:
    _fire_alert("prediction_drift", None, float(ks_stat), DRIFT_KS_THRESHOLD)
```

Reuses `DRIFT_KS_THRESHOLD` (same statistic, same units as the per-feature
scores) rather than introducing a separate threshold env var.
`insert_drift_scores`/`prune_drift_scores`/`_fire_alert`/`main()`'s
fail-fast `get_config()`-before-`init_pool()` ordering are all identical to
`drift/detector.py`'s existing pattern.

## 6. Docker/Compose — no new Dockerfiles

Regression has no dependency delta from `tabular_classification` at all, so
a dedicated `Dockerfile.regression`/`Dockerfile.regression-drift` (mirroring
vision's per-adapter file split) would be near-duplicate files with nothing
to justify the duplication — vision's separate Dockerfiles exist to isolate
torch's install cost, a reason that doesn't apply here.

Instead, `app-regression`/`drift-regression` reuse the existing
`Dockerfile`/`Dockerfile.drift` images outright, overriding only the Compose
`command:`:

```yaml
app-regression:
  profiles: [regression]
  build: .
  image: ghcr.io/b-rine/veille:latest # same tag as `app` — byte-identical image
  ports:
    - 8000:8000
  environment:
    ACTIVE_MODEL: ${ACTIVE_MODEL:-diabetes}
    POSTGRES_DSN: postgresql://${POSTGRES_USER:-veille}:${POSTGRES_PASSWORD:-veille}@postgres:5432/${POSTGRES_DB:-veille}
  command:
    [
      "uvicorn",
      "app.regression_main:app",
      "--host",
      "0.0.0.0",
      "--port",
      "8000",
    ]
  depends_on:
    postgres:
      condition: service_healthy

drift-regression:
  profiles: [regression]
  build:
    context: .
    dockerfile: Dockerfile.drift
  image: ghcr.io/b-rine/veille-drift:latest # same tag as `drift`
  environment:
    ACTIVE_MODEL: ${ACTIVE_MODEL:-diabetes}
    POSTGRES_DSN: postgresql://${POSTGRES_USER:-veille}:${POSTGRES_PASSWORD:-veille}@postgres:5432/${POSTGRES_DB:-veille}
    DRIFT_INTERVAL_SECONDS: 300
    DRIFT_KS_THRESHOLD: 0.3
    DRIFT_WINDOW: 100
    ALERT_COOLDOWN_SECONDS: 1800
    DRIFT_SCORES_RETENTION_DAYS: 30
  command: ["python", "-m", "drift.regression_detector"]
  depends_on:
    postgres:
      condition: service_healthy
```

Reusing the same `image:` tags means no new GHCR pushes and no
`push-image`-job CI changes — whichever profile builds first "wins" the tag,
but content is identical either way since both build from the same
Dockerfile/context. `Dockerfile.drift` needs one addition: a
`COPY app/regression_db.py ./app/regression_db.py` line alongside its
existing `db.py`/`config.py` copies, so `drift.regression_detector`'s
`from app.regression_db import ...` resolves inside that lean image.

New Compose profile: `regression`.

## 7. Grafana dashboard

New `grafana-regression` service, mirroring `grafana-tabular`/
`grafana-vision`'s already-established profile-gated split (own
`dashboards-regression/` folder, shared `datasources/` mount, same
`3000:3000` port — safe since profiles are mutually exclusive).

`grafana/provisioning/dashboards-regression/veille-regression.json` panels:

1. Request volume — same query shape as tabular's, against
   `regression_predictions`.
2. Latency p50/p95 — same shape, against `regression_predictions.latency_ms`.
3. Prediction value distribution — histogram (there are no discrete classes
   to stack, unlike tabular's class-distribution panel).
4. Uncertainty over time — new panel, `avg(uncertainty)` per minute.
5. Feature KS drift scores — same query shape as tabular's existing panel
   (`drift_scores` where `metric_name LIKE 'ks_%'`), naturally picks up
   regression's per-feature scores since it's the same table/naming scheme.
6. Prediction KS drift score — new panel, `metric_name = 'ks_prediction'`.
7. Active alerts table — identical query to the existing panel (`alerts` is
   shared across all task types already).

## 8. Traffic simulator

`scripts/simulate_regression_traffic.py`, mirroring
`scripts/simulate_traffic.py`'s `--phase normal | shifted` /
`--continuous`/`--rate` flags (stdlib `urllib.request` only, no new dep):

- `normal` — samples real diabetes rows with small Gaussian noise.
- `shifted` — scales a subset of features (e.g. `bmi`/`bp`, the two
  clinically dominant predictors) to deliberately induce feature and
  prediction drift.

## 9. Testing

Mirrors the existing test suite's structure and mocking conventions:

- `tests/test_regression_schemas.py` — `RegressionPredictResponse`
  construction; `validate_features()` is already covered by
  `tests/test_schemas.py` and needs no new tests.
- `tests/test_regression_model.py` — model loads, `predict()` output types/
  ranges, `warm_up()` fails fast on a `task_type` mismatch (mirrors
  `tests/test_model.py::test_warm_up_fails_fast_on_task_type_mismatch`).
- `tests/test_regression_api.py` — `/health`, `/predict` happy path, 422 on
  bad features, rate-limit test (11th request in a minute → 429, mirroring
  the vision adapter's rate-limit test), lifespan fail-fast on `task_type`
  mismatch. Follows `tests/test_vision_api.py`'s `client` fixture pattern:
  patches `seed_regression_reference_if_empty` and `require_task_type` so
  these API-layer tests don't depend on the process-wide `ACTIVE_MODEL`
  actually being `diabetes`.
- `tests/test_regression_drift.py` — feature-KS and prediction-KS logic via
  `unittest.mock.patch`, mirroring `tests/test_drift.py`.
- `tests/test_regression_drift_integration.py` /
  `tests/test_regression_db_integration.py` — real Postgres,
  `pytestmark = skipif(not POSTGRES_DSN)`, mirroring the existing
  integration test files' pattern exactly.

CI's `test` job gains one line — `python model/train_regression.py` — so
`models/diabetes/model.pkl` exists before pytest runs (parallel to the
existing `python model/train.py` step). No other CI job changes needed:
`build` still only builds `Dockerfile`/`Dockerfile.drift` (unchanged),
`push-image` is unaffected since no new image tags exist, `deploy`'s schema
re-apply step already covers any new table via the existing idempotent
`sql/init.sql`.

## Out of scope

- Configuring real Oracle VM deploy secrets, adding
  `Dockerfile.vision`/`Dockerfile.vision-drift` to CI's `build` job — both
  already-deferred items, unrelated to this adapter.
- Embeddings-based drift — separate roadmap item, its own design.
- A `make setup`-equivalent target for the regression model specifically;
  `model/train_regression.py` is run manually for now, same as how the
  vision adapter's `yolov8n.pt` downloads on first use rather than through
  `make setup`.
