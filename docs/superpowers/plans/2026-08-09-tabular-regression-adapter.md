# Tabular Regression Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship Veille's third task-type adapter (`tabular_regression`) — a `RandomForestRegressor` on scikit-learn's built-in diabetes dataset, proving the task-type adapter architecture generalizes to a third case.

**Architecture:** Mirrors the existing `tabular_classification` adapter's shape (JSONB features request, own DB tables, own drift detector, own Grafana dashboard) but with a continuous target instead of discrete classes, and no new inference dependency — still plain scikit-learn. `app-regression`/`drift-regression` reuse the existing `Dockerfile`/`Dockerfile.drift` images via Compose command overrides rather than new Dockerfiles. Full rationale in `docs/superpowers/specs/2026-08-09-tabular-regression-adapter-design.md`.

**Tech Stack:** FastAPI, scikit-learn (`RandomForestRegressor`), psycopg2/Postgres, scipy (`ks_2samp`), slowapi, Prometheus client, Docker Compose profiles, Grafana provisioning-as-code.

## Global Constraints

- Every modified Python/Dockerfile/YAML/Markdown file must pass the existing pre-commit Trunk hook.
- No new Dockerfiles — `app-regression`/`drift-regression` reuse `Dockerfile`/`Dockerfile.drift` via Compose `command:` overrides, and reuse the same `image:` tags as `app`/`drift` (byte-identical images, no new GHCR pushes).
- `sql/init.sql` stays fully idempotent and additive-only for this plan — new statements are `CREATE TABLE IF NOT EXISTS` only; no existing table is altered.
- New Docker Compose services (`app-regression`, `drift-regression`, `grafana-regression`) follow the existing `profiles: [tabular]` / `profiles: [vision]` pattern — `profiles: [regression]`, mutually exclusive with the other two, never active by default (`COMPOSE_PROFILES` in `.env.example` stays `tabular`).
- `task_type: tabular_regression` is the only new value added to `app/config.py`'s `SUPPORTED_TASK_TYPES`; `ACTIVE_MODEL` for this adapter is `diabetes`.
- Configuring real Oracle VM deploy secrets and adding `Dockerfile.vision`/`Dockerfile.vision-drift` to CI's `build` job are explicitly out of scope (per the spec's own Out of Scope section, unrelated to this adapter).
- Embeddings-based drift for the vision adapter is a separate roadmap item — out of scope here.

---

### Task 1: Model config loader + diabetes model package

**Files:**

- Modify: `app/config.py`
- Create: `models/diabetes/config.yaml`
- Create: `model/train_regression.py`
- Test: `tests/test_config.py`

**Interfaces:**

- Produces: `app.config.SUPPORTED_TASK_TYPES` includes `"tabular_regression"`; `models/diabetes/config.yaml` (`task_type: tabular_regression`, `feature_names: [age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]`, no `class_names`); `models/diabetes/model.pkl` (produced locally by running `model/train_regression.py` — gitignored, not committed, but required for Task 2 onward's tests to pass).

- [ ] **Step 1: Write the failing test**

Add to `tests/test_config.py`, after `test_load_config_valid_object_detection`:

```python
def test_load_config_valid_tabular_regression(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "diabetes",
        """
        task_type: tabular_regression
        feature_names: [age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "diabetes")

    result = config.load_config()

    assert result.task_type == "tabular_regression"
    assert result.feature_names == [
        "age",
        "sex",
        "bmi",
        "bp",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
    ]
    assert result.class_names is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_config.py::test_load_config_valid_tabular_regression -v`
Expected: FAIL with `ValueError: Unsupported task_type 'tabular_regression' for model 'diabetes'; supported: [...]`.

- [ ] **Step 3: Add `tabular_regression` to `SUPPORTED_TASK_TYPES`**

In `app/config.py`, change:

```python
SUPPORTED_TASK_TYPES = {"tabular_classification", "object_detection"}
```

to:

```python
SUPPORTED_TASK_TYPES = {
    "tabular_classification",
    "object_detection",
    "tabular_regression",
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: all passing (previous tests + the new one).

- [ ] **Step 5: Create `models/diabetes/config.yaml`**

```yaml
task_type: tabular_regression
feature_names: [age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]
```

- [ ] **Step 6: Create `model/train_regression.py`**

Mirrors `model/train.py`'s structure exactly:

```python
import pathlib

import joblib
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

MODEL_PATH = pathlib.Path(__file__).parent.parent / "models" / "diabetes" / "model.pkl"


def train():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    diabetes = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        diabetes.data, diabetes.target, test_size=0.2, random_state=42
    )
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train, y_train)
    r2 = reg.score(X_test, y_test)
    joblib.dump(reg, MODEL_PATH)
    print(f"Trained RandomForestRegressor — test R^2: {r2:.3f}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
```

- [ ] **Step 7: Run it to produce the pickle needed by later tasks**

```bash
.venv/bin/python model/train_regression.py
```

Expected: prints a test R² (diabetes + `RandomForestRegressor` typically lands around 0.4-0.5 — real held-out signal, not a bug if it's not higher, this dataset is genuinely noisy) and confirms `models/diabetes/model.pkl` was written. `model.pkl` is gitignored (matches `models/iris/model.pkl`'s existing gitignore entry — verify with `git status` that it doesn't show as untracked-to-add).

- [ ] **Step 8: Commit**

```bash
git add app/config.py tests/test_config.py models/diabetes/config.yaml model/train_regression.py
git commit -m "feat: add tabular_regression task type and diabetes model package"
```

---

### Task 2: Regression response schema & model service

**Files:**

- Create: `app/regression_schemas.py`
- Create: `app/regression_model.py`
- Test: `tests/test_regression_schemas.py`
- Test: `tests/test_regression_model.py`

**Interfaces:**

- Consumes: `app.config.get_config`, `app.config.model_path`, `app.config.require_task_type` (existing, unchanged). `models/diabetes/config.yaml`/`model.pkl` (Task 1).
- Produces: `app.regression_schemas.RegressionPredictResponse(prediction: float, uncertainty: float)`; `app.regression_model.warm_up() -> None`; `app.regression_model.predict(features: dict[str, float]) -> RegressionPredictResponse`.

**Depends on:** Task 1 (`models/diabetes/model.pkl` must exist locally).

- [ ] **Step 1: Write the failing schema test**

Create `tests/test_regression_schemas.py`:

```python
from app.regression_schemas import RegressionPredictResponse


def test_response_fields():
    resp = RegressionPredictResponse(prediction=142.5, uncertainty=12.3)
    assert isinstance(resp.prediction, float)
    assert isinstance(resp.uncertainty, float)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_regression_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.regression_schemas'`.

- [ ] **Step 3: Create `app/regression_schemas.py`**

```python
from pydantic import BaseModel


class RegressionPredictResponse(BaseModel):
    prediction: float
    uncertainty: float
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_regression_schemas.py -v`
Expected: 1 passed.

- [ ] **Step 5: Write the failing tests for `app/regression_model.py`**

Create `tests/test_regression_model.py`:

```python
from unittest.mock import patch

import pytest
from sklearn.datasets import load_diabetes

from app import config as config_module
from app import regression_model
from app.regression_schemas import RegressionPredictResponse

_diabetes = load_diabetes()
FEATURE_NAMES = list(_diabetes.feature_names)
SAMPLE = dict(zip(FEATURE_NAMES, map(float, _diabetes.data[0]), strict=False))


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    monkeypatch.setattr(config_module, "ACTIVE_MODEL", "diabetes")
    config_module._config = None
    yield
    config_module._config = None


def test_predict_returns_response():
    result = regression_model.predict(SAMPLE)
    assert isinstance(result, RegressionPredictResponse)


def test_prediction_is_finite_float():
    result = regression_model.predict(SAMPLE)
    assert isinstance(result.prediction, float)
    assert 0.0 < result.prediction < 400.0  # diabetes target range is roughly 25-346


def test_uncertainty_is_non_negative():
    result = regression_model.predict(SAMPLE)
    assert result.uncertainty >= 0.0


def test_warm_up_fails_fast_on_task_type_mismatch():
    with patch(
        "app.regression_model.require_task_type", side_effect=RuntimeError("mismatch")
    ) as mock_require:
        with pytest.raises(RuntimeError, match="mismatch"):
            regression_model.warm_up()
        mock_require.assert_called_once_with("tabular_regression")
```

(The `_active_model_diabetes` fixture is needed because `ACTIVE_MODEL` defaults to `"iris"` — without it, `regression_model.predict()`'s internal `get_config()` call would load the iris config, whose `feature_names` don't match `SAMPLE`'s diabetes keys.)

- [ ] **Step 6: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_regression_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.regression_model'`.

- [ ] **Step 7: Create `app/regression_model.py`**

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
    """Force the model config and pickle to load now, rather than lazily on
    the first /predict request. Mirrors app/model.py's warm_up()."""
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

- [ ] **Step 8: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_regression_model.py -v`
Expected: 4 passed.

- [ ] **Step 9: Commit**

```bash
git add app/regression_schemas.py app/regression_model.py tests/test_regression_schemas.py tests/test_regression_model.py
git commit -m "feat: add regression response schema and model service"
```

---

### Task 3: Database schema for regression

**Files:**

- Modify: `sql/init.sql`

**Interfaces:**

- Produces: `regression_predictions(id, ts, features JSONB, prediction FLOAT, uncertainty FLOAT, latency_ms FLOAT)`, `regression_reference_samples(id, features JSONB, target FLOAT)`. Existing tables are untouched — purely additive.

- [ ] **Step 1: Append the new tables**

Add to the end of `sql/init.sql`:

```sql
-- Tabular regression: mirrors predictions/reference_samples' shape, but
-- with a continuous FLOAT target instead of an INTEGER class label.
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

- [ ] **Step 2: Verify the DDL applies cleanly**

```bash
docker run --rm -d --name veille-regression-schema-check -e POSTGRES_DB=veille -e POSTGRES_USER=veille -e POSTGRES_PASSWORD=veille -v "$(pwd)/sql/init.sql:/docker-entrypoint-initdb.d/init.sql" postgres:15-alpine
sleep 5
docker exec veille-regression-schema-check psql -U veille -c "\d regression_predictions"
docker exec veille-regression-schema-check psql -U veille -c "\d regression_reference_samples"
docker rm -f veille-regression-schema-check
```

Expected: both tables described with no errors.

- [ ] **Step 3: Commit**

```bash
git add sql/init.sql
git commit -m "feat: add regression_predictions/regression_reference_samples tables"
```

---

### Task 4: Regression database access layer

**Files:**

- Create: `app/regression_db.py`
- Create: `tests/test_regression_db_integration.py`

**Interfaces:**

- Consumes: `app.db.get_conn` (existing, unchanged). `regression_predictions`/`regression_reference_samples` tables (Task 3).
- Produces: `app.regression_db.insert_regression_prediction(features: dict, prediction: float, uncertainty: float, latency_ms: float) -> None`, `app.regression_db.fetch_recent_regression_predictions(window: int) -> list[dict]` (each dict: `{**features, "prediction": float}`), `app.regression_db.fetch_regression_reference_samples() -> list[dict]` (features only), `app.regression_db.fetch_regression_reference_targets() -> list[float]`, `app.regression_db.seed_regression_reference_if_empty() -> None`.

**Depends on:** Task 1 (`models/diabetes/config.yaml`, for `seed_regression_reference_if_empty()`'s `feature_names` lookup), Task 3.

- [ ] **Step 1: Write the failing integration test**

Create `tests/test_regression_db_integration.py`:

```python
"""Integration tests for app/regression_db.py — no mocking of the DB layer.
Requires POSTGRES_DSN (set by CI's postgres service; run
`docker compose up -d postgres` locally with POSTGRES_DSN exported to
run these outside CI).
"""

import os

import pytest

import app.db as db
import app.regression_db as regression_db
from app import config

pytestmark = pytest.mark.skipif(
    not os.getenv("POSTGRES_DSN"),
    reason="requires POSTGRES_DSN (real Postgres) — set by CI, or run "
    "docker compose up -d postgres locally and export POSTGRES_DSN",
)


@pytest.fixture(scope="module", autouse=True)
def _pool():
    db.init_pool()


@pytest.fixture(autouse=True)
def _clean_state():
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE regression_predictions, regression_reference_samples RESTART IDENTITY"
            )
    yield


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_MODEL", "diabetes")
    config._config = None
    yield
    config._config = None


def test_insert_and_fetch_prediction_roundtrips_features_dict():
    features = {
        "age": 0.038,
        "sex": 0.05,
        "bmi": 0.062,
        "bp": 0.022,
        "s1": -0.044,
        "s2": -0.035,
        "s3": -0.043,
        "s4": -0.003,
        "s5": 0.02,
        "s6": -0.018,
    }
    regression_db.insert_regression_prediction(
        features=features, prediction=142.5, uncertainty=12.3, latency_ms=4.2
    )

    rows = regression_db.fetch_recent_regression_predictions(window=10)

    assert len(rows) == 1
    row = rows[0]
    assert row["prediction"] == 142.5
    assert row["age"] == 0.038
    assert row["bmi"] == 0.062


def test_seed_regression_reference_if_empty_writes_flattened_features():
    regression_db.seed_regression_reference_if_empty()

    samples = regression_db.fetch_regression_reference_samples()
    targets = regression_db.fetch_regression_reference_targets()

    assert len(samples) == 442  # diabetes dataset size
    assert len(targets) == 442
    assert set(samples[0].keys()) == {
        "age",
        "sex",
        "bmi",
        "bp",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
    }


def test_seed_regression_reference_if_empty_is_idempotent():
    regression_db.seed_regression_reference_if_empty()
    regression_db.seed_regression_reference_if_empty()

    samples = regression_db.fetch_regression_reference_samples()
    assert len(samples) == 442


def test_seed_regression_reference_if_empty_skips_for_non_diabetes_model(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_MODEL", "some-other-model")

    regression_db.seed_regression_reference_if_empty()

    samples = regression_db.fetch_regression_reference_samples()
    assert samples == []
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
docker compose up -d postgres
sleep 5
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_regression_db_integration.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.regression_db'`.

- [ ] **Step 3: Create `app/regression_db.py`**

```python
import json

from psycopg2.extras import Json

from app.db import get_conn


def insert_regression_prediction(
    features: dict, prediction: float, uncertainty: float, latency_ms: float
) -> None:
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO regression_predictions
                   (features, prediction, uncertainty, latency_ms)
                   VALUES (%s, %s, %s, %s)""",
                (Json(features), prediction, uncertainty, latency_ms),
            )


def fetch_recent_regression_predictions(window: int) -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                "SELECT features, prediction FROM regression_predictions ORDER BY ts DESC LIMIT %s",
                (window,),
            )
            rows = []
            for features, prediction in cur.fetchall():
                row = dict(features)
                row["prediction"] = prediction
                rows.append(row)
            return rows


def fetch_regression_reference_samples() -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT features FROM regression_reference_samples")
            return [dict(features) for (features,) in cur.fetchall()]


def fetch_regression_reference_targets() -> list[float]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT target FROM regression_reference_samples")
            return [target for (target,) in cur.fetchall()]


def seed_regression_reference_if_empty():
    from app.config import ACTIVE_MODEL, get_config

    if ACTIVE_MODEL != "diabetes":
        print(
            json.dumps(
                {
                    "event": "skip_seed",
                    "reason": f"no built-in reference dataset for model {ACTIVE_MODEL!r}",
                }
            )
        )
        return

    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM regression_reference_samples")
            if cur.fetchone()[0] > 0:
                return
            from sklearn.datasets import load_diabetes

            diabetes = load_diabetes()
            feature_names = get_config().feature_names
            rows = [
                (
                    Json(dict(zip(feature_names, map(float, row), strict=False))),
                    float(target),
                )
                for row, target in zip(diabetes.data, diabetes.target, strict=False)
            ]
            cur.executemany(
                "INSERT INTO regression_reference_samples (features, target) VALUES (%s, %s)",
                rows,
            )
            print(f"Seeded {len(diabetes.data)} diabetes reference samples")
```

- [ ] **Step 4: Run the test to verify it passes**

```bash
docker compose down -v
docker compose up -d postgres
sleep 5
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_regression_db_integration.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Clean up and commit**

```bash
docker compose down -v
unset POSTGRES_DSN
git add app/regression_db.py tests/test_regression_db_integration.py
git commit -m "feat: add regression database access layer"
```

---

### Task 5: Regression FastAPI app

**Files:**

- Create: `app/regression_main.py`
- Test: `tests/test_regression_api.py`

**Interfaces:**

- Consumes: `app.regression_model.warm_up`/`predict` (Task 2), `app.regression_db.insert_regression_prediction`/`seed_regression_reference_if_empty` (Task 4), `app.db.init_pool` (existing), `app.schemas.validate_features` (existing), `app.config.get_config` (existing).
- Produces: `app.regression_main.app` (FastAPI instance), `app.regression_main.limiter` (`slowapi.Limiter`, needed by Task 5's own rate-limit test and no one else's).

**Depends on:** Task 2, Task 4.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_regression_api.py`:

```python
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.regression_main import app
from app.regression_schemas import RegressionPredictResponse

DIABETES_SAMPLE = {
    "age": 0.038,
    "sex": 0.05,
    "bmi": 0.062,
    "bp": 0.022,
    "s1": -0.044,
    "s2": -0.035,
    "s3": -0.043,
    "s4": -0.003,
    "s5": 0.02,
    "s6": -0.018,
}


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    from app import config as config_module

    monkeypatch.setattr(config_module, "ACTIVE_MODEL", "diabetes")
    config_module._config = None
    yield
    config_module._config = None


@pytest.fixture
def client():
    # warm_up() and seed_regression_reference_if_empty() are patched out so
    # these API-layer tests don't need a real model.pkl loaded or real
    # Postgres — the task_type mismatch case is already covered at the
    # correct layer by test_regression_model.py, mirroring how
    # tests/test_model.py (not test_api.py) covers it for tabular
    # classification.
    with (
        patch("app.regression_main.regression_model.warm_up"),
        patch("app.regression_main.regression_db.seed_regression_reference_if_empty"),
    ):
        with TestClient(app) as c:
            yield c


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    from app.regression_main import limiter

    limiter.reset()
    yield


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_valid(client):
    fake_result = RegressionPredictResponse(prediction=142.5, uncertainty=12.3)
    with patch("app.regression_main.regression_model.predict", return_value=fake_result):
        resp = client.post("/predict", json=DIABETES_SAMPLE)
    assert resp.status_code == 200
    assert resp.json() == {"prediction": 142.5, "uncertainty": 12.3}


def test_predict_missing_field_rejected(client):
    sample = dict(DIABETES_SAMPLE)
    del sample["bmi"]
    resp = client.post("/predict", json=sample)
    assert resp.status_code == 422


def test_predict_extra_feature_rejected(client):
    sample = dict(DIABETES_SAMPLE)
    sample["bonus_feature"] = 1.0
    resp = client.post("/predict", json=sample)
    assert resp.status_code == 422


def test_metrics_exposes_regression_counters(client):
    fake_result = RegressionPredictResponse(prediction=142.5, uncertainty=12.3)
    with patch("app.regression_main.regression_model.predict", return_value=fake_result):
        client.post("/predict", json=DIABETES_SAMPLE)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "regression_requests_total" in resp.text
    assert "regression_latency_seconds" in resp.text


def test_predict_rate_limited_after_thirty_requests_per_minute(client):
    fake_result = RegressionPredictResponse(prediction=142.5, uncertainty=12.3)
    with patch("app.regression_main.regression_model.predict", return_value=fake_result):
        for _ in range(30):
            resp = client.post("/predict", json=DIABETES_SAMPLE)
            assert resp.status_code == 200
        resp = client.post("/predict", json=DIABETES_SAMPLE)
    assert resp.status_code == 429
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_regression_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.regression_main'`.

- [ ] **Step 3: Create `app/regression_main.py`**

```python
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import app.db as db
import app.regression_db as regression_db
import app.regression_model as regression_model
from app.config import get_config
from app.regression_schemas import RegressionPredictResponse
from app.schemas import validate_features

REGRESSION_REQUESTS = Counter(
    "regression_requests_total", "Total regression prediction requests"
)
REGRESSION_LATENCY = Histogram(
    "regression_latency_seconds", "Regression prediction request latency in seconds"
)
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    regression_model.warm_up()
    db.init_pool()
    regression_db.seed_regression_reference_if_empty()
    yield


app = FastAPI(
    title="Veille (regression)",
    description="ML Observability Platform — regression prediction API",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=RegressionPredictResponse)
@limiter.limit("30/minute")
def predict(request: Request, features: dict[str, float]):
    config = get_config()
    try:
        validate_features(features, config.feature_names)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    t0 = time.perf_counter()
    result = regression_model.predict(features)
    latency_s = time.perf_counter() - t0
    latency_ms = round(latency_s * 1000, 3)
    regression_db.insert_regression_prediction(
        features=features,
        prediction=result.prediction,
        uncertainty=result.uncertainty,
        latency_ms=latency_ms,
    )
    REGRESSION_REQUESTS.inc()
    REGRESSION_LATENCY.observe(latency_s)
    return result
```

(`fastapi`, `slowapi`, `prometheus-client`, `scikit-learn` are already in `requirements.txt` — no new dependency needed.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_regression_api.py -v`
Expected: 6 passed.

- [ ] **Step 5: Run the full non-integration suite to confirm no regressions**

Run: `.venv/bin/python -m pytest tests/ -k "not integration" -v`
Expected: all passing.

- [ ] **Step 6: Commit**

```bash
git add app/regression_main.py tests/test_regression_api.py
git commit -m "feat: add regression FastAPI app"
```

---

### Task 6: Regression drift detector

**Files:**

- Create: `drift/regression_detector.py`
- Test: `tests/test_regression_drift.py`

**Interfaces:**

- Consumes: `app.regression_db.fetch_recent_regression_predictions`/`fetch_regression_reference_samples`/`fetch_regression_reference_targets` (Task 4); `app.db.init_pool`/`insert_alert`/`touch_alert`/`insert_drift_scores`/`prune_drift_scores` (existing, unchanged); `app.config.get_config` (existing).
- Produces: `drift.regression_detector.check_drift() -> None`, `drift.regression_detector.main() -> None`, `drift.regression_detector._alert_state` (module-level dict, needed by this task's own test fixture only).

**Depends on:** Task 4.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_regression_drift.py`:

```python
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.datasets import load_diabetes

from drift import regression_detector
from drift.regression_detector import check_drift

_diabetes = load_diabetes()
FEATURES = list(_diabetes.feature_names)
_REFERENCE = [dict(zip(FEATURES, map(float, row), strict=False)) for row in _diabetes.data]
_REFERENCE_TARGETS = [float(t) for t in _diabetes.target]


@pytest.fixture(autouse=True)
def _reset_alert_cooldown():
    regression_detector._alert_state.clear()


def _make_recent(predictions, feature_scale=1.0):
    rows = []
    for i, pred in enumerate(predictions):
        base = _diabetes.data[i % len(_diabetes.data)]
        row = {f: float(base[j]) * feature_scale for j, f in enumerate(FEATURES)}
        row["prediction"] = pred
        rows.append(row)
    return rows


@contextmanager
def _patched(recent, reference=_REFERENCE, reference_targets=_REFERENCE_TARGETS):
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "drift.regression_detector.fetch_recent_regression_predictions",
                return_value=recent,
            )
        )
        stack.enter_context(
            patch(
                "drift.regression_detector.fetch_regression_reference_samples",
                return_value=reference,
            )
        )
        stack.enter_context(
            patch(
                "drift.regression_detector.fetch_regression_reference_targets",
                return_value=reference_targets,
            )
        )
        mock_alert = stack.enter_context(patch("drift.regression_detector.insert_alert"))
        stack.enter_context(patch("drift.regression_detector.insert_drift_scores"))
        stack.enter_context(patch("drift.regression_detector.prune_drift_scores"))
        mock_touch = stack.enter_context(patch("drift.regression_detector.touch_alert"))
        yield mock_alert, mock_touch


def test_skip_on_empty_predictions():
    with (
        patch(
            "drift.regression_detector.fetch_recent_regression_predictions",
            return_value=[],
        ),
        patch(
            "drift.regression_detector.fetch_regression_reference_samples",
            return_value=_REFERENCE,
        ),
        patch(
            "drift.regression_detector.fetch_regression_reference_targets",
            return_value=_REFERENCE_TARGETS,
        ),
        patch("drift.regression_detector.insert_alert") as mock_alert,
    ):
        check_drift()
        mock_alert.assert_not_called()


def test_no_prediction_drift_when_predictions_match_reference_distribution():
    recent = _make_recent(_REFERENCE_TARGETS[:100])
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "prediction_drift" not in alert_types


def test_prediction_drift_when_predictions_are_shifted():
    shifted = [t + 500 for t in _REFERENCE_TARGETS[:100]]
    recent = _make_recent(shifted)
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "prediction_drift" in alert_types


def test_no_feature_drift_normal():
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(_diabetes.data), size=100)
    recent = [
        {
            **{f: float(_diabetes.data[i][j]) for j, f in enumerate(FEATURES)},
            "prediction": float(_diabetes.target[i]),
        }
        for i in indices
    ]
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "feature_drift" not in alert_types


def test_feature_drift_shifted():
    recent = _make_recent(_REFERENCE_TARGETS[:100], feature_scale=3.0)
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        drifted_features = {
            call.args[1]
            for call in mock_alert.call_args_list
            if call.args[0] == "feature_drift"
        }
        assert "bmi" in drifted_features
        assert "bp" in drifted_features


def test_main_fails_fast_on_bad_config():
    with (
        patch(
            "drift.regression_detector.get_config", side_effect=FileNotFoundError
        ) as mock_config,
        patch("drift.regression_detector.init_pool") as mock_init_pool,
    ):
        with pytest.raises(FileNotFoundError):
            regression_detector.main()
        mock_config.assert_called_once()
        mock_init_pool.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_regression_drift.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'drift.regression_detector'`.

- [ ] **Step 3: Create `drift/regression_detector.py`**

```python
import json
import os
import time

import numpy as np
from apscheduler.schedulers.blocking import BlockingScheduler
from scipy.stats import ks_2samp

from app.config import get_config
from app.db import (
    init_pool,
    insert_alert,
    insert_drift_scores,
    prune_drift_scores,
    touch_alert,
)
from app.regression_db import (
    fetch_recent_regression_predictions,
    fetch_regression_reference_samples,
    fetch_regression_reference_targets,
)

DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", 100))
DRIFT_INTERVAL_SECONDS = int(os.getenv("DRIFT_INTERVAL_SECONDS", 300))
DRIFT_KS_THRESHOLD = float(os.getenv("DRIFT_KS_THRESHOLD", 0.3))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", 1800))
DRIFT_SCORES_RETENTION_DAYS = int(os.getenv("DRIFT_SCORES_RETENTION_DAYS", 30))

# Tracks the current alert "episode" per (alert_type, feature_name), same
# cooldown/refresh pattern as drift/detector.py.
_alert_state: dict[tuple[str, str | None], tuple[float, int | None]] = {}


def _fire_alert(
    alert_type: str, feature_name: str | None, score: float, threshold: float
):
    key = (alert_type, feature_name)
    now = time.time()
    last_ts, last_id = _alert_state.get(key, (0, None))
    if last_id is not None and now - last_ts < ALERT_COOLDOWN_SECONDS:
        touch_alert(last_id, score)
        _alert_state[key] = (now, last_id)
        return
    new_id = insert_alert(alert_type, feature_name, score, threshold)
    _alert_state[key] = (now, new_id)


def check_drift():
    recent = fetch_recent_regression_predictions(DRIFT_WINDOW)
    if not recent:
        print(json.dumps({"event": "skip", "reason": "no predictions yet"}), flush=True)
        return

    reference = fetch_regression_reference_samples()
    reference_targets = fetch_regression_reference_targets()
    config = get_config()
    features = config.feature_names

    scores = {}
    alerts_fired = []

    # --- prediction drift (KS test: recent predictions vs reference targets) ---
    recent_predictions = np.array([r["prediction"] for r in recent])
    ks_stat, _ = ks_2samp(recent_predictions, np.array(reference_targets))
    scores["ks_prediction"] = round(float(ks_stat), 6)
    if ks_stat > DRIFT_KS_THRESHOLD:
        _fire_alert("prediction_drift", None, float(ks_stat), DRIFT_KS_THRESHOLD)
        alerts_fired.append("prediction_drift")

    # --- feature drift (KS test per feature) ---
    ref_arrays = {f: np.array([r[f] for r in reference]) for f in features}
    rec_arrays = {f: np.array([r[f] for r in recent]) for f in features}
    for feat in features:
        ks_stat, _ = ks_2samp(rec_arrays[feat], ref_arrays[feat])
        scores[f"ks_{feat}"] = round(float(ks_stat), 6)
        if ks_stat > DRIFT_KS_THRESHOLD:
            _fire_alert("feature_drift", feat, float(ks_stat), DRIFT_KS_THRESHOLD)
            alerts_fired.append(f"feature_drift:{feat}")

    insert_drift_scores(scores)
    prune_drift_scores(DRIFT_SCORES_RETENTION_DAYS)

    print(
        json.dumps(
            {
                "event": "drift_check",
                "window": len(recent),
                "scores": scores,
                "alerts": alerts_fired,
            }
        ),
        flush=True,
    )


def main():
    # Force config load now: a bad ACTIVE_MODEL would otherwise only surface
    # inside check_drift(), where APScheduler's default executor swallows
    # exceptions and just logs them instead of crashing the process.
    get_config()
    init_pool()
    print(
        json.dumps(
            {
                "event": "startup",
                "interval_seconds": DRIFT_INTERVAL_SECONDS,
                "ks_threshold": DRIFT_KS_THRESHOLD,
                "window": DRIFT_WINDOW,
            }
        ),
        flush=True,
    )

    scheduler = BlockingScheduler()
    scheduler.add_job(
        check_drift,
        "interval",
        seconds=DRIFT_INTERVAL_SECONDS,
        next_run_time=__import__("datetime").datetime.now(),
    )
    scheduler.start()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_regression_drift.py -v`
Expected: 6 passed.

- [ ] **Step 5: Run the full non-integration suite**

Run: `.venv/bin/python -m pytest tests/ -k "not integration" -v`
Expected: all passing.

- [ ] **Step 6: Commit**

```bash
git add drift/regression_detector.py tests/test_regression_drift.py
git commit -m "feat: add regression drift detector"
```

---

### Task 7: Docker Compose services for the regression profile

**Files:**

- Modify: `docker-compose.yml`
- Modify: `Dockerfile.drift`

**Interfaces:**

- Consumes: `Dockerfile`/`Dockerfile.drift` (existing — `Dockerfile.drift` gets one new `COPY` line so `drift.regression_detector`'s `from app.regression_db import ...` resolves inside that lean image); `app.regression_main:app` (Task 5); `drift.regression_detector` (Task 6).
- Produces: `docker-compose.yml` services `app-regression`, `drift-regression`; new Compose profile `regression`.

**Depends on:** Task 5, Task 6.

- [ ] **Step 1: Add the `regression_db.py` copy to `Dockerfile.drift`**

In `Dockerfile.drift`, change:

```dockerfile
COPY app/__init__.py ./app/__init__.py
COPY app/db.py ./app/db.py
COPY app/config.py ./app/config.py
COPY models/ ./models/
COPY drift/ ./drift/
```

to:

```dockerfile
COPY app/__init__.py ./app/__init__.py
COPY app/db.py ./app/db.py
COPY app/config.py ./app/config.py
COPY app/regression_db.py ./app/regression_db.py
COPY models/ ./models/
COPY drift/ ./drift/
```

- [ ] **Step 2: Add `app-regression`/`drift-regression` to `docker-compose.yml`**

Insert immediately after the `drift-vision` service block (before `grafana-tabular`):

```yaml
app-regression:
  profiles: [regression]
  build: .
  image: ghcr.io/b-rine/veille:latest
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
  image: ghcr.io/b-rine/veille-drift:latest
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

(No `DRIFT_CHI_PVALUE` — this adapter has no chi-squared check.)

- [ ] **Step 3: Build and verify the regression stack starts**

```bash
cp .env.example .env
docker compose --profile regression up -d --build
i=0; until curl -s -m 2 http://localhost:8000/health | grep -q ok; do i=$((i+1)); if [ $i -gt 30 ]; then echo TIMEOUT; docker compose --profile regression logs app-regression --tail 50; break; fi; sleep 2; done
curl -s http://localhost:8000/health
```

Expected: `{"status":"ok"}`.

- [ ] **Step 4: Verify `/predict` works end-to-end**

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":0.038,"sex":0.05,"bmi":0.062,"bp":0.022,"s1":-0.044,"s2":-0.035,"s3":-0.043,"s4":-0.003,"s5":0.02,"s6":-0.018}'
```

Expected: `{"prediction": <float>, "uncertainty": <float>}`.

- [ ] **Step 5: Verify the drift container starts and reports healthy**

```bash
sleep 10
docker compose --profile regression logs drift-regression --tail 20
docker compose --profile regression ps drift-regression
```

Expected: logs show a JSON `"event": "startup"` line; `ps` shows the container running (no crash loop — confirms Task 7's `Dockerfile.drift` change let `from app.regression_db import ...` resolve).

- [ ] **Step 6: Clean up**

```bash
docker compose --profile regression down -v
rm .env
```

- [ ] **Step 7: Commit**

```bash
git add docker-compose.yml Dockerfile.drift
git commit -m "feat: add app-regression/drift-regression Compose services"
```

---

### Task 8: Grafana regression dashboard

**Files:**

- Create: `grafana/provisioning/dashboards-regression/dashboard.yaml`
- Create: `grafana/provisioning/dashboards-regression/veille-regression.json`
- Modify: `docker-compose.yml`

**Interfaces:** None — infrastructure/provisioning only.

**Depends on:** Task 7 (needs the `regression` Compose profile to exist).

- [ ] **Step 1: Create the dashboard provider config**

Create `grafana/provisioning/dashboards-regression/dashboard.yaml` (identical content to `dashboards-tabular`/`dashboards-vision`'s copies):

```yaml
apiVersion: 1
providers:
  - name: veille
    type: file
    options:
      path: /etc/grafana/provisioning/dashboards
```

- [ ] **Step 2: Create the dashboard JSON**

Create `grafana/provisioning/dashboards-regression/veille-regression.json`:

```json
{
  "id": null,
  "uid": "veille-regression",
  "title": "Veille — Regression Observability",
  "timezone": "browser",
  "schemaVersion": 38,
  "version": 1,
  "refresh": "30s",
  "time": { "from": "now-1h", "to": "now" },
  "panels": [
    {
      "id": 1,
      "title": "Request Volume",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 0, "y": 0 },
      "datasource": { "type": "postgres", "uid": "veille-postgres" },
      "fieldConfig": {
        "defaults": {
          "unit": "short",
          "custom": { "lineWidth": 1, "fillOpacity": 10 }
        },
        "overrides": []
      },
      "options": {
        "tooltip": { "mode": "single" },
        "legend": { "displayMode": "list", "placement": "bottom" }
      },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "postgres", "uid": "veille-postgres" },
          "rawSql": "SELECT date_trunc('minute', ts) AS time, COUNT(*) AS requests\nFROM regression_predictions\nWHERE $__timeFilter(ts)\nGROUP BY 1\nORDER BY 1",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 2,
      "title": "Latency p50 / p95 (ms)",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 12, "y": 0 },
      "datasource": { "type": "postgres", "uid": "veille-postgres" },
      "fieldConfig": {
        "defaults": {
          "unit": "ms",
          "custom": { "lineWidth": 1, "fillOpacity": 10 }
        },
        "overrides": []
      },
      "options": {
        "tooltip": { "mode": "multi" },
        "legend": { "displayMode": "list", "placement": "bottom" }
      },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "postgres", "uid": "veille-postgres" },
          "rawSql": "SELECT\n  date_trunc('minute', ts) AS time,\n  percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50,\n  percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95\nFROM regression_predictions\nWHERE $__timeFilter(ts)\nGROUP BY 1\nORDER BY 1",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 3,
      "title": "Prediction Value Distribution",
      "type": "histogram",
      "gridPos": { "h": 8, "w": 12, "x": 0, "y": 8 },
      "datasource": { "type": "postgres", "uid": "veille-postgres" },
      "fieldConfig": {
        "defaults": { "unit": "short" },
        "overrides": []
      },
      "options": {
        "legend": { "displayMode": "list", "placement": "bottom" }
      },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "postgres", "uid": "veille-postgres" },
          "rawSql": "SELECT prediction\nFROM regression_predictions\nWHERE $__timeFilter(ts)",
          "rawQuery": true,
          "format": "table"
        }
      ]
    },
    {
      "id": 4,
      "title": "Uncertainty",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 12, "y": 8 },
      "datasource": { "type": "postgres", "uid": "veille-postgres" },
      "fieldConfig": {
        "defaults": {
          "unit": "short",
          "custom": { "lineWidth": 1, "fillOpacity": 10 }
        },
        "overrides": []
      },
      "options": {
        "tooltip": { "mode": "single" },
        "legend": { "displayMode": "list", "placement": "bottom" }
      },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "postgres", "uid": "veille-postgres" },
          "rawSql": "SELECT date_trunc('minute', ts) AS time, AVG(uncertainty) AS avg_uncertainty\nFROM regression_predictions\nWHERE $__timeFilter(ts)\nGROUP BY 1\nORDER BY 1",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 5,
      "title": "Feature Drift Scores (KS statistic)",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 0, "y": 16 },
      "datasource": { "type": "postgres", "uid": "veille-postgres" },
      "fieldConfig": {
        "defaults": {
          "unit": "short",
          "min": 0,
          "max": 1,
          "displayName": "${__field.labels.metric_name}",
          "custom": {
            "lineWidth": 2,
            "fillOpacity": 10,
            "thresholdsStyle": { "mode": "line" }
          },
          "thresholds": {
            "mode": "absolute",
            "steps": [
              { "color": "green", "value": null },
              { "color": "red", "value": 0.3 }
            ]
          }
        },
        "overrides": []
      },
      "options": {
        "tooltip": { "mode": "multi" },
        "legend": { "displayMode": "list", "placement": "bottom" }
      },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "postgres", "uid": "veille-postgres" },
          "rawSql": "SELECT ts AS time, metric_name, score\nFROM drift_scores\nWHERE $__timeFilter(ts) AND metric_name LIKE 'ks_%' AND metric_name != 'ks_prediction'\nORDER BY ts",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 6,
      "title": "Prediction Drift (KS statistic)",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 12, "y": 16 },
      "datasource": { "type": "postgres", "uid": "veille-postgres" },
      "fieldConfig": {
        "defaults": {
          "unit": "short",
          "min": 0,
          "max": 1,
          "custom": {
            "lineWidth": 2,
            "fillOpacity": 10,
            "thresholdsStyle": { "mode": "line" }
          },
          "thresholds": {
            "mode": "absolute",
            "steps": [
              { "color": "green", "value": null },
              { "color": "red", "value": 0.3 }
            ]
          }
        },
        "overrides": []
      },
      "options": {
        "tooltip": { "mode": "single" },
        "legend": { "displayMode": "list", "placement": "bottom" }
      },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "postgres", "uid": "veille-postgres" },
          "rawSql": "SELECT ts AS time, score AS ks_prediction\nFROM drift_scores\nWHERE $__timeFilter(ts) AND metric_name = 'ks_prediction'\nORDER BY ts",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 7,
      "title": "Active Alerts",
      "type": "table",
      "gridPos": { "h": 8, "w": 24, "x": 0, "y": 24 },
      "datasource": { "type": "postgres", "uid": "veille-postgres" },
      "fieldConfig": { "defaults": {}, "overrides": [] },
      "options": { "footer": { "show": false } },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "postgres", "uid": "veille-postgres" },
          "rawSql": "SELECT\n  ts AS \"Time\",\n  alert_type AS \"Type\",\n  feature_name AS \"Feature\",\n  drift_score AS \"Score\",\n  threshold AS \"Threshold\"\nFROM alerts\nORDER BY ts DESC\nLIMIT 50",
          "rawQuery": true,
          "format": "table"
        }
      ]
    }
  ]
}
```

- [ ] **Step 3: Add `grafana-regression` to `docker-compose.yml`**

Insert immediately after the `grafana-vision` service block:

```yaml
grafana-regression:
  profiles: [regression]
  image: grafana/grafana:13.1.1
  ports:
    - 3000:3000
  environment:
    GF_AUTH_ANONYMOUS_ENABLED: true
    GF_AUTH_ANONYMOUS_ORG_ROLE: Viewer
    GF_AUTH_DISABLE_LOGIN_FORM: true
    POSTGRES_DB: ${POSTGRES_DB:-veille}
    POSTGRES_USER: ${POSTGRES_USER:-veille}
    POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-veille}
  volumes:
    - ./grafana/provisioning/datasources:/etc/grafana/provisioning/datasources
    - ./grafana/provisioning/dashboards-regression:/etc/grafana/provisioning/dashboards
  depends_on:
    - postgres
```

- [ ] **Step 4: Verify the regression profile provisions only its own dashboard**

```bash
cp .env.example .env
docker compose --profile regression up -d postgres grafana-regression
i=0; until curl -s -o /dev/null -w "%{http_code}" http://localhost:3000/api/health | grep -q 200; do i=$((i+1)); if [ $i -gt 20 ]; then echo TIMEOUT; break; fi; sleep 2; done
curl -s http://localhost:3000/api/search | python3 -m json.tool
docker compose --profile regression down -v
rm .env
```

Expected: the search results list only `veille-regression`, not `veille-main`/`veille-vision`.

- [ ] **Step 5: Commit**

```bash
git add grafana/provisioning/dashboards-regression/ docker-compose.yml
git commit -m "feat: add regression Grafana dashboard"
```

---

### Task 9: Regression traffic simulator

**Files:**

- Create: `scripts/simulate_regression_traffic.py`

**Interfaces:** None — standalone script, no other task depends on it.

**Depends on:** Task 7 (needs a running `app-regression` to point at for manual verification).

- [ ] **Step 1: Create the simulator**

Create `scripts/simulate_regression_traffic.py`, mirroring `scripts/simulate_traffic.py`'s structure:

```python
import argparse
import json
import time
import urllib.request
from urllib.parse import urlparse

import numpy as np
from sklearn.datasets import load_diabetes

FEATURE_NAMES = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]


def send_request(url: str, features: dict) -> float:
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Only http/https schemes are permitted, got: {url!r}")
    payload = json.dumps(features).encode()
    req = urllib.request.Request(
        f"{url}/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:  # nosec B310 — scheme validated above
        return json.loads(resp.read())["prediction"]


def build_features(phase: str, X: np.ndarray, rng: np.random.Generator) -> dict:
    row = X[rng.integers(len(X))].copy()

    if phase == "normal":
        row += rng.normal(0, 0.01, size=row.shape)
    else:
        bmi_idx = FEATURE_NAMES.index("bmi")
        bp_idx = FEATURE_NAMES.index("bp")
        row[bmi_idx] *= 3
        row[bp_idx] *= 3

    return dict(zip(FEATURE_NAMES, map(float, row), strict=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["normal", "shifted"], required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--delay", type=float, default=50, help="ms between requests")
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="run indefinitely at --rate req/s instead of stopping after --count",
    )
    parser.add_argument(
        "--rate", type=float, default=5.0, help="requests per second when --continuous"
    )
    args = parser.parse_args()

    diabetes = load_diabetes()
    X = diabetes.data
    rng = np.random.default_rng()

    if args.continuous:
        delay_seconds = 1 / args.rate if args.rate > 0 else 0
        i = 0
        try:
            while True:
                features = build_features(args.phase, X, rng)
                prediction = send_request(args.url, features)
                i += 1
                print(f"[{i}] prediction={prediction:.1f}", flush=True)
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
        except KeyboardInterrupt:
            print(f"\nStopped after {i} requests.")
        return

    for i in range(args.count):
        features = build_features(args.phase, X, rng)
        prediction = send_request(args.url, features)
        print(f"[{i + 1:>3}/{args.count}] prediction={prediction:.1f}", flush=True)
        if args.delay > 0:
            time.sleep(args.delay / 1000)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify it runs against a live stack**

```bash
cp .env.example .env
docker compose --profile regression up -d --build
i=0; until curl -s -m 2 http://localhost:8000/health | grep -q ok; do i=$((i+1)); if [ $i -gt 30 ]; then echo TIMEOUT; break; fi; sleep 2; done
.venv/bin/python scripts/simulate_regression_traffic.py --phase normal --count 10 --delay 0
.venv/bin/python scripts/simulate_regression_traffic.py --phase shifted --count 10 --delay 0
docker compose --profile regression down -v
rm .env
```

Expected: 10 `prediction=...` lines per phase, no errors.

- [ ] **Step 3: Commit**

```bash
git add scripts/simulate_regression_traffic.py
git commit -m "feat: add regression traffic simulator"
```

---

### Task 10: CI wiring, drift integration tests, end-to-end verification

**Files:**

- Modify: `.github/workflows/ci.yml`
- Create: `tests/test_regression_drift_integration.py`

**Interfaces:** None — test/CI additions only.

**Depends on:** Tasks 1-9 (exercises the whole adapter together).

- [ ] **Step 1: Add the regression model training step to CI's `test` job**

In `.github/workflows/ci.yml`, change:

```yaml
- name: Train model
  run: python model/train.py
```

to:

```yaml
- name: Train model
  run: python model/train.py

- name: Train regression model
  run: python model/train_regression.py
```

- [ ] **Step 2: Write the drift integration test**

Create `tests/test_regression_drift_integration.py`:

```python
"""Integration tests for check_drift() against a real, seeded Postgres DB —
no mocking of app.db/app.regression_db. Requires POSTGRES_DSN (set by CI's
postgres service; run `docker compose up -d postgres` locally with
POSTGRES_DSN exported to run these outside CI).
"""

import os

import pytest

import app.db as db
import app.regression_db as regression_db
from app import config
from drift import regression_detector

pytestmark = pytest.mark.skipif(
    not os.getenv("POSTGRES_DSN"),
    reason="requires POSTGRES_DSN (real Postgres) — set by CI, or run "
    "docker compose up -d postgres locally and export POSTGRES_DSN",
)


@pytest.fixture(scope="module", autouse=True)
def _pool():
    db.init_pool()


@pytest.fixture(autouse=True)
def _clean_state():
    regression_detector._alert_state.clear()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE regression_predictions, regression_reference_samples, alerts, drift_scores RESTART IDENTITY"
            )
    yield


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_MODEL", "diabetes")
    config._config = None
    yield
    config._config = None


def _seed_predictions(prediction: float, count: int, feature_scale: float = 1.0):
    for _ in range(count):
        regression_db.insert_regression_prediction(
            features={
                "age": 0.038 * feature_scale,
                "sex": 0.05 * feature_scale,
                "bmi": 0.062 * feature_scale,
                "bp": 0.022 * feature_scale,
                "s1": -0.044 * feature_scale,
                "s2": -0.035 * feature_scale,
                "s3": -0.043 * feature_scale,
                "s4": -0.003 * feature_scale,
                "s5": 0.02 * feature_scale,
                "s6": -0.018 * feature_scale,
            },
            prediction=prediction,
            uncertainty=5.0,
            latency_ms=4.0,
        )


def test_check_drift_writes_scores_and_alerts_for_real_breach():
    regression_db.seed_regression_reference_if_empty()
    _seed_predictions(
        prediction=900.0, count=regression_detector.DRIFT_WINDOW, feature_scale=3.0
    )

    regression_detector.check_drift()

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT metric_name, score FROM drift_scores ORDER BY metric_name"
            )
            scores = dict(cur.fetchall())
            cur.execute("SELECT alert_type, feature_name FROM alerts ORDER BY id")
            alerts = cur.fetchall()

    assert set(scores) == {
        "ks_prediction",
        "ks_age",
        "ks_sex",
        "ks_bmi",
        "ks_bp",
        "ks_s1",
        "ks_s2",
        "ks_s3",
        "ks_s4",
        "ks_s5",
        "ks_s6",
    }
    # target=900 is far outside the diabetes dataset's ~25-346 range -> guaranteed KS breach
    assert scores["ks_prediction"] > regression_detector.DRIFT_KS_THRESHOLD
    assert ("prediction_drift", None) in alerts


def test_check_drift_cooldown_refreshes_row_instead_of_duplicating():
    regression_db.seed_regression_reference_if_empty()
    _seed_predictions(
        prediction=900.0, count=regression_detector.DRIFT_WINDOW, feature_scale=3.0
    )

    regression_detector.check_drift()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM alerts")
            first_count = cur.fetchone()[0]

    regression_detector.check_drift()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM alerts")
            second_count = cur.fetchone()[0]

    assert first_count > 0
    assert second_count == first_count
```

- [ ] **Step 3: Run it against a real local Postgres**

```bash
docker compose up -d postgres
sleep 5
docker compose exec -T postgres psql -U veille -d veille < sql/init.sql
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_regression_drift_integration.py -v
```

Expected: 2 passed. If `ks_prediction`'s breach assertion fails in practice (real KS output can differ from the mocked-unit-test's), adjust `prediction=900.0`/`feature_scale=3.0` upward until it reliably breaches — this exact numeric-tuning step is what caught real bugs in the original tabular/vision drift reference code during their own implementation.

- [ ] **Step 4: Run the complete test suite (mirrors CI's exact `test` job environment)**

```bash
.venv/bin/python -m pytest tests/ -v --tb=short
```

Expected: all tests passing, including every `tests/test_regression_*.py` file and the pre-existing suite.

- [ ] **Step 5: Clean up**

```bash
docker compose down -v
unset POSTGRES_DSN
```

- [ ] **Step 6: Commit**

```bash
git add .github/workflows/ci.yml tests/test_regression_drift_integration.py
git commit -m "feat: wire regression model training into CI and add drift integration tests"
```

---

### Task 11: Update CLAUDE.md and README.md

**Files:**

- Modify: `CLAUDE.md`
- Modify: `README.md`

**Interfaces:** None — documentation only.

**Depends on:** Tasks 1-10 (documents what they built).

- [ ] **Step 1: Add a new roadmap entry to `CLAUDE.md`**

In `## Roadmap notes`, add a new bullet immediately after the `- ~~**Hardening pass**~~ ✅` bullet (before `- Both share a **task-type adapter** architecture...`):

```markdown
- ~~**Tabular regression adapter**~~ ✅ — Veille's third task-type
  adapter, per
  `docs/superpowers/specs/2026-08-09-tabular-regression-adapter-design.md`.
  A `RandomForestRegressor` on scikit-learn's built-in diabetes dataset
  (`models/diabetes/`), `task_type: tabular_regression`. Unlike the object
  detection adapter, needs no new inference dependency — still plain
  scikit-learn — so `app-regression`/`drift-regression` reuse the existing
  `Dockerfile`/`Dockerfile.drift` images via Compose `command:` overrides
  instead of new Dockerfiles, and reuse the same `ghcr.io/b-rine/veille(-drift):latest`
  tags rather than pushing new ones. Own tables
  (`regression_predictions`/`regression_reference_samples`, additive
  only), own response shape (`{prediction: float, uncertainty: float}` —
  `uncertainty` is the std-dev across the `RandomForestRegressor`'s
  individual tree predictions, a real ensemble-derived signal rather than
  a fabricated stand-in for classification's `predict_proba()`-based
  confidence), and different drift math: a KS test of recent predictions
  against the reference dataset's true target values (`ks_prediction`)
  replaces the classification adapter's chi-squared class-count check,
  which doesn't apply to a continuous target. Third Compose profile:
  `regression`. Own Grafana dashboard
  (`grafana-regression`/`dashboards-regression/`), mirroring the
  `grafana-tabular`/`grafana-vision` split.
```

- [ ] **Step 2: Remove the now-done item from `CLAUDE.md`'s "Next steps" section**

In `## Next steps — ideas to enhance or extend this project`, under **Platform generalization**, remove the bullet:

```markdown
- A third task-type adapter (e.g. text classification, or regression)
  would be the strongest remaining proof that the task-type adapter
  architecture actually generalizes, rather than happening to work for
  exactly the two cases built so far.
```

Leave the embeddings-based-drift bullet and the two **Infrastructure / deploy** bullets untouched.

- [ ] **Step 3: Update `README.md`'s intro and Architecture section**

Change the intro paragraph:

```markdown
Generalized via a **task-type adapter** architecture: any scikit-learn-style tabular classifier (starting with an example Iris `RandomForestClassifier`), and real-time object detection (YOLOv8n via `ultralytics`), each with its own request schema, DB tables, drift logic, and Grafana dashboard while sharing the same underlying Postgres/Grafana/drift-job infrastructure. Only one adapter runs at a time, selected via a Docker Compose profile. See the Roadmap below for what's next.
```

to:

```markdown
Generalized via a **task-type adapter** architecture: any scikit-learn-style tabular classifier (starting with an example Iris `RandomForestClassifier`), tabular regression (a `RandomForestRegressor` on the diabetes dataset), and real-time object detection (YOLOv8n via `ultralytics`) — each with its own request schema, DB tables, drift logic, and Grafana dashboard while sharing the same underlying Postgres/Grafana/drift-job infrastructure. Only one adapter runs at a time, selected via a Docker Compose profile. See the Roadmap below for what's next.
```

Change:

```markdown
Two adapters implement this pipeline today: **tabular classification** (any scikit-learn-style model) and **object detection** (YOLOv8n). They're mutually exclusive at deploy time — pick one via a Compose profile — but share the same Postgres tables (`alerts`/`drift_scores`), drift-job scheduling pattern, and Docker Compose setup. See [Object detection](#object-detection) below and `models/<name>/config.yaml` for how a model declares which adapter it uses.
```

to:

```markdown
Three adapters implement this pipeline today: **tabular classification** (any scikit-learn-style model), **tabular regression** (any scikit-learn-style regressor), and **object detection** (YOLOv8n). They're mutually exclusive at deploy time — pick one via a Compose profile — but share the same Postgres tables (`alerts`/`drift_scores`), drift-job scheduling pattern, and Docker Compose setup. See [Object detection](#object-detection)/[Regression](#regression) below and `models/<name>/config.yaml` for how a model declares which adapter it uses.
```

- [ ] **Step 4: Add a "Regression" subsection to `README.md`'s Usage section**

Add immediately after the "Object detection" subsection:

````markdown
### Regression

The regression adapter runs as a separate Compose profile:

```bash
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
````

- [ ] **Step 5: Update `README.md`'s Project Structure tree**

Add `app/regression_main.py`, `app/regression_model.py`, `app/regression_db.py`, `app/regression_schemas.py`, `drift/regression_detector.py`, `models/diabetes/`, `scripts/simulate_regression_traffic.py`, `model/train_regression.py` alongside the existing tabular/vision entries, following the tree's existing comment style (e.g. `# Regression FastAPI app — /predict, /health, /metrics`).

- [ ] **Step 6: Update `README.md`'s Configuration table**

In the `POSTGRES_DB`/`POSTGRES_USER`/`POSTGRES_PASSWORD` rows' "Service" column, replace `postgres, grafana(-tabular/-vision), app(-vision), drift(-vision)` with `postgres, grafana(-tabular/-vision/-regression), app(-vision/-regression), drift(-vision/-regression)`. Update the `ACTIVE_MODEL` row's default from `iris` / `yolov8n` to `iris` / `yolov8n` / `diabetes`.

- [ ] **Step 7: Update `README.md`'s Roadmap section**

Add to the "Done" list:

```markdown
- [x] Tabular regression adapter (third task-type adapter, proving the architecture generalizes)
```

Remove the now-completed bullet from "Next steps" (keep "Configure the Oracle VM deploy secrets" and "Embeddings-based drift detection...").

- [ ] **Step 8: Review the diff for coherence**

```bash
git diff CLAUDE.md README.md
```

Read through both diffs — no automated check beyond the Trunk pre-commit hook that runs on commit.

- [ ] **Step 9: Commit**

```bash
git add CLAUDE.md README.md
git commit -m "docs: record the tabular regression adapter in CLAUDE.md and README.md"
```
