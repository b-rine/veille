# Tabular Classification Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace Veille's Iris-only hardcoded prediction pipeline with a config-driven tabular classification adapter — any scikit-learn-style classifier over a configurable named feature set, wire-compatible with existing Iris clients.

**Architecture:** Each model is a self-contained package under `models/<name>/` (a serialized model + `config.yaml` declaring `task_type`, `feature_names`, `class_names`). An `ACTIVE_MODEL` env var selects which package loads. `app/config.py` is the shared config loader used by both the `app` and `drift` services. Feature values move from four named Postgres columns to a single `features JSONB` column so any feature count/names work; `drift_scores`/`alerts` (already metric-name-keyed) need no schema changes.

**Tech Stack:** FastAPI, Pydantic, scikit-learn, psycopg2 (with `psycopg2.extras.Json` for JSONB writes), PyYAML, pytest, Postgres 15, Grafana.

## Global Constraints

- Classification only — no regression support in this adapter (per spec).
- Feature storage is JSONB, not a numeric array column (per spec — arrays lose field names, unreadable without cross-referencing config).
- No data migration path — `sql/init.sql` is rewritten and applied against a fresh Postgres volume; existing rows in the old schema are not preserved (confirmed with user).
- `/predict`'s wire format (a flat JSON object of `{feature_name: value}`) must stay byte-identical for the Iris model — existing `curl` examples and `scripts/simulate_traffic.py` must keep working unmodified.
- `config.yaml` always declares `task_type`; this plan only implements the `tabular_classification` task type, but the field exists now so a second task type (object detection, separate plan) doesn't require reshaping this one.
- Every modified Python file must pass the existing pre-commit Trunk hook (ruff, black, bandit, etc.) — if a commit is auto-reformatted, that's expected, not a failure.

---

### Task 1: Model config loader

**Files:**

- Create: `app/config.py`
- Create: `models/iris/config.yaml`
- Modify: `requirements.txt`, `requirements-drift.txt` (add `PyYAML==6.0.2`)
- Test: `tests/test_config.py`

**Interfaces:**

- Produces: `app.config.ModelConfig` (attributes: `task_type: str`, `feature_names: list[str]`, `class_names: list[str]`), `app.config.get_config() -> ModelConfig` (cached), `app.config.load_config() -> ModelConfig` (uncached, raises `FileNotFoundError`/`ValueError`), `app.config.model_path() -> pathlib.Path`, module globals `app.config.MODELS_DIR: pathlib.Path` and `app.config.ACTIVE_MODEL: str` (both monkeypatchable in tests).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_config.py`:

```python
import textwrap

import pytest

from app import config


@pytest.fixture(autouse=True)
def _reset_cache():
    config._config = None
    yield
    config._config = None


def _write_config(tmp_path, name, content):
    model_dir = tmp_path / name
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text(textwrap.dedent(content))
    return model_dir


def test_load_config_valid(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "iris",
        """
        task_type: tabular_classification
        feature_names: [sepal_length, sepal_width, petal_length, petal_width]
        class_names: [setosa, versicolor, virginica]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "iris")

    result = config.load_config()

    assert result.task_type == "tabular_classification"
    assert result.feature_names == [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    assert result.class_names == ["setosa", "versicolor", "virginica"]


def test_load_config_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "does-not-exist")

    with pytest.raises(FileNotFoundError):
        config.load_config()


def test_load_config_unsupported_task_type(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "mystery",
        """
        task_type: object_detection
        feature_names: []
        class_names: []
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "mystery")

    with pytest.raises(ValueError, match="Unsupported task_type"):
        config.load_config()


def test_get_config_caches_result(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "iris",
        """
        task_type: tabular_classification
        feature_names: [sepal_length]
        class_names: [setosa]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "iris")

    first = config.get_config()
    (tmp_path / "iris" / "config.yaml").unlink()
    second = config.get_config()  # would raise FileNotFoundError if not cached

    assert first is second
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.config'` (or `ImportError`).

- [ ] **Step 3: Add PyYAML dependency**

In `requirements.txt`, after the `prometheus-client==0.25.0` line, add:

```text
PyYAML==6.0.2
```

In `requirements-drift.txt`, after the `apscheduler==3.10.4` line, add:

```text
PyYAML==6.0.2
```

Install it: `.venv/bin/pip install PyYAML==6.0.2`

- [ ] **Step 4: Write `app/config.py`**

```python
import os
import pathlib

import yaml

ACTIVE_MODEL = os.getenv("ACTIVE_MODEL", "iris")
MODELS_DIR = pathlib.Path(__file__).parent.parent / "models"

SUPPORTED_TASK_TYPES = {"tabular_classification"}


class ModelConfig:
    def __init__(
        self, task_type: str, feature_names: list[str], class_names: list[str]
    ):
        self.task_type = task_type
        self.feature_names = feature_names
        self.class_names = class_names


def model_dir() -> pathlib.Path:
    return MODELS_DIR / ACTIVE_MODEL


def model_path() -> pathlib.Path:
    return model_dir() / "model.pkl"


def load_config() -> ModelConfig:
    path = model_dir() / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Model config not found: {path}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    task_type = raw["task_type"]
    if task_type not in SUPPORTED_TASK_TYPES:
        raise ValueError(
            f"Unsupported task_type {task_type!r} for model {ACTIVE_MODEL!r}; "
            f"supported: {sorted(SUPPORTED_TASK_TYPES)}"
        )
    return ModelConfig(
        task_type=task_type,
        feature_names=raw["feature_names"],
        class_names=raw["class_names"],
    )


_config: ModelConfig | None = None


def get_config() -> ModelConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: 4 passed.

- [ ] **Step 6: Create the real Iris model config**

Create `models/iris/config.yaml`:

```yaml
task_type: tabular_classification
feature_names:
  - sepal_length
  - sepal_width
  - petal_length
  - petal_width
class_names:
  - setosa
  - versicolor
  - virginica
```

- [ ] **Step 7: Commit**

```bash
git add app/config.py tests/test_config.py models/iris/config.yaml requirements.txt requirements-drift.txt
git commit -m "feat: add model config loader for models/<name>/config.yaml"
```

---

### Task 2: Move model artifact path to `models/iris/model.pkl`

**Files:**

- Modify: `model/train.py`

**Interfaces:**

- Consumes: nothing new.
- Produces: `models/iris/model.pkl` on disk (used by Task 6's `app/model.py`).

Current `model/train.py`:

```python
import pathlib

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

MODEL_PATH = pathlib.Path(__file__).parent / "iris_rf.pkl"


def train():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    joblib.dump(clf, MODEL_PATH)
    print(f"Trained RandomForestClassifier — test accuracy: {accuracy:.3f}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
```

- [ ] **Step 1: Change `MODEL_PATH` and ensure the directory exists**

Replace the `MODEL_PATH` line and add a `mkdir` call in `train()`:

```python
import pathlib

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

MODEL_PATH = pathlib.Path(__file__).parent.parent / "models" / "iris" / "model.pkl"


def train():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    joblib.dump(clf, MODEL_PATH)
    print(f"Trained RandomForestClassifier — test accuracy: {accuracy:.3f}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
```

- [ ] **Step 2: Remove the stale artifact and retrain**

```bash
rm -f model/iris_rf.pkl
.venv/bin/python model/train.py
```

Expected output: `Model saved to /home/brian/projects/veille/models/iris/model.pkl`

- [ ] **Step 3: Verify the file exists at the new path**

```bash
ls -la models/iris/model.pkl
```

Expected: file exists, non-zero size.

- [ ] **Step 4: Commit**

```bash
git add model/train.py
git commit -m "feat: write trained model to models/iris/model.pkl"
```

(`models/iris/model.pkl` itself is gitignored via the existing `*.pkl` pattern — do not force-add it.)

---

### Task 3: Rewrite `sql/init.sql` for JSONB features

**Files:**

- Modify: `sql/init.sql`

**Interfaces:**

- Produces: `predictions(features JSONB, prediction INTEGER, prediction_label TEXT, confidence FLOAT, latency_ms FLOAT, ts, id)`, `reference_samples(features JSONB, label INTEGER, id)`. `alerts` and `drift_scores` are unchanged.

- [ ] **Step 1: Replace the file content**

```sql
CREATE TABLE IF NOT EXISTS predictions (
    id               SERIAL PRIMARY KEY,
    ts               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    features         JSONB NOT NULL,
    prediction       INTEGER NOT NULL,
    prediction_label TEXT NOT NULL,
    confidence       FLOAT NOT NULL,
    latency_ms       FLOAT NOT NULL
);

CREATE TABLE IF NOT EXISTS reference_samples (
    id       SERIAL PRIMARY KEY,
    features JSONB NOT NULL,
    label    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id          SERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    alert_type  TEXT NOT NULL,
    feature_name TEXT,
    drift_score FLOAT NOT NULL,
    threshold   FLOAT NOT NULL
);

-- One row per metric per drift-detector cycle (chi-squared p-value/stat,
-- KS statistic per feature), regardless of whether it breached a threshold.
-- Unlike `alerts`, this is written every cycle so dashboard panels can show
-- a continuous trend instead of only the moments an alert fired.
CREATE TABLE IF NOT EXISTS drift_scores (
    id          SERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metric_name TEXT NOT NULL,
    score       FLOAT NOT NULL
);
```

- [ ] **Step 2: Verify the DDL applies cleanly against a scratch Postgres**

```bash
docker run --rm -d --name veille-schema-check -e POSTGRES_DB=veille -e POSTGRES_USER=veille -e POSTGRES_PASSWORD=veille -v "$(pwd)/sql/init.sql:/docker-entrypoint-initdb.d/init.sql" postgres:15-alpine
sleep 5
docker exec veille-schema-check psql -U veille -c "\d predictions"
docker exec veille-schema-check psql -U veille -c "\d reference_samples"
```

Expected: `predictions` shows `features` as `jsonb`, `prediction_label` as `text`; `reference_samples` shows `features` as `jsonb`. No errors.

- [ ] **Step 3: Clean up the scratch container**

```bash
docker rm -f veille-schema-check
```

- [ ] **Step 4: Commit**

```bash
git add sql/init.sql
git commit -m "feat: switch predictions/reference_samples to JSONB features column"
```

---

### Task 4: `app/db.py` — JSONB read/write

**Files:**

- Modify: `app/db.py`
- Create: `tests/test_db_integration.py`

**Interfaces:**

- Consumes: `app.config.get_config()` (Task 1, only inside `seed_reference_if_empty`).
- Produces: `insert_prediction(features: dict, prediction: int, prediction_label: str, confidence: float, latency_ms: float)`, `fetch_recent_predictions(window: int) -> list[dict]` (each dict has the feature names as keys, plus a `"prediction"` key — same flattened shape as before), `fetch_reference_samples() -> list[dict]` (feature names as keys). `insert_alert`, `touch_alert`, `insert_drift_scores`, `prune_drift_scores`, `init_pool`, `get_conn` are unchanged signatures.

- [ ] **Step 1: Write the failing integration test**

Create `tests/test_db_integration.py`:

```python
"""Integration tests for app/db.py's JSONB features round-trip — no
mocking. Requires POSTGRES_DSN (set by CI's postgres service; run
`docker compose up -d postgres` locally with POSTGRES_DSN exported to
run these outside CI).
"""

import os

import pytest

import app.db as db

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
                "TRUNCATE predictions, reference_samples, alerts, drift_scores RESTART IDENTITY"
            )
    yield


def test_insert_and_fetch_prediction_roundtrips_features_dict():
    features = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    db.insert_prediction(
        features=features,
        prediction=0,
        prediction_label="setosa",
        confidence=0.97,
        latency_ms=4.2,
    )

    rows = db.fetch_recent_predictions(window=10)

    assert len(rows) == 1
    row = rows[0]
    assert row["prediction"] == 0
    assert row["sepal_length"] == 5.1
    assert row["sepal_width"] == 3.5
    assert row["petal_length"] == 1.4
    assert row["petal_width"] == 0.2


def test_seed_reference_if_empty_writes_flattened_features():
    db.seed_reference_if_empty()

    rows = db.fetch_reference_samples()

    assert len(rows) == 150  # Iris dataset size
    assert set(rows[0].keys()) == {
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    }


def test_seed_reference_if_empty_is_idempotent():
    db.seed_reference_if_empty()
    db.seed_reference_if_empty()

    rows = db.fetch_reference_samples()

    assert len(rows) == 150
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
docker compose up -d postgres
sleep 5
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_db_integration.py -v
```

Expected: FAIL with `TypeError: insert_prediction() got an unexpected keyword argument 'features'` (old signature takes `sepal_length`, `sepal_width`, etc.).

- [ ] **Step 3: Rewrite `app/db.py`**

```python
import os
import time
from contextlib import contextmanager

import psycopg2
import psycopg2.pool
from psycopg2.extras import Json

_pool = None


def init_pool(retries: int = 10, delay: float = 1.5):
    global _pool
    dsn = os.getenv("POSTGRES_DSN")
    if not dsn:
        return
    for attempt in range(1, retries + 1):
        try:
            _pool = psycopg2.pool.ThreadedConnectionPool(minconn=1, maxconn=5, dsn=dsn)
            print("Connected to Postgres")
            return
        except psycopg2.OperationalError:
            if attempt == retries:
                raise
            print(
                f"Postgres not ready (attempt {attempt}/{retries}), retrying in {delay}s..."
            )
            time.sleep(delay)


@contextmanager
def get_conn():
    if _pool is None:
        yield None
        return
    conn = _pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        _pool.putconn(conn)


def insert_prediction(
    features: dict,
    prediction: int,
    prediction_label: str,
    confidence: float,
    latency_ms: float,
):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO predictions
                   (features, prediction, prediction_label, confidence, latency_ms)
                   VALUES (%s, %s, %s, %s, %s)""",
                (Json(features), prediction, prediction_label, confidence, latency_ms),
            )


def fetch_recent_predictions(window: int) -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                "SELECT features, prediction FROM predictions ORDER BY ts DESC LIMIT %s",
                (window,),
            )
            rows = []
            for features, prediction in cur.fetchall():
                row = dict(features)
                row["prediction"] = prediction
                rows.append(row)
            return rows


def fetch_reference_samples() -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT features FROM reference_samples")
            return [dict(features) for (features,) in cur.fetchall()]


def insert_alert(
    alert_type: str, feature_name: str | None, drift_score: float, threshold: float
) -> int | None:
    with get_conn() as conn:
        if conn is None:
            return None
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO alerts (alert_type, feature_name, drift_score, threshold)
                   VALUES (%s, %s, %s, %s) RETURNING id""",
                (alert_type, feature_name, drift_score, threshold),
            )
            return cur.fetchone()[0]


def touch_alert(alert_id: int, drift_score: float):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE alerts SET ts = NOW(), drift_score = %s WHERE id = %s",
                (drift_score, alert_id),
            )


def insert_drift_scores(scores: dict[str, float]):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO drift_scores (metric_name, score) VALUES (%s, %s)",
                list(scores.items()),
            )


def prune_drift_scores(retention_days: int):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM drift_scores WHERE ts < NOW() - (%s * INTERVAL '1 day')",
                (retention_days,),
            )


def seed_reference_if_empty():
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM reference_samples")
            if cur.fetchone()[0] > 0:
                return
            from sklearn.datasets import load_iris

            from app.config import get_config

            iris = load_iris()
            feature_names = get_config().feature_names
            rows = [
                (
                    Json(dict(zip(feature_names, map(float, row), strict=False))),
                    int(label),
                )
                for row, label in zip(iris.data, iris.target, strict=False)
            ]
            cur.executemany(
                "INSERT INTO reference_samples (features, label) VALUES (%s, %s)",
                rows,
            )
            print(f"Seeded {len(iris.data)} Iris reference samples")
```

- [ ] **Step 4: Apply the new schema and run the tests**

```bash
docker compose down -v
docker compose up -d postgres
sleep 5
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_db_integration.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Clean up and commit**

```bash
docker compose down -v
unset POSTGRES_DSN
git add app/db.py tests/test_db_integration.py
git commit -m "feat: store prediction/reference features as JSONB"
```

---

### Task 5: `app/schemas.py` — generic feature validation

**Files:**

- Modify: `app/schemas.py`
- Modify: `tests/test_schemas.py`

**Interfaces:**

- Produces: `PredictResponse` (unchanged: `prediction: int`, `class_name: str`, `confidence: float`), `validate_features(features: dict, feature_names: list[str]) -> None` (raises `ValueError` on missing/extra keys).
- Removes: `PredictRequest` class (no longer exists — request body is a plain `dict[str, float]` validated by `validate_features`, wired up in Task 7).

- [ ] **Step 1: Write the failing tests**

Replace `tests/test_schemas.py` entirely:

```python
import pytest

from app.schemas import PredictResponse, validate_features


def test_validate_features_accepts_exact_match():
    validate_features(
        {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
        ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )  # does not raise


def test_validate_features_rejects_missing_feature():
    with pytest.raises(ValueError, match="missing"):
        validate_features(
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4},
            ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        )


def test_validate_features_rejects_unexpected_feature():
    with pytest.raises(ValueError, match="unexpected"):
        validate_features(
            {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
                "extra_field": 1.0,
            },
            ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        )


def test_validate_features_rejects_empty_dict():
    with pytest.raises(ValueError, match="missing"):
        validate_features({}, ["sepal_length"])


def test_response_fields():
    resp = PredictResponse(prediction=0, class_name="setosa", confidence=1.0)
    assert isinstance(resp.prediction, int)
    assert isinstance(resp.class_name, str)
    assert isinstance(resp.confidence, float)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_schemas.py -v`
Expected: FAIL with `ImportError: cannot import name 'validate_features' from 'app.schemas'`.

- [ ] **Step 3: Rewrite `app/schemas.py`**

```python
from pydantic import BaseModel


class PredictResponse(BaseModel):
    prediction: int
    class_name: str
    confidence: float


def validate_features(features: dict, feature_names: list[str]) -> None:
    provided = set(features.keys())
    expected = set(feature_names)
    missing = expected - provided
    extra = provided - expected
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing: {sorted(missing)}")
        if extra:
            parts.append(f"unexpected: {sorted(extra)}")
        raise ValueError(
            f"Feature mismatch ({', '.join(parts)}); expected: {sorted(feature_names)}"
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_schemas.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add app/schemas.py tests/test_schemas.py
git commit -m "feat: replace PredictRequest with generic feature validation"
```

---

### Task 6: `app/model.py` — config-driven inference

**Files:**

- Modify: `app/model.py`
- Modify: `tests/test_model.py`

**Interfaces:**

- Consumes: `app.config.get_config()`, `app.config.model_path()` (Task 1); `app.schemas.PredictResponse` (Task 5).
- Produces: `predict(features: dict[str, float]) -> PredictResponse`.

**Depends on:** Task 2 (`models/iris/model.pkl` must exist on disk).

- [ ] **Step 1: Write the failing tests**

Replace `tests/test_model.py` entirely:

```python
from app import model as model_service
from app.config import get_config
from app.schemas import PredictResponse

SETOSA_SAMPLE = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


def test_predict_returns_response():
    result = model_service.predict(SETOSA_SAMPLE)
    assert isinstance(result, PredictResponse)


def test_prediction_in_valid_range():
    result = model_service.predict(SETOSA_SAMPLE)
    assert result.prediction in {0, 1, 2}


def test_confidence_in_valid_range():
    result = model_service.predict(SETOSA_SAMPLE)
    assert 0.0 < result.confidence <= 1.0


def test_class_name_matches_prediction():
    result = model_service.predict(SETOSA_SAMPLE)
    assert result.class_name == get_config().class_names[result.prediction]


def test_known_setosa_sample():
    result = model_service.predict(SETOSA_SAMPLE)
    assert result.prediction == 0
    assert result.class_name == "setosa"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_model.py -v`
Expected: FAIL — `model_service.predict(SETOSA_SAMPLE)` currently expects a `PredictRequest` object with attribute access (`req.sepal_length`), not a dict, so this raises `TypeError` (dict has no attribute `sepal_length`, since the old code does `req.sepal_length`).

- [ ] **Step 3: Rewrite `app/model.py`**

```python
import joblib
import numpy as np

from app.config import get_config, model_path
from app.schemas import PredictResponse

_clf = None


def _load():
    global _clf
    if _clf is None:
        _clf = joblib.load(model_path())
    return _clf


def predict(features: dict[str, float]) -> PredictResponse:
    config = get_config()
    clf = _load()
    vector = np.array([[features[name] for name in config.feature_names]])
    prediction = int(clf.predict(vector)[0])
    confidence = float(clf.predict_proba(vector)[0][prediction])
    return PredictResponse(
        prediction=prediction,
        class_name=config.class_names[prediction],
        confidence=round(confidence, 4),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_model.py -v`
Expected: 5 passed. (Requires `models/iris/model.pkl` to exist — from Task 2.)

- [ ] **Step 5: Commit**

```bash
git add app/model.py tests/test_model.py
git commit -m "feat: make model.py's predict() config-driven"
```

---

### Task 7: `app/main.py` — generic `/predict` endpoint

**Files:**

- Modify: `app/main.py`
- Modify: `tests/test_api.py`

**Interfaces:**

- Consumes: `app.config.get_config()` (Task 1), `app.schemas.validate_features`/`PredictResponse` (Task 5), `app.model.predict` (Task 6), `app.db.insert_prediction` (Task 4).
- Produces: `POST /predict` accepting a flat `dict[str, float]` JSON body, returning `PredictResponse`. `GET /health`, `GET /metrics` unchanged.

**Depends on:** Tasks 4, 5, 6.

- [ ] **Step 1: Write the failing/changed tests**

Replace `tests/test_api.py` entirely:

```python
def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_valid(client, iris_sample):
    resp = client.post("/predict", json=iris_sample)
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert "class_name" in body
    assert "confidence" in body


def test_predict_prediction_range(client, iris_sample):
    body = client.post("/predict", json=iris_sample).json()
    assert body["prediction"] in {0, 1, 2}


def test_predict_confidence_range(client, iris_sample):
    body = client.post("/predict", json=iris_sample).json()
    assert 0.0 < body["confidence"] <= 1.0


def test_predict_missing_field_rejected(client, iris_sample):
    del iris_sample["petal_length"]
    resp = client.post("/predict", json=iris_sample)
    assert resp.status_code == 422


def test_predict_extra_feature_rejected(client, iris_sample):
    iris_sample["bonus_feature"] = 1.0
    resp = client.post("/predict", json=iris_sample)
    assert resp.status_code == 422


def test_metrics_exposes_prediction_counters(client, iris_sample):
    client.post("/predict", json=iris_sample)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "predict_requests_total" in resp.text
    assert "predict_latency_seconds" in resp.text
```

Note: `test_predict_zero_field_rejected` and `test_predict_negative_field_rejected` are deliberately removed — the Iris-specific `gt=0` positivity constraint no longer exists (dropped per spec; positivity isn't a universal property of arbitrary features). `tests/conftest.py`'s `iris_sample` fixture needs no change — it's already a plain dict matching the wire format.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_api.py -v`
Expected: FAIL — the old endpoint still expects a `PredictRequest` object, so `test_predict_extra_feature_rejected` gets a 422 from FastAPI's own strict Pydantic validation (coincidentally passes) but `test_predict_valid`/`test_predict_prediction_range`/etc. either error with 500 (old `db.insert_prediction` call signature no longer matches Task 4's rewrite) or fail outright depending on exact old code path. Confirm at least one test fails before proceeding.

- [ ] **Step 3: Rewrite `app/main.py`**

```python
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

import app.db as db
import app.model as model_service
from app.config import get_config
from app.schemas import PredictResponse, validate_features

PREDICT_REQUESTS = Counter(
    "predict_requests_total", "Total prediction requests", ["class_name"]
)
PREDICT_LATENCY = Histogram(
    "predict_latency_seconds", "Prediction request latency in seconds"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_pool()
    db.seed_reference_if_empty()
    yield


app = FastAPI(
    title="Veille",
    description="ML Observability Platform — prediction API",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(features: dict[str, float]):
    config = get_config()
    try:
        validate_features(features, config.feature_names)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    t0 = time.perf_counter()
    result = model_service.predict(features)
    latency_s = time.perf_counter() - t0
    latency_ms = round(latency_s * 1000, 3)
    db.insert_prediction(
        features=features,
        prediction=result.prediction,
        prediction_label=result.class_name,
        confidence=result.confidence,
        latency_ms=latency_ms,
    )
    PREDICT_REQUESTS.labels(class_name=result.class_name).inc()
    PREDICT_LATENCY.observe(latency_s)
    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_api.py -v`
Expected: 7 passed. (No `POSTGRES_DSN` needed — `app/db.py` no-ops without it, per existing behavior.)

- [ ] **Step 5: Commit**

```bash
git add app/main.py tests/test_api.py
git commit -m "feat: generalize /predict endpoint to a validated feature dict"
```

---

### Task 8: `drift/detector.py` — config-driven features/classes

**Files:**

- Modify: `drift/detector.py`
- Modify: `tests/test_drift.py`

**Interfaces:**

- Consumes: `app.config.get_config()` (Task 1).
- Produces: `check_drift()` (unchanged signature), `_fire_alert`, `_alert_state`, `ALERT_COOLDOWN_SECONDS`, `DRIFT_SCORES_RETENTION_DAYS`, `DRIFT_WINDOW`, `DRIFT_KS_THRESHOLD`, `DRIFT_CHI_PVALUE` (all unchanged). **Removes** the module-level `FEATURES` constant — callers (tests) must get feature names from `app.config.get_config().feature_names` instead.

**Depends on:** Task 1, Task 4.

- [ ] **Step 1: Update the test file's FEATURES source**

In `tests/test_drift.py`, replace the import block at the top:

```python
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.datasets import load_iris

from app.config import get_config
from drift import detector
from drift.detector import check_drift

FEATURES = get_config().feature_names

_iris = load_iris()
_REFERENCE = [dict(zip(FEATURES, map(float, row), strict=False)) for row in _iris.data]
```

Everything below this block (the `_reset_alert_cooldown` fixture, `_make_recent`, `_patched`, and all `test_*` functions) stays exactly as-is — they reference the module-level `FEATURES` name defined above, not `drift.detector.FEATURES`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_drift.py -v`
Expected: FAIL with `ImportError: cannot import name 'FEATURES' from 'drift.detector'` (this import is removed in this step; it still exists in `drift/detector.py` until Step 3).

- [ ] **Step 3: Rewrite `drift/detector.py`**

```python
import json
import os
import time

import numpy as np
from apscheduler.schedulers.blocking import BlockingScheduler
from scipy.stats import chisquare, ks_2samp

from app.config import get_config
from app.db import (
    fetch_recent_predictions,
    fetch_reference_samples,
    init_pool,
    insert_alert,
    insert_drift_scores,
    prune_drift_scores,
    touch_alert,
)

DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", 100))
DRIFT_INTERVAL_SECONDS = int(os.getenv("DRIFT_INTERVAL_SECONDS", 300))
DRIFT_KS_THRESHOLD = float(os.getenv("DRIFT_KS_THRESHOLD", 0.3))
DRIFT_CHI_PVALUE = float(os.getenv("DRIFT_CHI_PVALUE", 0.05))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", 1800))
DRIFT_SCORES_RETENTION_DAYS = int(os.getenv("DRIFT_SCORES_RETENTION_DAYS", 30))

# Tracks the current alert "episode" per (alert_type, feature_name): when it
# last fired and which alerts row represents it. A persistent drift
# condition refreshes that row's timestamp instead of inserting a new row
# every cycle, but a new episode (first time, or after the cooldown expires)
# gets a fresh row.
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
    recent = fetch_recent_predictions(DRIFT_WINDOW)
    if not recent:
        print(json.dumps({"event": "skip", "reason": "no predictions yet"}), flush=True)
        return

    reference = fetch_reference_samples()
    config = get_config()
    features = config.feature_names
    num_classes = len(config.class_names)

    scores = {}
    alerts_fired = []

    # --- prediction distribution drift (chi-squared) ---
    counts = np.zeros(num_classes)
    for row in recent:
        counts[row["prediction"]] += 1
    expected = np.full(num_classes, len(recent) / num_classes)
    chi_stat, p_value = chisquare(counts, f_exp=expected)
    scores["prediction_chi_pvalue"] = round(float(p_value), 6)
    scores["prediction_chi_stat"] = round(float(chi_stat), 6)
    if p_value < DRIFT_CHI_PVALUE:
        _fire_alert("prediction_drift", None, float(chi_stat), DRIFT_CHI_PVALUE)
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
    init_pool()
    print(
        json.dumps(
            {
                "event": "startup",
                "interval_seconds": DRIFT_INTERVAL_SECONDS,
                "ks_threshold": DRIFT_KS_THRESHOLD,
                "chi_pvalue": DRIFT_CHI_PVALUE,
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

Run: `.venv/bin/python -m pytest tests/test_drift.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add drift/detector.py tests/test_drift.py
git commit -m "feat: source drift detector's features/class count from model config"
```

---

### Task 9: `tests/test_drift_integration.py` — new insert_prediction signature

**Files:**

- Modify: `tests/test_drift_integration.py`

**Depends on:** Task 4, Task 8.

- [ ] **Step 1: Update `_seed_predictions`**

Replace the `_seed_predictions` function (leave everything else in the file — imports, fixtures, both test functions — unchanged):

```python
def _seed_predictions(prediction: int, count: int, feature_scale: float = 1.0):
    from app.config import get_config

    label = get_config().class_names[prediction]
    for _ in range(count):
        db.insert_prediction(
            features={
                "sepal_length": 5.1 * feature_scale,
                "sepal_width": 3.5 * feature_scale,
                "petal_length": 1.4 * feature_scale,
                "petal_width": 0.2 * feature_scale,
            },
            prediction=prediction,
            prediction_label=label,
            confidence=0.9,
            latency_ms=5.0,
        )
```

- [ ] **Step 2: Run the integration tests against real Postgres**

```bash
docker compose up -d postgres
sleep 5
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_drift_integration.py -v
```

Expected: 2 passed.

- [ ] **Step 3: Run the full test suite to confirm no regressions**

```bash
.venv/bin/python -m pytest tests/ -v
```

Expected: all pass (unit tests) or pass/skip appropriately (integration tests, since `POSTGRES_DSN` is still set from Step 2).

- [ ] **Step 4: Clean up and commit**

```bash
docker compose down -v
unset POSTGRES_DSN
git add tests/test_drift_integration.py
git commit -m "test: update drift integration test for new insert_prediction signature"
```

---

### Task 10: Docker images and dependencies

**Files:**

- Modify: `Dockerfile`
- Modify: `Dockerfile.drift`

**Depends on:** Task 1 (needs `app/config.py` to exist), Task 2 (needs `models/iris/` to exist).

- [ ] **Step 1: Update `Dockerfile`**

Replace the `COPY` lines (train.py isn't needed at runtime, and `models/` now holds what `model/` used to):

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY models/ ./models/

RUN adduser --disabled-password --gecos '' appuser
USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 2: Update `Dockerfile.drift`**

Add `app/config.py` (needed for `get_config()`) and `models/` (needed for `config.yaml`, at minimum — `model.pkl` comes along too, which is fine, it's small):

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements-drift.txt .
RUN pip install --no-cache-dir -r requirements-drift.txt

COPY app/__init__.py ./app/__init__.py
COPY app/db.py ./app/db.py
COPY app/config.py ./app/config.py
COPY models/ ./models/
COPY drift/ ./drift/

RUN adduser --disabled-password --gecos '' appuser
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD pidof python || exit 1

CMD ["python", "-m", "drift.detector"]
```

- [ ] **Step 3: Build both images and verify config loads inside each**

```bash
docker compose build app drift
docker run --rm veille-app python -c "from app.config import get_config; c = get_config(); print(c.task_type, c.feature_names, c.class_names)"
docker run --rm veille-drift python -c "from app.config import get_config; c = get_config(); print(c.task_type, c.feature_names, c.class_names)"
```

Expected: both print `tabular_classification ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'] ['setosa', 'versicolor', 'virginica']` with no errors.

- [ ] **Step 4: Commit**

```bash
git add Dockerfile Dockerfile.drift
git commit -m "feat: update Docker images for the models/ package layout"
```

---

### Task 11: Grafana dashboard — generalize the two pivoted panels

**Files:**

- Modify: `grafana/provisioning/dashboards/veille.json`

**Depends on:** Task 3 (new `predictions.prediction_label` column), Task 8 (drift detector still writes `ks_<feature>` metric names).

This task has one open risk carried over from the design spec: whether Grafana's Postgres data source auto-splits a "long format" query (`time`, a label column, a value column) into multiple series the way the wide-column `CASE WHEN` pivots did. Step 3 verifies this empirically; Step 4 gives the exact fallback if it doesn't work as expected.

- [ ] **Step 1: Change the "Prediction Class Distribution" panel's query**

Find the panel with `"id": 3, "title": "Prediction Class Distribution"`. Replace its `rawSql` value:

```sql
SELECT date_trunc('minute', ts) AS time, prediction_label, COUNT(*) AS count\nFROM predictions\nWHERE $__timeFilter(ts)\nGROUP BY 1, 2\nORDER BY 1
```

(Keep `"format": "time_series"` and `"rawQuery": true` as they are. Do not change `gridPos`, `fieldConfig`, or `options` for this panel.)

- [ ] **Step 2: Change the "Feature Drift Scores (KS statistic)" panel's query**

Find the panel with `"id": 4, "title": "Feature Drift Scores (KS statistic)"`. Replace its `rawSql` value:

```sql
SELECT ts AS time, metric_name, score\nFROM drift_scores\nWHERE $__timeFilter(ts) AND metric_name LIKE 'ks_%'\nORDER BY ts
```

(Same note as Step 1 — only the `rawSql` string changes.)

- [ ] **Step 3: Validate the JSON and verify live**

```bash
python3 -c "import json; json.load(open('grafana/provisioning/dashboards/veille.json')); print('valid json')"

docker compose up -d postgres
sleep 5
docker compose run --rm -d -p 3010:3000 --name veille-grafana-check grafana
sleep 3
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'

.venv/bin/python -c "
import app.db as db
db.init_pool()
db.insert_prediction(features={'sepal_length': 5.1, 'sepal_width': 3.5, 'petal_length': 1.4, 'petal_width': 0.2}, prediction=0, prediction_label='setosa', confidence=0.9, latency_ms=1.0)
db.insert_prediction(features={'sepal_length': 6.0, 'sepal_width': 2.9, 'petal_length': 4.5, 'petal_width': 1.5}, prediction=1, prediction_label='versicolor', confidence=0.8, latency_ms=1.0)
db.insert_drift_scores({'ks_sepal_length': 0.1, 'ks_petal_length': 0.4})
"

until curl -s -o /dev/null -w "%{http_code}" http://localhost:3010/api/health | grep -q 200; do sleep 2; done

python3 <<'PYEOF'
import json
import urllib.request


def query(raw_sql):
    body = json.dumps(
        {
            "queries": [
                {
                    "refId": "A",
                    "datasource": {"type": "postgres", "uid": "veille-postgres"},
                    "rawSql": raw_sql,
                    "format": "time_series",
                    "rawQuery": True,
                }
            ],
            "from": "now-1h",
            "to": "now",
        }
    ).encode()
    req = urllib.request.Request(
        "http://localhost:3010/api/ds/query",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
    frame_count = len(result["results"]["A"]["frames"])
    print(f"{frame_count} frame(s)")
    print(json.dumps(result, indent=2))
    return frame_count


class_frames = query(
    "SELECT date_trunc('minute', ts) AS time, prediction_label, COUNT(*) AS count "
    "FROM predictions GROUP BY 1, 2 ORDER BY 1"
)
ks_frames = query(
    "SELECT ts AS time, metric_name, score FROM drift_scores ORDER BY ts"
)
assert class_frames > 1, "expected multiple series (one per prediction_label)"
assert ks_frames > 1, "expected multiple series (one per metric_name)"
print("PASS: Grafana auto-split long-format results into multiple series")
PYEOF
```

Expected: script prints `PASS: Grafana auto-split long-format results into multiple series` and exits 0. If either `assert` fails (only 1 frame came back instead of >1), the auto-split assumption is wrong — proceed to Step 4.

- [ ] **Step 4: If Step 3's verification failed, apply this fallback instead**

Revert the two `rawSql` changes from Steps 1-2 back to the original wide-format pivots (`SUM(CASE WHEN prediction_label = 'setosa' THEN 1 ELSE 0 END) AS setosa`-style, listing each of the _current_ Iris config's known classes/features by name). This sacrifices per-model dashboard genericity for these two panels — document that explicitly as a known limitation in `CLAUDE.md`'s roadmap notes (a per-model dashboard, or Grafana template variables, would be the follow-up fix, out of scope for this plan).

- [ ] **Step 5: Clean up verification containers**

```bash
docker rm -f veille-grafana-check
docker compose down -v
unset POSTGRES_DSN
```

- [ ] **Step 6: Commit**

```bash
git add grafana/provisioning/dashboards/veille.json
git commit -m "feat: generalize class-distribution and KS-drift Grafana panels"
```

(If Step 4's fallback was needed, adjust the commit message to say so and include the `CLAUDE.md` note in the same commit.)

---

### Task 12: End-to-end verification and docs

**Files:**

- Modify: `CLAUDE.md`
- Modify: `README.md`

**Depends on:** All previous tasks.

- [ ] **Step 1: Full test suite, clean**

```bash
docker compose up -d postgres
sleep 5
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/ -v
```

Expected: all tests pass (none skipped, since `POSTGRES_DSN` is set).

- [ ] **Step 2: Full stack smoke test**

```bash
docker compose down -v
unset POSTGRES_DSN
docker compose up --build -d
sleep 10
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Expected: `{"prediction":0,"class_name":"setosa","confidence":...}` — same response shape as before this plan started.

- [ ] **Step 3: Confirm drift detector runs without error against the new schema**

```bash
docker compose logs drift --tail 20
```

Expected: no tracebacks; either a `"skip"` event (if fewer than `DRIFT_WINDOW` predictions exist yet) or a `"drift_check"` event with populated `scores`.

- [ ] **Step 4: Clean up**

```bash
docker compose down -v
```

- [ ] **Step 5: Update `CLAUDE.md`**

In the "Current initiative — generalizable platform" block at the top of "## Roadmap notes", change the tabular bullet from a plain description to a struck-through done marker, following this project's existing convention (see the `~~**Pin the Grafana image tag**~~ ✅` style further down the same file):

```markdown
- ~~**Tabular classification adapter**~~ ✅ — generalized `PredictRequest`/DB
  schema/drift detector/Grafana panels away from Iris-only hardcoding.
  `models/<name>/config.yaml` (`task_type`, `feature_names`, `class_names`)
  is now the source of truth; `ACTIVE_MODEL` env var selects the package.
  `predictions`/`reference_samples` use a `features JSONB` column instead of
  named float columns. Design:
  `docs/superpowers/specs/2026-08-02-generalizable-platform-and-tabular-adapter-design.md`.
```

- [ ] **Step 6: Update `README.md`**

In the "## Roadmap" section, move the tabular line from "In progress" to "Done":

```markdown
- [x] Tabular classification adapter (any scikit-learn-style model, configurable feature set, not just Iris)
```

- [ ] **Step 7: Commit**

```bash
git add CLAUDE.md README.md
git commit -m "docs: mark tabular classification adapter done"
```
