# Object Detection Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second, independent adapter to Veille — real-time object detection via a pretrained YOLOv8n model — proving the platform generalizes beyond tabular classification, sharing only low-level infrastructure (Postgres, `alerts`/`drift_scores`, the drift-job pattern) with the tabular adapter.

**Architecture:** A separate FastAPI app (`app/vision_main.py`), separate Docker image (`Dockerfile.vision`), and separate drift script (`drift/vision_detector.py`) run under a Docker Compose `vision` profile, mutually exclusive with the tabular adapter's `tabular` profile. Detection results land in new `detection_requests`/`detections` tables (one-to-many); drift is computed on output-level aggregates (detection count, confidence, detected-class mix) using the same `scipy.stats` primitives the tabular adapter already uses, writing to the same `alerts`/`drift_scores` tables.

**Tech Stack:** FastAPI, `ultralytics` (YOLOv8n, depends on `torch`), psycopg2, scipy, Postgres 15, Grafana, Docker Compose profiles.

## Global Constraints

- No embedding-based drift — output-level aggregate statistics only (per spec: embeddings are a materially bigger lift, out of scope).
- No image persistence — only detection results are logged to Postgres (per spec).
- `alerts`/`drift_scores` tables, `insert_alert`/`touch_alert`/`insert_drift_scores`/`prune_drift_scores` in `app/db.py` are reused unmodified — do not change their signatures.
- This plan assumes `app/config.py` may or may not already exist (the tabular adapter plan creates it first if executed first, per the user's stated intent, but this plan is order-independent). Task 1 gives the complete, correct file content either way.
- Reference distribution is computed by running the detector once against the two sample images bundled with the `ultralytics` package itself (`bus.jpg`, `zidane.jpg`, via `from ultralytics import ASSETS`) — no new files to source, license, or bundle in this repo, and no network dependency beyond `pip install ultralytics` itself.
- Unit tests must not require `ultralytics`/`torch` to be installed — only the one real-inference test in Task 10 does, and it's explicitly skipped when `ultralytics` isn't present.
- Every modified Python file must pass the existing pre-commit Trunk hook.
- Resolves the spec's open CI question: `.github/workflows/ci.yml` is **not** modified by this plan. `ultralytics`/`torch` are only imported lazily inside `_load()` (Task 2) and `seed_reference_detections_if_empty()` (Task 4) — never at module import time — so every new test file except `tests/test_vision_real_inference.py` runs in CI's existing `test` job with no new dependencies, and that one file self-skips via `importlib.util.find_spec("ultralytics") is None` rather than needing a CI change to exclude it.

---

### Task 1: Extend the model config loader for `object_detection`

**Files:**

- Create or modify: `app/config.py` (full replacement content given below — correct whether or not the tabular adapter created a version of this file first)
- Create or modify: `tests/test_config.py` (full replacement content — merges tabular's config tests with new object-detection ones)
- Create: `models/yolov8n/config.yaml`

**Interfaces:**

- Produces: `app.config.ModelConfig` now has an additional optional attribute `model_file: str | None` (used by object detection, unused/`None` for tabular). `SUPPORTED_TASK_TYPES` now includes `"object_detection"`. `get_config()`/`load_config()`/`model_dir()`/`model_path()`/`ACTIVE_MODEL`/`MODELS_DIR` unchanged in signature.

- [ ] **Step 1: Write the full test file**

Replace `tests/test_config.py` entirely with:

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


def test_load_config_valid_tabular(tmp_path, monkeypatch):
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
    assert result.model_file is None


def test_load_config_valid_object_detection(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "yolov8n",
        """
        task_type: object_detection
        model_file: yolov8n.pt
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "yolov8n")

    result = config.load_config()

    assert result.task_type == "object_detection"
    assert result.model_file == "yolov8n.pt"
    assert result.feature_names is None
    assert result.class_names is None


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
        task_type: some_future_task_type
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
    second = config.get_config()

    assert first is second
```

- [ ] **Step 2: Run tests to verify the new one fails**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: `test_load_config_valid_object_detection` FAILs — either `ModuleNotFoundError` (if `app/config.py` doesn't exist yet) or `AttributeError`/`TypeError` on `model_file` (if the tabular adapter's version already exists but doesn't have that attribute). The other 4 tests pass if the file already exists from the tabular adapter, or also fail with `ModuleNotFoundError` if this is the first time either plan has touched `app/config.py`.

- [ ] **Step 3: Write the full `app/config.py`**

```python
import os
import pathlib

import yaml

ACTIVE_MODEL = os.getenv("ACTIVE_MODEL", "iris")
MODELS_DIR = pathlib.Path(__file__).parent.parent / "models"

SUPPORTED_TASK_TYPES = {"tabular_classification", "object_detection"}


class ModelConfig:
    def __init__(
        self,
        task_type: str,
        feature_names: list[str] | None = None,
        class_names: list[str] | None = None,
        model_file: str | None = None,
    ):
        self.task_type = task_type
        self.feature_names = feature_names
        self.class_names = class_names
        self.model_file = model_file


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
        feature_names=raw.get("feature_names"),
        class_names=raw.get("class_names"),
        model_file=raw.get("model_file"),
    )


_config: ModelConfig | None = None


def get_config() -> ModelConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: 5 passed.

- [ ] **Step 5: Create the YOLOv8n model config**

Create `models/yolov8n/config.yaml`:

```yaml
task_type: object_detection
model_file: yolov8n.pt
```

(`model_file` here is a bare pretrained-model name, not a local path — `ultralytics.YOLO()` resolves that by downloading and caching it automatically. A custom/fine-tuned model would instead put an absolute or relative path here.)

- [ ] **Step 6: Commit**

```bash
git add app/config.py tests/test_config.py models/yolov8n/config.yaml
git commit -m "feat: extend model config loader for object_detection task type"
```

---

### Task 2: Vision model inference wrapper

**Files:**

- Create: `app/vision_model.py`
- Create: `requirements-vision.txt`
- Test: `tests/test_vision_model.py`

**Interfaces:**

- Consumes: `app.config.get_config()` (Task 1).
- Produces: `app.vision_model.Detection` (attributes: `class_name: str`, `confidence: float`, `bbox: list[float]` — `[x1, y1, x2, y2]` in pixel coordinates), `app.vision_model.detect(image_path: str) -> list[Detection]`.

**Note:** `ultralytics`/`torch` are only imported lazily inside `_load()`, never at module import time — this file (and anything that only imports it without calling `detect()`) works even when `ultralytics` isn't installed. This is deliberate: it's what lets Task 5's unit tests skip needing the heavy dependency.

- [ ] **Step 1: Write the failing test**

Create `tests/test_vision_model.py`:

```python
from unittest.mock import patch

from app import vision_model


class _FakeBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [_FakeTensor(xyxy)]


class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


class _FakeResults:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


class _FakeModel:
    def __init__(self, results):
        self._results = results

    def __call__(self, image_path, verbose=False):
        return [self._results]


def test_detect_parses_boxes_into_detections():
    fake_results = _FakeResults(
        boxes=[
            _FakeBox(cls_id=0, conf=0.92, xyxy=[10.0, 20.0, 100.0, 200.0]),
            _FakeBox(cls_id=16, conf=0.81, xyxy=[5.0, 5.0, 50.0, 50.0]),
        ],
        names={0: "person", 16: "dog"},
    )
    with patch.object(vision_model, "_load", return_value=_FakeModel(fake_results)):
        detections = vision_model.detect("fake.jpg")

    assert len(detections) == 2
    assert detections[0].class_name == "person"
    assert detections[0].confidence == 0.92
    assert detections[0].bbox == [10.0, 20.0, 100.0, 200.0]
    assert detections[1].class_name == "dog"
    assert detections[1].confidence == 0.81
    assert detections[1].bbox == [5.0, 5.0, 50.0, 50.0]


def test_detect_returns_empty_list_for_no_detections():
    fake_results = _FakeResults(boxes=[], names={})
    with patch.object(vision_model, "_load", return_value=_FakeModel(fake_results)):
        detections = vision_model.detect("fake.jpg")

    assert detections == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_vision_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.vision_model'`.

- [ ] **Step 3: Write `app/vision_model.py`**

```python
from app.config import get_config

_model = None


class Detection:
    def __init__(self, class_name: str, confidence: float, bbox: list[float]):
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox


def _load():
    global _model
    if _model is None:
        from ultralytics import YOLO

        config = get_config()
        _model = YOLO(config.model_file)
    return _model


def detect(image_path: str) -> list["Detection"]:
    model = _load()
    results = model(image_path, verbose=False)[0]
    detections = []
    for box in results.boxes:
        class_id = int(box.cls[0])
        class_name = results.names[class_id]
        confidence = float(box.conf[0])
        bbox = [float(x) for x in box.xyxy[0].tolist()]
        detections.append(Detection(class_name, confidence, bbox))
    return detections
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_vision_model.py -v`
Expected: 2 passed. (No `ultralytics` install needed — `_load()` is mocked out entirely.)

- [ ] **Step 5: Create `requirements-vision.txt`**

```text
fastapi==0.138.1
uvicorn[standard]==0.49.0
psycopg2-binary==2.9.10
scipy==1.13.1
apscheduler==3.10.4
prometheus-client==0.25.0
ultralytics==8.4.114
```

- [ ] **Step 6: Commit**

```bash
git add app/vision_model.py tests/test_vision_model.py requirements-vision.txt
git commit -m "feat: add vision model inference wrapper"
```

---

### Task 3: Database schema for detections

**Files:**

- Modify: `sql/init.sql`

**Interfaces:**

- Produces: `detection_requests(id, ts, detection_count, latency_ms)`, `detections(id, request_id FK CASCADE, class_name, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2)`, `reference_detections(id, image_name, class_name, confidence)`. Existing tables (`predictions`, `reference_samples`, `alerts`, `drift_scores`) are untouched — this is purely additive.

- [ ] **Step 1: Append the new tables**

Add this block to the end of `sql/init.sql` (after whatever's already there):

```sql
-- Object detection: one row per prediction request (image), with the
-- resulting detections in a separate one-to-many table.
CREATE TABLE IF NOT EXISTS detection_requests (
    id              SERIAL PRIMARY KEY,
    ts              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    detection_count INTEGER NOT NULL,
    latency_ms      FLOAT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id          SERIAL PRIMARY KEY,
    request_id  INTEGER NOT NULL REFERENCES detection_requests(id) ON DELETE CASCADE,
    class_name  TEXT NOT NULL,
    confidence  FLOAT NOT NULL,
    bbox_x1     FLOAT NOT NULL,
    bbox_y1     FLOAT NOT NULL,
    bbox_x2     FLOAT NOT NULL,
    bbox_y2     FLOAT NOT NULL
);

-- Reference distribution for the vision adapter's drift checks: computed
-- once (at seed time) by running the detector over the two sample images
-- bundled with the ultralytics package, mirroring how the tabular
-- adapter's reference_samples table captures a baseline distribution.
CREATE TABLE IF NOT EXISTS reference_detections (
    id          SERIAL PRIMARY KEY,
    image_name  TEXT NOT NULL,
    class_name  TEXT NOT NULL,
    confidence  FLOAT NOT NULL
);
```

- [ ] **Step 2: Verify the DDL applies cleanly**

```bash
docker run --rm -d --name veille-vision-schema-check -e POSTGRES_DB=veille -e POSTGRES_USER=veille -e POSTGRES_PASSWORD=veille -v "$(pwd)/sql/init.sql:/docker-entrypoint-initdb.d/init.sql" postgres:15-alpine
sleep 5
docker exec veille-vision-schema-check psql -U veille -c "\d detection_requests"
docker exec veille-vision-schema-check psql -U veille -c "\d detections"
docker exec veille-vision-schema-check psql -U veille -c "\d reference_detections"
docker rm -f veille-vision-schema-check
```

Expected: all three tables described with no errors.

- [ ] **Step 3: Commit**

```bash
git add sql/init.sql
git commit -m "feat: add detection_requests/detections/reference_detections tables"
```

---

### Task 4: Vision database access layer

**Files:**

- Create: `app/vision_db.py`
- Create: `tests/test_vision_db_integration.py`

**Interfaces:**

- Consumes: `app.db.get_conn` (existing, unchanged).
- Produces: `app.vision_db.insert_detection_request(detections: list[Detection], detection_count: int, latency_ms: float) -> None`, `app.vision_db.fetch_recent_detection_stats(window: int) -> list[dict]` (each dict: `{"detection_count": int, "confidences": list[float], "class_names": list[str]}`), `app.vision_db.fetch_reference_detection_stats() -> dict` (`{"detection_counts_by_image": dict[str, int], "confidences": list[float], "class_names": list[str]}`), `app.vision_db.seed_reference_detections_if_empty() -> None`.

**Depends on:** Task 2 (`app.vision_model.detect`, used only inside `seed_reference_detections_if_empty`).

- [ ] **Step 1: Write the failing integration test**

Create `tests/test_vision_db_integration.py`:

```python
"""Integration tests for app/vision_db.py — no mocking of the DB layer.
Requires POSTGRES_DSN. Does NOT require ultralytics/torch — the
detect-from-bundled-images path (seed_reference_detections_if_empty) is
covered separately in tests/test_vision_real_inference.py.
"""

import os

import pytest

import app.db as db
import app.vision_db as vision_db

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
                "TRUNCATE detection_requests, detections, reference_detections RESTART IDENTITY CASCADE"
            )
    yield


class _FakeDetection:
    def __init__(self, class_name, confidence, bbox):
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox


def test_insert_and_fetch_detection_request_roundtrips():
    detections = [
        _FakeDetection("person", 0.92, [10.0, 20.0, 100.0, 200.0]),
        _FakeDetection("dog", 0.81, [5.0, 5.0, 50.0, 50.0]),
    ]
    vision_db.insert_detection_request(detections, detection_count=2, latency_ms=143.2)

    stats = vision_db.fetch_recent_detection_stats(window=10)

    assert len(stats) == 1
    assert stats[0]["detection_count"] == 2
    assert sorted(stats[0]["class_names"]) == ["dog", "person"]
    assert sorted(stats[0]["confidences"]) == [0.81, 0.92]


def test_fetch_reference_detection_stats_empty_by_default():
    stats = vision_db.fetch_reference_detection_stats()

    assert stats == {
        "detection_counts_by_image": {},
        "confidences": [],
        "class_names": [],
    }
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
docker compose up -d postgres
sleep 5
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_vision_db_integration.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'app.vision_db'`.

- [ ] **Step 3: Write `app/vision_db.py`**

```python
from app.db import get_conn


def insert_detection_request(detections: list, detection_count: int, latency_ms: float) -> None:
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO detection_requests (detection_count, latency_ms) VALUES (%s, %s) RETURNING id",
                (detection_count, latency_ms),
            )
            request_id = cur.fetchone()[0]
            cur.executemany(
                """INSERT INTO detections
                   (request_id, class_name, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                [(request_id, d.class_name, d.confidence, *d.bbox) for d in detections],
            )


def fetch_recent_detection_stats(window: int) -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, detection_count FROM detection_requests ORDER BY ts DESC LIMIT %s",
                (window,),
            )
            requests = cur.fetchall()
            if not requests:
                return []
            request_ids = [r[0] for r in requests]
            counts_by_id = dict(requests)
            cur.execute(
                "SELECT request_id, class_name, confidence FROM detections WHERE request_id = ANY(%s)",
                (request_ids,),
            )
            detections_by_request: dict[int, list[tuple[str, float]]] = {
                rid: [] for rid in request_ids
            }
            for request_id, class_name, confidence in cur.fetchall():
                detections_by_request[request_id].append((class_name, confidence))
            return [
                {
                    "detection_count": counts_by_id[rid],
                    "confidences": [c for _, c in detections_by_request[rid]],
                    "class_names": [c for c, _ in detections_by_request[rid]],
                }
                for rid in request_ids
            ]


def fetch_reference_detection_stats() -> dict:
    with get_conn() as conn:
        if conn is None:
            return {"detection_counts_by_image": {}, "confidences": [], "class_names": []}
        with conn.cursor() as cur:
            cur.execute("SELECT image_name, class_name, confidence FROM reference_detections")
            rows = cur.fetchall()
            counts_by_image: dict[str, int] = {}
            confidences = []
            class_names = []
            for image_name, class_name, confidence in rows:
                counts_by_image[image_name] = counts_by_image.get(image_name, 0) + 1
                confidences.append(confidence)
                class_names.append(class_name)
            return {
                "detection_counts_by_image": counts_by_image,
                "confidences": confidences,
                "class_names": class_names,
            }


def seed_reference_detections_if_empty():
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM reference_detections")
            if cur.fetchone()[0] > 0:
                return
            from ultralytics import ASSETS

            from app.vision_model import detect

            image_paths = sorted(ASSETS.glob("*.jpg"))
            rows = []
            for image_path in image_paths:
                for d in detect(str(image_path)):
                    rows.append((image_path.name, d.class_name, d.confidence))
            cur.executemany(
                "INSERT INTO reference_detections (image_name, class_name, confidence) VALUES (%s, %s, %s)",
                rows,
            )
            print(f"Seeded {len(rows)} reference detections from {len(image_paths)} bundled images")
```

- [ ] **Step 4: Run the test to verify it passes**

```bash
docker compose down -v
docker compose up -d postgres
sleep 5
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_vision_db_integration.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Clean up and commit**

```bash
docker compose down -v
unset POSTGRES_DSN
git add app/vision_db.py tests/test_vision_db_integration.py
git commit -m "feat: add vision database access layer"
```

---

### Task 5: Vision FastAPI app

**Files:**

- Create: `app/vision_main.py`
- Test: `tests/test_vision_api.py`

**Interfaces:**

- Consumes: `app.vision_model.detect` (Task 2), `app.vision_db.insert_detection_request`/`seed_reference_detections_if_empty` (Task 4), `app.db.init_pool` (existing).
- Produces: `GET /health`, `GET /metrics`, `POST /predict` (multipart `file` upload) returning `{"detections": [{"class_name": str, "confidence": float, "bbox": [x1,y1,x2,y2]}], "latency_ms": float}`.

**Note:** unit tests here mock `detect` entirely, so they don't need `ultralytics` installed — same reasoning as Task 2.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_vision_api.py`:

```python
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.vision_main import app
from app.vision_model import Detection


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_returns_detections(client):
    fake_detections = [Detection("person", 0.92, [10.0, 20.0, 100.0, 200.0])]
    with patch("app.vision_main.detect", return_value=fake_detections):
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["detections"] == [
        {"class_name": "person", "confidence": 0.92, "bbox": [10.0, 20.0, 100.0, 200.0]}
    ]
    assert "latency_ms" in body


def test_predict_no_detections_returns_empty_list(client):
    with patch("app.vision_main.detect", return_value=[]):
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    assert resp.status_code == 200
    assert resp.json()["detections"] == []


def test_metrics_exposes_detection_counters(client):
    with patch("app.vision_main.detect", return_value=[]):
        client.post("/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "detection_requests_total" in resp.text
    assert "detection_latency_seconds" in resp.text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_vision_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.vision_main'`.

- [ ] **Step 3: Write `app/vision_main.py`**

```python
import pathlib
import tempfile
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

import app.db as db
import app.vision_db as vision_db
from app.vision_model import detect

DETECTION_REQUESTS = Counter(
    "detection_requests_total", "Total object detection requests"
)
DETECTION_LATENCY = Histogram(
    "detection_latency_seconds", "Object detection request latency in seconds"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_pool()
    vision_db.seed_reference_detections_if_empty()
    yield


app = FastAPI(
    title="Veille (vision)",
    description="ML Observability Platform — object detection API",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    suffix = pathlib.Path(file.filename or "image.jpg").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        detections = detect(tmp.name)
    latency_s = time.perf_counter() - t0
    latency_ms = round(latency_s * 1000, 3)

    vision_db.insert_detection_request(detections, len(detections), latency_ms)
    DETECTION_REQUESTS.inc()
    DETECTION_LATENCY.observe(latency_s)

    return {
        "detections": [
            {
                "class_name": d.class_name,
                "confidence": round(d.confidence, 4),
                "bbox": d.bbox,
            }
            for d in detections
        ],
        "latency_ms": latency_ms,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_vision_api.py -v`
Expected: 4 passed. (No `POSTGRES_DSN` or `ultralytics` needed — `db` no-ops without a DSN, and `detect` is mocked.)

- [ ] **Step 5: Commit**

```bash
git add app/vision_main.py tests/test_vision_api.py
git commit -m "feat: add vision FastAPI app with multipart image upload"
```

---

### Task 6: Vision drift detector

**Files:**

- Create: `drift/vision_detector.py`
- Test: `tests/test_vision_drift.py`

**Interfaces:**

- Consumes: `app.db.init_pool`/`insert_alert`/`touch_alert`/`insert_drift_scores`/`prune_drift_scores` (existing, unchanged), `app.vision_db.fetch_recent_detection_stats`/`fetch_reference_detection_stats` (Task 4).
- Produces: `drift.vision_detector.check_drift()`, `drift.vision_detector.main()`, module-level `_alert_state`, `ALERT_COOLDOWN_SECONDS`, `DRIFT_SCORES_RETENTION_DAYS`, `DRIFT_WINDOW`, `DRIFT_KS_THRESHOLD`, `DRIFT_CHI_PVALUE`.

**Important scipy detail:** `scipy.stats.chisquare` requires `f_obs` and `f_exp` to sum to the same total (within tolerance) or it raises. Unlike the tabular adapter (where observed and expected class counts are constructed from the same `len(recent)` total by design), here the recent and reference detected-class counts come from independently-sized samples, so the reference counts must be rescaled to match the recent sample's total before calling `chisquare`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_vision_drift.py`:

```python
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest

from drift import vision_detector


@pytest.fixture(autouse=True)
def _reset_alert_cooldown():
    vision_detector._alert_state.clear()


@contextmanager
def _patched(recent, reference):
    with ExitStack() as stack:
        stack.enter_context(
            patch("drift.vision_detector.fetch_recent_detection_stats", return_value=recent)
        )
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_reference_detection_stats",
                return_value=reference,
            )
        )
        mock_alert = stack.enter_context(patch("drift.vision_detector.insert_alert"))
        stack.enter_context(patch("drift.vision_detector.insert_drift_scores"))
        stack.enter_context(patch("drift.vision_detector.prune_drift_scores"))
        mock_touch = stack.enter_context(patch("drift.vision_detector.touch_alert"))
        yield mock_alert, mock_touch


_REFERENCE = {
    "detection_counts_by_image": {"bus.jpg": 6, "zidane.jpg": 3},
    "confidences": [0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3],
    "class_names": ["person"] * 5 + ["bus"] * 2 + ["tie"] * 2,
}


def test_skip_on_empty_recent():
    with _patched([], _REFERENCE) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        mock_alert.assert_not_called()


def test_skip_on_empty_reference():
    recent = [{"detection_count": 3, "confidences": [0.9], "class_names": ["person"]}]
    empty_reference = {"detection_counts_by_image": {}, "confidences": [], "class_names": []}
    with _patched(recent, empty_reference) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        mock_alert.assert_not_called()


def test_no_drift_when_similar_to_reference():
    recent = [
        {
            "detection_count": 5,
            "confidences": [0.88, 0.7, 0.6, 0.5, 0.4],
            "class_names": ["person"] * 3 + ["bus", "tie"],
        }
        for _ in range(20)
    ]
    with _patched(recent, _REFERENCE) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert alert_types == []


def test_detection_count_drift_fires():
    # reference averages ~4.5 detections/image; recent is wildly higher
    recent = [
        {"detection_count": 25, "confidences": [0.9] * 25, "class_names": ["person"] * 25}
        for _ in range(20)
    ]
    with _patched(recent, _REFERENCE) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "detection_count_drift" in alert_types


def test_class_distribution_drift_fires():
    # reference is mostly "person"/"bus"/"tie"; recent is a class the
    # reference never saw at all
    recent = [
        {"detection_count": 3, "confidences": [0.9, 0.8, 0.7], "class_names": ["cat"] * 3}
        for _ in range(20)
    ]
    with _patched(recent, _REFERENCE) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "class_distribution_drift" in alert_types
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_vision_drift.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'drift.vision_detector'`.

- [ ] **Step 3: Write `drift/vision_detector.py`**

```python
import json
import os
import time

import numpy as np
from apscheduler.schedulers.blocking import BlockingScheduler
from scipy.stats import chisquare, ks_2samp

from app.db import (
    init_pool,
    insert_alert,
    insert_drift_scores,
    prune_drift_scores,
    touch_alert,
)
from app.vision_db import fetch_recent_detection_stats, fetch_reference_detection_stats

DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", 100))
DRIFT_INTERVAL_SECONDS = int(os.getenv("DRIFT_INTERVAL_SECONDS", 300))
DRIFT_KS_THRESHOLD = float(os.getenv("DRIFT_KS_THRESHOLD", 0.3))
DRIFT_CHI_PVALUE = float(os.getenv("DRIFT_CHI_PVALUE", 0.05))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", 1800))
DRIFT_SCORES_RETENTION_DAYS = int(os.getenv("DRIFT_SCORES_RETENTION_DAYS", 30))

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
    recent = fetch_recent_detection_stats(DRIFT_WINDOW)
    if not recent:
        print(json.dumps({"event": "skip", "reason": "no requests yet"}), flush=True)
        return

    reference = fetch_reference_detection_stats()
    if not reference["confidences"]:
        print(
            json.dumps({"event": "skip", "reason": "no reference detections seeded"}),
            flush=True,
        )
        return

    scores = {}
    alerts_fired = []

    # --- detections-per-request drift (KS test) ---
    rec_counts = np.array([r["detection_count"] for r in recent])
    ref_counts = np.array(list(reference["detection_counts_by_image"].values()))
    ks_stat, _ = ks_2samp(rec_counts, ref_counts)
    scores["ks_detection_count"] = round(float(ks_stat), 6)
    if ks_stat > DRIFT_KS_THRESHOLD:
        _fire_alert("detection_count_drift", None, float(ks_stat), DRIFT_KS_THRESHOLD)
        alerts_fired.append("detection_count_drift")

    # --- confidence drift (KS test) ---
    rec_confidences = np.array([c for r in recent for c in r["confidences"]])
    ref_confidences = np.array(reference["confidences"])
    if len(rec_confidences) > 0:
        ks_stat, _ = ks_2samp(rec_confidences, ref_confidences)
        scores["ks_confidence"] = round(float(ks_stat), 6)
        if ks_stat > DRIFT_KS_THRESHOLD:
            _fire_alert("confidence_drift", None, float(ks_stat), DRIFT_KS_THRESHOLD)
            alerts_fired.append("confidence_drift")

    # --- detected-class distribution drift (chi-squared) ---
    rec_classes = [c for r in recent for c in r["class_names"]]
    ref_classes = reference["class_names"]
    all_classes = sorted(set(rec_classes) | set(ref_classes))
    if rec_classes and all_classes:
        rec_class_counts = np.array(
            [rec_classes.count(c) for c in all_classes], dtype=float
        )
        ref_class_counts = np.array(
            [ref_classes.count(c) for c in all_classes], dtype=float
        )
        ref_total = ref_class_counts.sum()
        if ref_total > 0:
            # scipy's chisquare requires f_obs and f_exp to sum to the same
            # total -- rescale the reference distribution's shape onto the
            # recent sample's total count.
            expected = ref_class_counts / ref_total * rec_class_counts.sum()
            expected = np.where(expected == 0, 1e-6, expected)
            chi_stat, p_value = chisquare(rec_class_counts, f_exp=expected)
            scores["chi_class_distribution_pvalue"] = round(float(p_value), 6)
            scores["chi_class_distribution_stat"] = round(float(chi_stat), 6)
            if p_value < DRIFT_CHI_PVALUE:
                _fire_alert(
                    "class_distribution_drift", None, float(chi_stat), DRIFT_CHI_PVALUE
                )
                alerts_fired.append("class_distribution_drift")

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

Run: `.venv/bin/python -m pytest tests/test_vision_drift.py -v`
Expected: 5 passed. If `test_detection_count_drift_fires` or `test_class_distribution_drift_fires` doesn't actually trigger the alert with these exact numbers, increase the gap between the "recent" and reference distributions in that test (e.g. push `detection_count` even higher, or use a class the reference has literally zero occurrences of) until it does — the KS/chi-squared math is real and threshold-sensitive, this is normal TDD iteration, not a sign the implementation is wrong.

- [ ] **Step 5: Commit**

```bash
git add drift/vision_detector.py tests/test_vision_drift.py
git commit -m "feat: add vision drift detector (detection count/confidence/class-mix)"
```

---

### Task 7: Docker image and Compose profiles

**Files:**

- Create: `Dockerfile.vision`
- Modify: `docker-compose.yml`
- Modify: `.env.example`

**Depends on:** Tasks 1-6 (needs `app/`, `models/`, `drift/vision_detector.py` to exist).

**Design note:** unlike the tabular/drift split (separate lean image, since torch/fastapi are comparably-sized costs there), `app-vision` and `drift-vision` share one `Dockerfile.vision` — torch dominates the image size regardless of whether FastAPI is also present, so splitting it further buys little. This is a deliberate simplification, not an oversight.

- [ ] **Step 1: Write `Dockerfile.vision`**

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements-vision.txt .
RUN pip install --no-cache-dir -r requirements-vision.txt

COPY app/ ./app/
COPY models/ ./models/
COPY drift/ ./drift/

RUN adduser --disabled-password --gecos '' appuser
USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.vision_main:app", "--host", "0.0.0.0", "--port", "8000"]
```

(`--start-period=30s` instead of the tabular app's `15s` — loading a YOLO model, including a possible first-run weights download, is slower than loading a tiny RandomForest pickle.)

- [ ] **Step 2: Add profile-tagged services to `docker-compose.yml`**

Add `profiles: [tabular]` to the existing `app` and `drift` services (so they become opt-in rather than always-on, matching the new `app-vision`/`drift-vision` services below). Then add two new services:

```yaml
app-vision:
  profiles: [vision]
  build:
    context: .
    dockerfile: Dockerfile.vision
  ports:
    - 8000:8000
  environment:
    ACTIVE_MODEL: yolov8n
    POSTGRES_DSN: postgresql://${POSTGRES_USER:-veille}:${POSTGRES_PASSWORD:-veille}@postgres:5432/${POSTGRES_DB:-veille}
  depends_on:
    postgres:
      condition: service_healthy

drift-vision:
  profiles: [vision]
  build:
    context: .
    dockerfile: Dockerfile.vision
  command: python -m drift.vision_detector
  healthcheck:
    disable: true
  environment:
    ACTIVE_MODEL: yolov8n
    POSTGRES_DSN: postgresql://${POSTGRES_USER:-veille}:${POSTGRES_PASSWORD:-veille}@postgres:5432/${POSTGRES_DB:-veille}
    DRIFT_INTERVAL_SECONDS: 300
    DRIFT_KS_THRESHOLD: 0.3
    DRIFT_CHI_PVALUE: 0.05
    DRIFT_WINDOW: 100
    ALERT_COOLDOWN_SECONDS: 1800
    DRIFT_SCORES_RETENTION_DAYS: 30
  depends_on:
    postgres:
      condition: service_healthy
```

Also add `ACTIVE_MODEL: iris` to the existing `app` and `drift` services' `environment:` blocks (they've been relying on `app/config.py`'s default of `"iris"` — making it explicit here now that a second model exists, so the compose file is self-documenting about which profile runs which model).

`postgres` and `grafana` keep no `profiles` key — they always run regardless of which model profile is active.

- [ ] **Step 3: Set the default profile**

In `.env.example`, add near the top:

```dotenv
# Which model adapter to run by default (`docker compose up` with no
# --profile flag). Override on the command line with `docker compose
# --profile vision up` to run the vision stack instead.
COMPOSE_PROFILES=tabular
```

- [ ] **Step 4: Verify both profiles resolve correctly**

```bash
cp .env.example .env
docker compose config --services
docker compose --profile vision config --services
rm .env
```

Expected: first command lists `postgres`, `grafana`, `app`, `drift` (not `app-vision`/`drift-vision`). Second command lists `postgres`, `grafana`, `app-vision`, `drift-vision` (not `app`/`drift`).

- [ ] **Step 5: Build the vision image**

```bash
docker compose --profile vision build app-vision drift-vision
```

Expected: both images build successfully (this will take longer than the tabular images — it's installing `torch`).

- [ ] **Step 6: Commit**

```bash
git add Dockerfile.vision docker-compose.yml .env.example
git commit -m "feat: add vision Docker image and Compose profile"
```

---

### Task 8: Grafana vision dashboard

**Files:**

- Create: `grafana/provisioning/dashboards/veille-vision.json`

**Depends on:** Task 3 (`detection_requests`/`detections` tables), Task 6 (drift detector writes `ks_detection_count`/`ks_confidence`/`chi_class_distribution_*` metric names).

**Note:** this task uses the same "long format" query style (grouping by a label column, letting Grafana auto-split into series) that the tabular adapter's plan (`2026-08-02-tabular-classification-adapter.md`, Task 11) verified empirically. If that verification found Grafana does _not_ auto-split as expected and fell back to hardcoded per-value pivots, apply the same fallback here for the "Detected Class Mix" panel (there's no fixed class list to enumerate here the way tabular could fall back to Iris's 3 classes, so the fallback in that case is: drop the per-class breakdown and just chart `COUNT(*)` of all detections per minute, unlabeled by class).

- [ ] **Step 1: Write the dashboard JSON**

```json
{
  "id": null,
  "uid": "veille-vision",
  "title": "Veille — Vision Observability",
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
          "rawSql": "SELECT date_trunc('minute', ts) AS time, COUNT(*) AS requests\nFROM detection_requests\nWHERE $__timeFilter(ts)\nGROUP BY 1\nORDER BY 1",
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
          "rawSql": "SELECT\n  date_trunc('minute', ts) AS time,\n  percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50,\n  percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95\nFROM detection_requests\nWHERE $__timeFilter(ts)\nGROUP BY 1\nORDER BY 1",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 3,
      "title": "Detections per Request",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 0, "y": 8 },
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
          "rawSql": "SELECT date_trunc('minute', ts) AS time, AVG(detection_count) AS avg_detections\nFROM detection_requests\nWHERE $__timeFilter(ts)\nGROUP BY 1\nORDER BY 1",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 4,
      "title": "Detected Class Mix",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 12, "y": 8 },
      "datasource": { "type": "postgres", "uid": "veille-postgres" },
      "fieldConfig": {
        "defaults": {
          "unit": "short",
          "custom": {
            "lineWidth": 0,
            "fillOpacity": 80,
            "stacking": { "mode": "normal", "group": "A" }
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
          "rawSql": "SELECT date_trunc('minute', dr.ts) AS time, d.class_name, COUNT(*) AS count\nFROM detections d\nJOIN detection_requests dr ON dr.id = d.request_id\nWHERE $__timeFilter(dr.ts)\nGROUP BY 1, 2\nORDER BY 1",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 5,
      "title": "Drift Scores",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 0, "y": 16 },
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
        "tooltip": { "mode": "multi" },
        "legend": { "displayMode": "list", "placement": "bottom" }
      },
      "targets": [
        {
          "refId": "A",
          "datasource": { "type": "postgres", "uid": "veille-postgres" },
          "rawSql": "SELECT ts AS time, metric_name, score\nFROM drift_scores\nWHERE $__timeFilter(ts) AND metric_name IN ('ks_detection_count', 'ks_confidence')\nORDER BY ts",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
    {
      "id": 6,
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

- [ ] **Step 2: Validate the JSON**

```bash
python3 -c "import json; json.load(open('grafana/provisioning/dashboards/veille-vision.json')); print('valid json')"
```

- [ ] **Step 3: Verify Grafana provisions both dashboards**

```bash
docker compose up -d postgres
sleep 5
docker compose run --rm -d -p 3011:3000 --name veille-grafana-vision-check grafana
until curl -s -o /dev/null -w "%{http_code}" http://localhost:3011/api/health | grep -q 200; do sleep 2; done
curl -s http://localhost:3011/api/search | python3 -m json.tool
docker rm -f veille-grafana-vision-check
docker compose down -v
```

Expected: the search results list both `veille-main` and `veille-vision` dashboards.

- [ ] **Step 4: Commit**

```bash
git add grafana/provisioning/dashboards/veille-vision.json
git commit -m "feat: add vision Grafana dashboard"
```

---

### Task 9: Vision traffic simulator

**Files:**

- Create: `scripts/simulate_vision_traffic.py`

**Depends on:** Task 5 (the running `/predict` endpoint this script sends requests to). Requires `ultralytics` installed locally (for `ASSETS`), same as the real-inference test in Task 10 — this script is a manual dev tool, not part of any test suite or CI job.

- [ ] **Step 1: Write the script**

```python
import argparse
import json
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def send_request(url: str, image_path: Path) -> dict:
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Only http/https schemes are permitted, got: {url!r}")
    boundary = "----veilleboundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{image_path.name}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode() + image_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{url}/predict",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:  # nosec B310 -- scheme validated above
        return json.loads(resp.read())


def _shifted_images(images: list[Path]) -> list[Path]:
    from PIL import Image

    tmpdir = Path(tempfile.mkdtemp())
    cropped = []
    for img_path in images:
        img = Image.open(img_path)
        w, h = img.size
        # crop to the top-left quadrant -- fewer/smaller visible objects
        # than the reference set saw, aiming to depress detection count
        # and confidence enough to breach the drift thresholds.
        cropped_img = img.crop((0, 0, w // 4, h // 4))
        out_path = tmpdir / img_path.name
        cropped_img.save(out_path)
        cropped.append(out_path)
    return cropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["normal", "shifted"], required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--delay", type=float, default=200, help="ms between requests")
    args = parser.parse_args()

    from ultralytics import ASSETS

    images = sorted(ASSETS.glob("*.jpg"))
    if args.phase == "shifted":
        images = _shifted_images(images)

    for i in range(args.count):
        image_path = images[i % len(images)]
        result = send_request(args.url, image_path)
        count = len(result["detections"])
        print(f"[{i + 1:>3}/{args.count}] {image_path.name}: {count} detection(s)", flush=True)
        if args.delay > 0:
            time.sleep(args.delay / 1000)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify it runs against a live vision stack**

```bash
cp .env.example .env
docker compose --profile vision up --build -d
until curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health | grep -q 200; do sleep 3; done
.venv/bin/pip install ultralytics==8.4.114
.venv/bin/python scripts/simulate_vision_traffic.py --phase normal --count 3 --delay 0
rm .env
docker compose --profile vision down -v
```

Expected: 3 lines printed, each showing `N detection(s)` for a real bundled image (`bus.jpg` or `zidane.jpg`), `N > 0`.

- [ ] **Step 3: Commit**

```bash
git add scripts/simulate_vision_traffic.py
git commit -m "feat: add vision traffic simulator"
```

---

### Task 10: Real-inference test and end-to-end verification

**Files:**

- Create: `tests/test_vision_real_inference.py`
- Modify: `CLAUDE.md`
- Modify: `README.md`

**Depends on:** all previous tasks.

- [ ] **Step 1: Write the real-inference test**

Create `tests/test_vision_real_inference.py`:

```python
"""Runs real YOLOv8n inference against ultralytics' bundled sample images.
Requires `ultralytics` (and its `torch` dependency) actually installed --
skips otherwise, since this pulls in a much heavier dependency than the
rest of the test suite needs.
"""

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("ultralytics") is None,
    reason="requires ultralytics installed (pip install -r requirements-vision.txt)",
)


def test_detect_runs_real_inference_on_bundled_image(tmp_path, monkeypatch):
    from ultralytics import ASSETS

    from app import config, vision_model

    (tmp_path / "yolov8n").mkdir()
    (tmp_path / "yolov8n" / "config.yaml").write_text(
        "task_type: object_detection\nmodel_file: yolov8n.pt\n"
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "yolov8n")
    config._config = None
    vision_model._model = None

    bus_jpg = ASSETS / "bus.jpg"
    detections = vision_model.detect(str(bus_jpg))

    assert len(detections) > 0
    for d in detections:
        assert isinstance(d.class_name, str)
        assert 0.0 <= d.confidence <= 1.0
        assert len(d.bbox) == 4
```

- [ ] **Step 2: Run it**

```bash
.venv/bin/pip install ultralytics==8.4.114
.venv/bin/python -m pytest tests/test_vision_real_inference.py -v
```

Expected: 1 passed. (First run downloads `yolov8n.pt` — needs internet access.)

- [ ] **Step 3: Confirm it skips cleanly without ultralytics**

This step is for verification only — do not actually uninstall `ultralytics` from your dev `.venv` if you plan to keep working on this plan. In a disposable/throwaway environment without `ultralytics` installed, running the same command should print `1 skipped` instead of `1 passed`.

- [ ] **Step 4: Full stack smoke test**

```bash
cp .env.example .env
docker compose --profile vision up --build -d
until curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health | grep -q 200; do sleep 3; done
.venv/bin/python scripts/simulate_vision_traffic.py --phase normal --count 5 --delay 0
docker compose --profile vision logs drift-vision --tail 20
rm .env
docker compose --profile vision down -v
```

Expected: 5 detection responses printed with `N > 0` detections; `drift-vision` logs show either a `"skip"` event (fewer than `DRIFT_WINDOW` requests so far) or a `"drift_check"` event with populated `scores`, no tracebacks.

- [ ] **Step 5: Confirm the tabular profile is unaffected**

```bash
cp .env.example .env
docker compose up --build -d
until curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health | grep -q 200; do sleep 3; done
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
rm .env
docker compose down -v
```

Expected: `{"prediction":0,"class_name":"setosa","confidence":...}` — confirms adding the vision profile didn't break the default tabular one.

- [ ] **Step 6: Update `CLAUDE.md`**

In the "Current initiative — generalizable platform" block at the top of "## Roadmap notes", change the object detection bullet to a struck-through done marker:

```markdown
- ~~**Object detection adapter**~~ ✅ — `app/vision_main.py`/`app/vision_db.py`/
  `drift/vision_detector.py`, a separate `Dockerfile.vision`, and Docker
  Compose `tabular`/`vision` profiles (mutually exclusive, `COMPOSE_PROFILES`
  in `.env.example` defaults to `tabular`). Real YOLOv8n via `ultralytics`,
  using the two sample images bundled with that package as the reference
  set (`from ultralytics import ASSETS`) rather than sourcing new files.
  Drift is output-level only (detection count, confidence, class mix via
  the same scipy primitives the tabular adapter uses) — no embeddings.
  Design: `docs/superpowers/specs/2026-08-02-object-detection-adapter-design.md`.
```

- [ ] **Step 7: Update `README.md`**

In the "## Roadmap" section, move the object detection line from "In progress" to "Done":

```markdown
- [x] Object detection adapter (real pretrained detector, proving the platform generalizes beyond tabular data)
```

Also add a brief usage note under "## Usage" (after the existing "Triggering drift" subsection):

````markdown
### Object detection

The object detection adapter runs as a separate Compose profile:

```bash
docker compose --profile vision up --build
```

```bash
curl -X POST http://localhost:8000/predict -F "file=@path/to/image.jpg"
```
````

- [ ] **Step 8: Commit**

```bash
git add tests/test_vision_real_inference.py CLAUDE.md README.md
git commit -m "test: add real YOLOv8n inference test; docs: mark object detection adapter done"
```
