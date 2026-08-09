# Embeddings-Based Vision Drift Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add embeddings-based drift detection to Veille's object detection (vision) adapter — the last item on the "Platform generalization" roadmap — so drift detection can catch visual distribution shift the existing output-level stats (detection count, confidence, class mix) can't see.

**Architecture:** A small pretrained torchvision CNN (ResNet18) computes one whole-image embedding per `/predict` request in `app-vision` (which already has torch loaded for YOLO), stored as a plain Postgres `FLOAT[]` array. `drift-vision` stays torch-free: it reads stored vectors, reduces both the recent and reference sets to a scalar (cosine similarity to the reference centroid), and reuses the same `ks_2samp` primitive already used everywhere else in this codebase. Full rationale in `docs/superpowers/specs/2026-08-09-vision-embeddings-drift-design.md`.

**Tech Stack:** torchvision (already installed transitively via `ultralytics`), PIL/Pillow (same), numpy, scipy, psycopg2/Postgres.

## Global Constraints

- No new Python dependency in `requirements-vision.txt`/`requirements-vision-drift.txt` — `torchvision` and `pillow` are already installed transitively via `ultralytics`.
- `drift-vision`/`Dockerfile.vision-drift` stay torch-free — all embedding computation happens in `app-vision`, never in the drift job.
- New tables (`detection_embeddings`, `reference_embeddings`) are additive only — `CREATE TABLE IF NOT EXISTS`, no existing table altered except the one documented interface change below.
- `detection_embeddings` is a new table (FK to `detection_requests`), not a new column on `detection_requests` — preserves this project's unbroken "new capability = new table, never ALTER" convention.
- New drift check reuses `DRIFT_KS_THRESHOLD` — no new env var. New metric name `ks_embedding_similarity`, new alert type `embedding_drift`, matching the existing `ks_<what>`/`<what>_drift` naming convention exactly.
- Whole-image embeddings only (not per-detected-object crops) — out of scope for this plan.
- Reference embeddings seed from the same two bundled `ultralytics.ASSETS` images `reference_detections` already seeds from — no expansion of the reference image set.

---

### Task 1: Embedding model service

**Files:**

- Modify: `app/vision_model.py`
- Test: `tests/test_vision_model.py`

**Interfaces:**

- Consumes: `app.config.get_config` (existing, unused by this task directly — `embed()` needs no model config, unlike `detect()`).
- Produces: `app.vision_model.embed(image_path: str) -> list[float]`.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_vision_model.py`, at the end of the file:

```python
def test_embed_returns_fixed_length_vector():
    fake_vector = [0.1] * 512
    with patch.object(vision_model, "_load_embedder", return_value=lambda path: fake_vector):
        result = vision_model.embed("fake.jpg")

    assert result == fake_vector
    assert len(result) == 512
```

No new imports needed — `patch` and `vision_model` are already imported
at the top of `tests/test_vision_model.py`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_vision_model.py::test_embed_returns_fixed_length_vector -v`
Expected: FAIL with `AttributeError: <module 'app.vision_model' ...> does not have the attribute '_load_embedder'`.

- [ ] **Step 3: Add `embed()` and `_load_embedder()` to `app/vision_model.py`**

Add to the end of `app/vision_model.py`:

```python
_embedder = None


def _load_embedder():
    """Returns a callable `image_path -> list[float]`. All torch/torchvision/
    PIL access is captured inside the closure this builds, so `embed()`
    itself never imports them directly — mirrors how `detect()` isolates
    all ultralytics access behind `_load()`, letting tests mock this one
    function instead of needing torch/torchvision/PIL physically installed.
    """
    global _embedder
    if _embedder is None:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()  # drop the classification head
        model.eval()
        preprocess = weights.transforms()

        def run(image_path: str) -> list[float]:
            from PIL import Image

            image = Image.open(image_path).convert("RGB")
            with torch.no_grad():
                vector = model(preprocess(image).unsqueeze(0))[0]
            return vector.tolist()

        _embedder = run
    return _embedder


def embed(image_path: str) -> list[float]:
    run = _load_embedder()
    return run(image_path)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_vision_model.py -v`
Expected: 3 passed (2 existing `detect()` tests + the new `embed()` test).

- [ ] **Step 5: Commit**

```bash
git add app/vision_model.py tests/test_vision_model.py
git commit -m "feat: add ResNet18-based image embedding service"
```

---

### Task 2: Database schema for embeddings

**Files:**

- Modify: `sql/init.sql`

**Interfaces:**

- Produces: `detection_embeddings(request_id INTEGER PRIMARY KEY REFERENCES detection_requests(id) ON DELETE CASCADE, embedding FLOAT[])`, `reference_embeddings(id, image_name, embedding FLOAT[])`. Existing tables untouched — purely additive.

- [ ] **Step 1: Append the new tables**

Add to the end of `sql/init.sql`:

```sql
-- Embeddings for vision drift detection: one whole-image embedding per
-- request (computed in app-vision, where torch is already loaded for
-- YOLO), plus a reference set computed once from the same bundled images
-- reference_detections already seeds from. drift-vision reads these
-- without ever needing torch itself.
CREATE TABLE IF NOT EXISTS detection_embeddings (
    request_id INTEGER PRIMARY KEY REFERENCES detection_requests(id) ON DELETE CASCADE,
    embedding   FLOAT[] NOT NULL
);

CREATE TABLE IF NOT EXISTS reference_embeddings (
    id          SERIAL PRIMARY KEY,
    image_name  TEXT NOT NULL,
    embedding   FLOAT[] NOT NULL
);
```

- [ ] **Step 2: Verify the DDL applies cleanly**

```bash
docker run --rm -d --name veille-embed-schema-check -e POSTGRES_DB=veille -e POSTGRES_USER=veille -e POSTGRES_PASSWORD=veille -v "$(pwd)/sql/init.sql:/docker-entrypoint-initdb.d/init.sql" postgres:15-alpine
sleep 5
docker exec veille-embed-schema-check psql -U veille -c "\d detection_embeddings"
docker exec veille-embed-schema-check psql -U veille -c "\d reference_embeddings"
docker rm -f veille-embed-schema-check
```

Expected: both tables described with no errors, `embedding` column shown as `double precision[]`.

- [ ] **Step 3: Commit**

```bash
git add sql/init.sql
git commit -m "feat: add detection_embeddings/reference_embeddings tables"
```

---

### Task 3: Vision database access layer for embeddings

**Files:**

- Modify: `app/vision_db.py`
- Test: `tests/test_vision_db_integration.py`

**Interfaces:**

- Consumes: `app.db.get_conn` (existing, unchanged). `detection_embeddings`/`reference_embeddings` tables (Task 2). `app.vision_model.embed` (Task 1, used only inside `seed_reference_embeddings_if_empty`).
- Produces: `app.vision_db.insert_detection_embedding(request_id: int, embedding: list[float]) -> None`, `app.vision_db.fetch_recent_embeddings(window: int) -> list[list[float]]`, `app.vision_db.fetch_reference_embeddings() -> list[list[float]]`, `app.vision_db.seed_reference_embeddings_if_empty() -> None`.
- **Modifies an existing function's return type:** `app.vision_db.insert_detection_request(detections, detection_count, latency_ms) -> int | None` (was `-> None`). It already fetches the new row's id internally (`RETURNING id`) to link `detections` rows — this task makes it return that same id instead of discarding it, since `insert_detection_embedding()` needs it to satisfy `detection_embeddings`' foreign key. Returns `None` when `get_conn()` yields `None` (no `POSTGRES_DSN` configured), matching every other function's no-op convention.

**Depends on:** Task 1, Task 2.

- [ ] **Step 1: Write the failing integration tests**

`tests/test_vision_db_integration.py`'s docstring says these tests do NOT require ultralytics/torch — keep that true here too: test the insert/fetch round trip with a hand-built fake embedding, not a real `embed()` call. (The real seeding path, which does call `embed()`, is covered separately in Task 7's extension to `tests/test_vision_real_inference.py`, mirroring how `seed_reference_detections_if_empty()` was handled originally.)

Change the `_clean_state` fixture's `TRUNCATE` line from:

```python
            cur.execute(
                "TRUNCATE detection_requests, detections, reference_detections RESTART IDENTITY CASCADE"
            )
```

to:

```python
            cur.execute(
                "TRUNCATE detection_requests, detections, reference_detections, "
                "detection_embeddings, reference_embeddings RESTART IDENTITY CASCADE"
            )
```

Add at the end of the file:

```python
def test_insert_detection_request_returns_request_id():
    detections = [_FakeDetection("person", 0.92, [10.0, 20.0, 100.0, 200.0])]

    request_id = vision_db.insert_detection_request(
        detections, detection_count=1, latency_ms=50.0
    )

    assert isinstance(request_id, int)


def test_insert_and_fetch_embedding_roundtrips():
    detections = [_FakeDetection("person", 0.92, [10.0, 20.0, 100.0, 200.0])]
    request_id = vision_db.insert_detection_request(
        detections, detection_count=1, latency_ms=50.0
    )
    fake_embedding = [0.1, 0.2, 0.3]

    vision_db.insert_detection_embedding(request_id, fake_embedding)

    recent = vision_db.fetch_recent_embeddings(window=10)

    assert recent == [fake_embedding]


def test_fetch_reference_embeddings_empty_by_default():
    embeddings = vision_db.fetch_reference_embeddings()

    assert embeddings == []
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose up -d postgres
sleep 5
docker compose exec -T postgres psql -U veille -d veille < sql/init.sql
export POSTGRES_DSN='postgresql://veille:veille@localhost:5432/veille'
.venv/bin/python -m pytest tests/test_vision_db_integration.py -v
```

Expected: `test_insert_detection_request_returns_request_id` FAILs (`assert isinstance(None, int)` — current function returns `None`); the two new embedding tests FAIL with `AttributeError` (`insert_detection_embedding`/`fetch_recent_embeddings`/`fetch_reference_embeddings` don't exist yet).

- [ ] **Step 3: Update `app/vision_db.py`**

Change `insert_detection_request()` from:

```python
def insert_detection_request(
    detections: list, detection_count: int, latency_ms: float
) -> None:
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
```

to:

```python
def insert_detection_request(
    detections: list, detection_count: int, latency_ms: float
) -> int | None:
    with get_conn() as conn:
        if conn is None:
            return None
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
            return request_id
```

Add at the end of the file:

```python
def insert_detection_embedding(request_id: int, embedding: list[float]) -> None:
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO detection_embeddings (request_id, embedding) VALUES (%s, %s)",
                (request_id, embedding),
            )


def fetch_recent_embeddings(window: int) -> list[list[float]]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                """SELECT de.embedding
                   FROM detection_embeddings de
                   JOIN detection_requests dr ON dr.id = de.request_id
                   ORDER BY dr.ts DESC
                   LIMIT %s""",
                (window,),
            )
            return [list(row[0]) for row in cur.fetchall()]


def fetch_reference_embeddings() -> list[list[float]]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT embedding FROM reference_embeddings")
            return [list(row[0]) for row in cur.fetchall()]


def seed_reference_embeddings_if_empty():
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM reference_embeddings")
            if cur.fetchone()[0] > 0:
                return
            from ultralytics import ASSETS

            from app.vision_model import embed

            image_paths = sorted(ASSETS.glob("*.jpg"))
            rows = [
                (image_path.name, embed(str(image_path))) for image_path in image_paths
            ]
            cur.executemany(
                "INSERT INTO reference_embeddings (image_name, embedding) VALUES (%s, %s)",
                rows,
            )
            print(
                f"Seeded {len(rows)} reference embeddings from {len(image_paths)} bundled images"
            )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
.venv/bin/python -m pytest tests/test_vision_db_integration.py -v
```

Expected: 5 passed (2 existing + 3 new).

- [ ] **Step 5: Clean up and commit**

```bash
docker compose down -v
unset POSTGRES_DSN
git add app/vision_db.py tests/test_vision_db_integration.py
git commit -m "feat: add vision database access layer for embeddings"
```

---

### Task 4: Wire embeddings into the vision API

**Files:**

- Modify: `app/vision_main.py`
- Test: `tests/test_vision_api.py`

**Interfaces:**

- Consumes: `app.vision_model.embed` (Task 1), `app.vision_db.insert_detection_embedding`/`seed_reference_embeddings_if_empty` (Task 3), `app.vision_db.insert_detection_request` returning `int | None` (Task 3's interface change).

**Depends on:** Task 1, Task 3.

- [ ] **Step 1: Write the failing tests**

Replace `tests/test_vision_api.py`'s full content with:

```python
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.vision_main import app
from app.vision_model import Detection


@pytest.fixture
def client():
    with (
        patch("app.vision_main.vision_db.seed_reference_detections_if_empty"),
        patch("app.vision_main.vision_db.seed_reference_embeddings_if_empty"),
        patch("app.vision_main.require_task_type"),
    ):
        with TestClient(app) as c:
            yield c


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    from app.vision_main import limiter

    limiter.reset()
    yield


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_returns_detections(client):
    fake_detections = [Detection("person", 0.92, [10.0, 20.0, 100.0, 200.0])]
    with (
        patch("app.vision_main.detect", return_value=fake_detections),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
    ):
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
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
    ):
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    assert resp.status_code == 200
    assert resp.json()["detections"] == []


def test_predict_persists_embedding_when_request_id_present(client):
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
        patch(
            "app.vision_main.vision_db.insert_detection_request", return_value=42
        ),
        patch("app.vision_main.vision_db.insert_detection_embedding") as mock_insert,
    ):
        client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    mock_insert.assert_called_once_with(42, [0.1, 0.2, 0.3])


def test_predict_skips_embedding_insert_when_no_request_id(client):
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
        patch(
            "app.vision_main.vision_db.insert_detection_request", return_value=None
        ),
        patch("app.vision_main.vision_db.insert_detection_embedding") as mock_insert,
    ):
        client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    mock_insert.assert_not_called()


def test_metrics_exposes_detection_counters(client):
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
    ):
        client.post("/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "detection_requests_total" in resp.text
    assert "detection_latency_seconds" in resp.text


def test_predict_rate_limited_after_ten_requests_per_minute(client):
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
    ):
        for _ in range(10):
            resp = client.post(
                "/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")}
            )
            assert resp.status_code == 200
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")}
        )
    assert resp.status_code == 429


def test_lifespan_fails_fast_on_task_type_mismatch():
    with patch(
        "app.vision_main.require_task_type", side_effect=RuntimeError("mismatch")
    ):
        with pytest.raises(RuntimeError, match="mismatch"):
            with TestClient(app):
                pass
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_vision_api.py -v`
Expected: FAIL — `test_predict_returns_detections` etc. error because `app.vision_main.embed` doesn't exist as a patch target yet (`embed` isn't imported into `app/vision_main.py`); `test_predict_persists_embedding_when_request_id_present`/`test_predict_skips_embedding_insert_when_no_request_id` fail similarly plus `insert_detection_embedding` not existing as an attribute to patch (it does exist as of Task 3, but isn't called from `vision_main.py` yet, so the mock assertions fail).

- [ ] **Step 3: Update `app/vision_main.py`**

Change the imports:

```python
import app.db as db
import app.vision_db as vision_db
from app.config import require_task_type
from app.vision_model import detect
```

to:

```python
import app.db as db
import app.vision_db as vision_db
from app.config import require_task_type
from app.vision_model import detect, embed
```

Change the `lifespan`:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    require_task_type("object_detection")
    db.init_pool()
    vision_db.seed_reference_detections_if_empty()
    yield
```

to:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    require_task_type("object_detection")
    db.init_pool()
    vision_db.seed_reference_detections_if_empty()
    vision_db.seed_reference_embeddings_if_empty()
    yield
```

Change the `/predict` handler:

```python
@app.post("/predict")
@limiter.limit("10/minute")
def predict(request: Request, file: UploadFile = File(...)):
    t0 = time.perf_counter()
    suffix = pathlib.Path(file.filename or "image.jpg").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(file.file.read())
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

to:

```python
@app.post("/predict")
@limiter.limit("10/minute")
def predict(request: Request, file: UploadFile = File(...)):
    t0 = time.perf_counter()
    suffix = pathlib.Path(file.filename or "image.jpg").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(file.file.read())
        tmp.flush()
        detections = detect(tmp.name)
        embedding = embed(tmp.name)
    latency_s = time.perf_counter() - t0
    latency_ms = round(latency_s * 1000, 3)

    request_id = vision_db.insert_detection_request(
        detections, len(detections), latency_ms
    )
    if request_id is not None:
        vision_db.insert_detection_embedding(request_id, embedding)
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
Expected: 8 passed.

- [ ] **Step 5: Run the full non-integration suite to confirm no regressions**

Run: `.venv/bin/python -m pytest tests/ -k "not integration" -v`
Expected: all passing.

- [ ] **Step 6: Commit**

```bash
git add app/vision_main.py tests/test_vision_api.py
git commit -m "feat: compute and persist embeddings on every vision /predict request"
```

---

### Task 5: Embedding similarity drift check

**Files:**

- Modify: `drift/vision_detector.py`
- Test: `tests/test_vision_drift.py`

**Interfaces:**

- Consumes: `app.vision_db.fetch_recent_embeddings`/`fetch_reference_embeddings` (Task 3).
- Produces: no new public interface — extends `drift.vision_detector.check_drift()`'s existing behavior with a fourth check.

**Depends on:** Task 3.

- [ ] **Step 1: Write the failing tests**

In `tests/test_vision_drift.py`, change the `_patched` helper from:

```python
@contextmanager
def _patched(recent, reference):
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_recent_detection_stats",
                return_value=recent,
            )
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
```

to:

```python
_REFERENCE_EMBEDDINGS = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]]


@contextmanager
def _patched(recent, reference, recent_embeddings=None, reference_embeddings=None):
    if reference_embeddings is None:
        reference_embeddings = _REFERENCE_EMBEDDINGS
    if recent_embeddings is None:
        recent_embeddings = reference_embeddings
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_recent_detection_stats",
                return_value=recent,
            )
        )
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_reference_detection_stats",
                return_value=reference,
            )
        )
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_recent_embeddings",
                return_value=recent_embeddings,
            )
        )
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_reference_embeddings",
                return_value=reference_embeddings,
            )
        )
        mock_alert = stack.enter_context(patch("drift.vision_detector.insert_alert"))
        stack.enter_context(patch("drift.vision_detector.insert_drift_scores"))
        stack.enter_context(patch("drift.vision_detector.prune_drift_scores"))
        mock_touch = stack.enter_context(patch("drift.vision_detector.touch_alert"))
        yield mock_alert, mock_touch
```

(Defaulting `recent_embeddings` to match `reference_embeddings` means every existing test — which doesn't pass these new args — gets a "no embedding drift" baseline automatically, so their existing assertions keep holding.)

Add at the end of the file:

```python
def test_no_embedding_drift_when_similar_to_reference():
    recent = [
        {"detection_count": 3, "confidences": [0.9], "class_names": ["person"]}
        for _ in range(20)
    ]
    # Alternates between the reference's own two embedding vectors, rather
    # than repeating just one of them -- with only 2 reference images, KS is
    # highly sensitive to sample support (verified: repeating a single
    # matching vector 20 times gives KS=0.5, over threshold, a false
    # positive), the same lesson test_no_drift_when_similar_to_reference
    # above already had to apply for detection_count. Alternating between
    # both reference points matches the reference's own empirical
    # distribution shape and gives KS=0.0 (verified).
    similar_embeddings = [_REFERENCE_EMBEDDINGS[0], _REFERENCE_EMBEDDINGS[1]] * 10
    with _patched(recent, _REFERENCE, recent_embeddings=similar_embeddings) as (
        mock_alert,
        _mock_touch,
    ):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "embedding_drift" not in alert_types


def test_embedding_drift_fires_on_shifted_vectors():
    recent = [
        {"detection_count": 3, "confidences": [0.9], "class_names": ["person"]}
        for _ in range(20)
    ]
    # Orthogonal to the reference centroid -- verified KS=1.0 (maximally
    # different), comfortably over the 0.3 threshold.
    shifted_embeddings = [[0.0, 1.0, 0.0]] * 20
    with _patched(recent, _REFERENCE, recent_embeddings=shifted_embeddings) as (
        mock_alert,
        _mock_touch,
    ):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "embedding_drift" in alert_types
```

Both assertions were verified against the real `ks_2samp`/cosine-similarity computation before writing this plan (not just hand-reasoned) — `similar_embeddings` gives `KS=0.0`, `shifted_embeddings` gives `KS=1.0`. If a future scipy/numpy version changes this, the same numeric-tuning approach that caught real bugs in this project's earlier drift-detector work applies: adjust the vectors, keeping `similar_embeddings` genuinely matching the reference's own distribution shape and `shifted_embeddings` genuinely far from it.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_vision_drift.py -v`
Expected: FAIL — existing tests error because `drift.vision_detector.fetch_recent_embeddings`/`fetch_reference_embeddings` don't exist yet as patch targets; the two new tests fail the same way.

- [ ] **Step 3: Update `drift/vision_detector.py`**

Change the import block:

```python
from app.vision_db import fetch_recent_detection_stats, fetch_reference_detection_stats
```

to:

```python
from app.vision_db import (
    fetch_recent_detection_stats,
    fetch_recent_embeddings,
    fetch_reference_detection_stats,
    fetch_reference_embeddings,
)
```

Add this helper immediately after the `_fire_alert` function:

```python
def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
```

In `check_drift()`, add this block immediately after the existing class-distribution-drift block and before `insert_drift_scores(scores)`:

```python
    # --- embedding similarity drift (KS test on similarity-to-centroid) ---
    reference_embeddings = fetch_reference_embeddings()
    recent_embeddings = fetch_recent_embeddings(DRIFT_WINDOW)
    if reference_embeddings and recent_embeddings:
        ref_array = np.array(reference_embeddings)
        centroid = ref_array.mean(axis=0)
        ref_similarities = np.array(
            [_cosine_similarity(v, centroid) for v in ref_array]
        )
        rec_similarities = np.array(
            [_cosine_similarity(np.array(v), centroid) for v in recent_embeddings]
        )
        ks_stat, _ = ks_2samp(rec_similarities, ref_similarities)
        scores["ks_embedding_similarity"] = round(float(ks_stat), 6)
        if ks_stat > DRIFT_KS_THRESHOLD:
            _fire_alert("embedding_drift", None, float(ks_stat), DRIFT_KS_THRESHOLD)
            alerts_fired.append("embedding_drift")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_vision_drift.py -v`
Expected: 7 passed (5 existing + 2 new).

- [ ] **Step 5: Run the full non-integration suite**

Run: `.venv/bin/python -m pytest tests/ -k "not integration" -v`
Expected: all passing.

- [ ] **Step 6: Commit**

```bash
git add drift/vision_detector.py tests/test_vision_drift.py
git commit -m "feat: add embedding similarity drift check to the vision detector"
```

---

### Task 6: Grafana panel for embedding drift

**Files:**

- Modify: `grafana/provisioning/dashboards-vision/veille-vision.json`

**Interfaces:** None — provisioning only.

**Depends on:** Task 5 (the `ks_embedding_similarity` metric name must match).

- [ ] **Step 1: Add the new panel**

In `grafana/provisioning/dashboards-vision/veille-vision.json`, the panels array currently has an empty grid cell at `x: 12, y: 24` (panel id 8, "Detection Drift Scores (Chi-squared)", occupies `x: 0, y: 24`; nothing occupies `x: 12, y: 24`). Insert this new panel object into the `panels` array, immediately before the `"id": 6` ("Active Alerts") panel object:

```json
    {
      "id": 9,
      "title": "Embedding Similarity Drift (KS)",
      "type": "timeseries",
      "gridPos": { "h": 8, "w": 12, "x": 12, "y": 24 },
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
          "rawSql": "SELECT ts AS time, score AS ks_embedding_similarity\nFROM drift_scores\nWHERE $__timeFilter(ts) AND metric_name = 'ks_embedding_similarity'\nORDER BY ts",
          "rawQuery": true,
          "format": "time_series"
        }
      ]
    },
```

- [ ] **Step 2: Validate the JSON**

```bash
python3 -c "import json; json.load(open('grafana/provisioning/dashboards-vision/veille-vision.json'))" && echo "valid JSON"
```

Expected: `valid JSON`.

- [ ] **Step 3: Commit**

```bash
git add grafana/provisioning/dashboards-vision/veille-vision.json
git commit -m "feat: add embedding similarity drift panel to the vision dashboard"
```

---

### Task 7: Real-inference test and end-to-end Docker verification

**Files:**

- Modify: `tests/test_vision_real_inference.py`

**Interfaces:** None — test/verification only.

**Depends on:** Tasks 1, 3, 4, 5 (exercises the whole feature together).

- [ ] **Step 1: Add the real-inference test for `embed()`**

Add to `tests/test_vision_real_inference.py`, at the end of the file:

```python
def test_embed_runs_real_inference_on_bundled_image():
    from ultralytics import ASSETS

    from app import vision_model

    vision_model._embedder = None

    bus_jpg = ASSETS / "bus.jpg"
    embedding = vision_model.embed(str(bus_jpg))

    assert isinstance(embedding, list)
    assert len(embedding) == 512
    assert all(isinstance(x, float) for x in embedding)
```

- [ ] **Step 2: Run it locally (requires `requirements-vision.txt` installed)**

```bash
.venv/bin/python -m pytest tests/test_vision_real_inference.py -v
```

Expected: 2 passed (the existing `detect()` real-inference test + the new `embed()` one). First run downloads ResNet18's pretrained weights (~45MB) into torch's cache dir — expect a delay on first run only.

- [ ] **Step 3: Commit the test addition**

```bash
git add tests/test_vision_real_inference.py
git commit -m "test: add real-inference coverage for the embedding model"
```

- [ ] **Step 4: Build and verify the full vision stack end-to-end**

Known environment note: this dev machine may have an unrelated pre-existing container bound to host ports 8000/3000 — if so, temporarily remap ports in a local, uncommitted `docker-compose.yml` edit for this verification only, then revert before moving on (same pattern used throughout this project's history).

```bash
cp .env.example .env
docker compose --profile vision up -d --build
```

Wait for `app-vision` to report healthy (first startup downloads `yolov8n.pt`, builds Matplotlib's font cache, and downloads ResNet18's weights — can take 60-120s):

```bash
i=0; until curl -s -m 2 http://localhost:8000/health | grep -q ok; do i=$((i+1)); if [ $i -gt 40 ]; then echo TIMEOUT; docker compose --profile vision logs app-vision --tail 50; break; fi; sleep 3; done
curl -s http://localhost:8000/health
```

Expected: `{"status":"ok"}`.

- [ ] **Step 5: Send a real prediction and confirm both tables get populated**

```bash
.venv/bin/python -c "from ultralytics import ASSETS; import shutil; shutil.copy(ASSETS / 'bus.jpg', '/tmp/veille-test.jpg')"
curl -s -X POST http://localhost:8000/predict -F "file=@/tmp/veille-test.jpg"
docker compose --profile vision exec postgres psql -U veille -c "SELECT COUNT(*) FROM detection_embeddings;"
docker compose --profile vision exec postgres psql -U veille -c "SELECT COUNT(*) FROM reference_embeddings;"
```

Expected: `/predict` returns a JSON body with `detections`; `detection_embeddings` shows at least 1 row; `reference_embeddings` shows 2 rows (seeded from the two bundled `ultralytics.ASSETS` images at startup).

- [ ] **Step 6: Confirm `appuser` can write torch's weight cache**

```bash
docker compose --profile vision exec app-vision sh -c 'ls -la $(python -c "import torch; print(torch.hub.get_dir())")/checkpoints/'
```

(`python`, not `python3` — matches `Dockerfile.vision`'s own `HEALTHCHECK` command, already proven to resolve correctly in this exact image.)

Expected: `resnet18-*.pth` listed, owned by `appuser` — confirms no `Dockerfile.vision` permission fix is needed (unlike YOLO's `yolov8n.pt`, torchvision's weights download to `$HOME/.cache/torch`, which `adduser` already gives `appuser` ownership of, not the `/app` working directory `yolov8n.pt` needed the earlier `chown` fix for). If this step fails with a permission error, `Dockerfile.vision` needs the equivalent fix applied to torch's cache directory — stop and report this rather than guessing at a fix.

- [ ] **Step 7: Confirm the drift job picks up the new check**

```bash
docker compose --profile vision logs drift-vision --tail 30
```

Expected: at least one `"event": "drift_check"` JSON log line whose `"scores"` object includes an `"ks_embedding_similarity"` key (the drift job runs immediately on startup, so this should appear without waiting for `DRIFT_INTERVAL_SECONDS`).

- [ ] **Step 8: Clean up**

```bash
docker compose --profile vision down -v
rm .env /tmp/veille-test.jpg
```

If a local `docker-compose.yml` port remap was used for this verification, confirm it's reverted: `git diff docker-compose.yml` should show no output before continuing.

---

### Task 8: Update CLAUDE.md and README.md

**Files:**

- Modify: `CLAUDE.md`
- Modify: `README.md`

**Interfaces:** None — documentation only.

**Depends on:** Tasks 1-7.

- [ ] **Step 1: Add a new roadmap entry to `CLAUDE.md`**

In `## Roadmap notes`, add a new bullet immediately after the `- ~~**Tabular regression adapter**~~ ✅` bullet (before `- Both share a **task-type adapter** architecture...`):

```markdown
- ~~**Embeddings-based drift for the vision adapter**~~ ✅ — the last
  item on the "Platform generalization" list, per
  `docs/superpowers/specs/2026-08-09-vision-embeddings-drift-design.md`.
  A pretrained `torchvision` ResNet18 (classification head removed)
  computes one whole-image embedding per `/predict` request in
  `app-vision` — the one place in the pipeline that already has torch
  loaded — needing no new dependency (`torchvision`/`pillow` are already
  installed transitively via `ultralytics`). Embeddings are stored as
  plain Postgres `FLOAT[]` arrays in two new, purely additive tables
  (`detection_embeddings`, `reference_embeddings`) — deliberately not a
  vector store or `pgvector`, since the reference/window sizes here are
  far too small to need indexed similarity search. `drift-vision` stays
  exactly as torch-free as it was before this: it reduces every embedding
  to a scalar (cosine similarity to the reference centroid) and reuses
  the same `ks_2samp` primitive already used by every other drift check
  in this codebase, rather than implementing a genuine multivariate
  two-sample test from scratch. New metric `ks_embedding_similarity`, new
  alert type `embedding_drift`, new Grafana panel — all following the
  existing naming/dashboard conventions exactly. One existing function's
  return type changed as part of this work:
  `vision_db.insert_detection_request()` now returns the new row's id
  (previously discarded) so the embedding insert can satisfy its foreign
  key.
```

- [ ] **Step 2: Remove the now-done item from `CLAUDE.md`'s "Next steps" section**

In `## Next steps — ideas to enhance or extend this project`, remove the entire **Platform generalization** subsection (its one remaining bullet — embeddings-based drift — is now done, documented in Step 1 instead; the third-adapter bullet under this heading was already removed in the previous roadmap item). Leave the **Infrastructure / deploy** subsection (Oracle VM secrets, `Dockerfile.vision` CI coverage) untouched — both remain open.

- [ ] **Step 3: Update `README.md`'s "Object detection" section**

In the "### Object detection" section, after the existing `curl`/response example, add:

```markdown
Each request also computes a whole-image embedding (a pretrained
`torchvision` ResNet18, classification head removed), stored alongside
the detection results. The drift job compares recent embeddings against a
small reference set to catch visual distribution shift the output-level
stats (detection count, confidence, class mix) can't see on their own.
```

- [ ] **Step 4: Update `README.md`'s Roadmap section**

Add to the "Done" list:

```markdown
- [x] Embeddings-based drift detection for the object detection adapter
```

Remove the "Embeddings-based drift detection..." bullet from "Next steps" (only "Configure the Oracle VM deploy secrets" remains there now).

- [ ] **Step 5: Review the diff for coherence**

```bash
git diff CLAUDE.md README.md
```

Read through both diffs — no automated check beyond the Trunk pre-commit hook that runs on commit.

- [ ] **Step 6: Commit**

```bash
git add CLAUDE.md README.md
git commit -m "docs: record embeddings-based vision drift detection in CLAUDE.md and README.md"
```
