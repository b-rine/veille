# Hardening Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship six small, independent hardening fixes deferred from the object detection adapter's final review and post-merge follow-up — a detections index, idempotent deploy DDL, vision rate limiting, a narrower Dockerfile permission, startup task_type validation, and profile-gated Grafana dashboards.

**Architecture:** No new subsystems — each task is a targeted fix to existing code, following patterns the codebase already established elsewhere (tabular's rate limiter, tabular's fail-fast startup checks, the existing `app`/`app-vision` Compose profile split). Full rationale in `docs/superpowers/specs/2026-08-06-hardening-pass-design.md`.

**Tech Stack:** FastAPI, slowapi, psycopg2/Postgres, Docker Compose profiles, Grafana provisioning-as-code.

## Global Constraints

- Every modified Python/Dockerfile/YAML/Markdown file must pass the existing pre-commit Trunk hook.
- Configuring real Oracle VM deploy secrets and adding `Dockerfile.vision`/`Dockerfile.vision-drift` to CI's `build` job are explicitly out of scope for this plan (per the spec's own Out of Scope section).
- New Docker Compose services (`grafana-tabular`/`grafana-vision` in Task 6) must follow the existing `profiles: [tabular]`/`profiles: [vision]` pattern already used by `app`/`app-vision`/`drift`/`drift-vision` — mutually exclusive, never both active by default.
- `sql/init.sql` stays fully idempotent — every statement is `CREATE TABLE IF NOT EXISTS` or `CREATE INDEX IF NOT EXISTS`; this plan adds no exceptions to that.

---

### Task 1: Index on `detections.request_id`

**Files:**

- Modify: `sql/init.sql`

**Interfaces:** None — pure DDL addition. No application code changes; `app/vision_db.py`'s existing `fetch_recent_detection_stats()` query (`WHERE request_id = ANY(%s)`) benefits automatically.

- [ ] **Step 1: Add the index statement**

In `sql/init.sql`, immediately after the `detections` table's closing `);` and before the `-- Reference distribution...` comment, add:

```sql
CREATE INDEX IF NOT EXISTS idx_detections_request_id ON detections(request_id);
```

- [ ] **Step 2: Verify the DDL applies cleanly**

```bash
docker run --rm -d --name veille-index-check -e POSTGRES_DB=veille -e POSTGRES_USER=veille -e POSTGRES_PASSWORD=veille -v "$(pwd)/sql/init.sql:/docker-entrypoint-initdb.d/init.sql" postgres:15-alpine
sleep 5
docker exec veille-index-check psql -U veille -c "\d detections"
docker rm -f veille-index-check
```

Expected: the `\d detections` output includes an `Indexes:` section listing `idx_detections_request_id` (btree, request_id).

- [ ] **Step 3: Verify idempotency**

```bash
docker run --rm -d --name veille-index-check2 -e POSTGRES_DB=veille -e POSTGRES_USER=veille -e POSTGRES_PASSWORD=veille postgres:15-alpine
sleep 5
docker cp sql/init.sql veille-index-check2:/tmp/init.sql
docker exec veille-index-check2 psql -U veille -f /tmp/init.sql
docker exec veille-index-check2 psql -U veille -f /tmp/init.sql
docker rm -f veille-index-check2
```

Expected: the second run prints `NOTICE: relation "..." already exists, skipping` for every table and the new index, no errors, exit code 0.

- [ ] **Step 4: Commit**

```bash
git add sql/init.sql
git commit -m "feat: add index on detections.request_id"
```

---

### Task 2: Idempotent schema re-apply on every deploy

**Files:**

- Modify: `deploy.sh`
- Modify: `.github/workflows/ci.yml`

**Interfaces:** None — shell/YAML changes only, no code interfaces.

**Depends on:** Task 1 (not a hard dependency, but lands after so this task's verification also exercises the new index).

- [ ] **Step 1: Add the re-apply step to `deploy.sh`**

At the end of `deploy.sh`, after:

```bash
echo "==> Starting stack"
ssh "$REMOTE" "cd $REMOTE_PATH && docker compose up --build -d"
```

add:

```bash
echo "==> Applying schema (idempotent — safe to re-run)"
ssh "$REMOTE" "cd $REMOTE_PATH && docker compose exec -T postgres psql -U veille -d veille < sql/init.sql"
```

- [ ] **Step 2: Add the same step to CI's `deploy` job**

In `.github/workflows/ci.yml`, the `deploy` job's script block currently reads:

```yaml
script: |
  cd ~/veille
  git pull
  docker compose --profile tabular pull
  docker compose --profile tabular up -d --no-build
```

Change to:

```yaml
script: |
  cd ~/veille
  git pull
  docker compose --profile tabular pull
  docker compose --profile tabular up -d --no-build
  docker compose exec -T postgres psql -U veille -d veille < sql/init.sql
```

- [ ] **Step 3: Verify the new command works against the local dev stack**

```bash
bash -n deploy.sh
```

Expected: no output (syntax OK).

```bash
docker compose up -d postgres
sleep 5
docker compose exec -T postgres psql -U veille -d veille < sql/init.sql
docker compose exec -T postgres psql -U veille -d veille < sql/init.sql
docker compose down -v
```

Expected: both runs succeed; the second run's output is all `NOTICE: relation "..." already exists, skipping` lines, exit code 0.

- [ ] **Step 4: Commit**

```bash
git add deploy.sh .github/workflows/ci.yml
git commit -m "feat: re-apply schema idempotently on every deploy"
```

---

### Task 3: Rate limiting on vision's `/predict`

**Files:**

- Modify: `app/vision_main.py`
- Modify: `requirements-vision.txt`
- Test: `tests/test_vision_api.py`

**Interfaces:**

- Produces: `app.vision_main.limiter` (module-level `slowapi.Limiter` instance) — Task 3's own test needs it for `.reset()`; no other task depends on it.

- [ ] **Step 1: Add `slowapi` to `requirements-vision.txt`**

Add `slowapi==0.1.9` (same pin as `requirements.txt`) as a new line. Full resulting file:

```text
fastapi==0.138.1
uvicorn[standard]==0.49.0
psycopg2-binary==2.9.10
scipy==1.13.1
apscheduler==3.10.4
prometheus-client==0.25.0
python-multipart==0.0.32
ultralytics==8.4.114
PyYAML==6.0.2
slowapi==0.1.9
```

- [ ] **Step 2: Install it locally**

```bash
.venv/bin/pip install slowapi==0.1.9
```

- [ ] **Step 3: Write the failing tests**

Add to `tests/test_vision_api.py`, right after the existing `client` fixture:

```python
@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    from app.vision_main import limiter

    limiter.reset()
    yield
```

And at the end of the file:

```python
def test_predict_rate_limited_after_ten_requests_per_minute(client):
    with patch("app.vision_main.detect", return_value=[]):
        for _ in range(10):
            resp = client.post(
                "/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")}
            )
            assert resp.status_code == 200
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")}
        )
    assert resp.status_code == 429
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_vision_api.py -v`
Expected: FAIL at collection/fixture time with `ImportError: cannot import name 'limiter' from 'app.vision_main'` (doesn't exist yet).

- [ ] **Step 5: Wire up the limiter in `app/vision_main.py`**

Full new file content:

```python
import pathlib
import tempfile
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Request, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import app.db as db
import app.vision_db as vision_db
from app.vision_model import detect

DETECTION_REQUESTS = Counter(
    "detection_requests_total", "Total object detection requests"
)
DETECTION_LATENCY = Histogram(
    "detection_latency_seconds", "Object detection request latency in seconds"
)
limiter = Limiter(key_func=get_remote_address)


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
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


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

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_vision_api.py -v`
Expected: 5 passed (4 existing + the new rate-limit test).

- [ ] **Step 7: Run the full non-integration suite to confirm no regressions**

Run: `.venv/bin/python -m pytest tests/ -k "not integration" -v`
Expected: all passing.

- [ ] **Step 8: Commit**

```bash
git add app/vision_main.py requirements-vision.txt tests/test_vision_api.py
git commit -m "feat: rate limit vision's /predict endpoint"
```

---

### Task 4: Narrow `Dockerfile.vision`'s `chown` scope

**Files:**

- Modify: `Dockerfile.vision`

**Interfaces:** None.

**Depends on:** none.

- [ ] **Step 1: Make the change**

In `Dockerfile.vision`, change:

```dockerfile
RUN adduser --disabled-password --gecos '' appuser \
    && chown -R appuser:appuser /app
USER appuser
```

to:

```dockerfile
RUN adduser --disabled-password --gecos '' appuser \
    && chown appuser:appuser /app
USER appuser
```

(Drop `-R`.)

- [ ] **Step 2: Rebuild and verify the vision stack still starts**

```bash
docker compose --profile vision build app-vision
cp .env.example .env
docker compose --profile vision up -d
```

Wait for `app-vision` to report healthy (first startup downloads `yolov8n.pt` and builds Matplotlib's font cache — can take ~60-90s):

```bash
i=0; until curl -s -m 2 http://localhost:8000/health | grep -q ok; do i=$((i+1)); if [ $i -gt 40 ]; then echo TIMEOUT; docker compose --profile vision logs app-vision --tail 50; break; fi; sleep 3; done
curl -s http://localhost:8000/health
```

Expected: `{"status":"ok"}` — confirms `appuser` could still write `yolov8n.pt` into `/app` despite the narrower `chown`.

- [ ] **Step 3: Confirm the fix actually narrowed the scope**

```bash
docker compose --profile vision exec app-vision ls -ld /app /app/app /app/models /app/drift
```

Expected: `/app` is owned by `appuser`; `/app/app`, `/app/models`, `/app/drift` are owned by `root` (unchanged from the `COPY` steps) — proves the fix isn't just "still works by coincidence."

- [ ] **Step 4: Clean up**

```bash
docker compose --profile vision down -v
rm .env
```

- [ ] **Step 5: Commit**

```bash
git add Dockerfile.vision
git commit -m "fix: narrow Dockerfile.vision's chown to /app only, not recursive"
```

---

### Task 5: Startup validation — `ACTIVE_MODEL`'s `task_type` matches the running adapter

**Files:**

- Modify: `app/config.py`
- Modify: `app/model.py`
- Modify: `app/vision_main.py`
- Test: `tests/test_config.py`
- Test: `tests/test_model.py`
- Test: `tests/test_vision_api.py`

**Interfaces:**

- Produces: `app.config.require_task_type(expected: str) -> ModelConfig` — calls `get_config()`, raises `RuntimeError` if `config.task_type != expected`, otherwise returns the config.
- Consumes: `app.config.get_config()`, `app.config.ACTIVE_MODEL` (existing). Also consumes `app/vision_main.py` as left by Task 3 (rate limiting already wired in) — this task adds the task_type check without disturbing that.

- [ ] **Step 1: Write the failing tests for `require_task_type()`**

Add to `tests/test_config.py`, after `test_get_config_caches_result`:

```python
def test_require_task_type_passes_on_match(tmp_path, monkeypatch):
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

    result = config.require_task_type("tabular_classification")

    assert result.task_type == "tabular_classification"


def test_require_task_type_raises_on_mismatch(tmp_path, monkeypatch):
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

    with pytest.raises(RuntimeError, match="task_type"):
        config.require_task_type("object_detection")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: both new tests FAIL with `AttributeError: module 'app.config' has no attribute 'require_task_type'`.

- [ ] **Step 3: Implement `require_task_type()` in `app/config.py`**

Add after `get_config()`:

```python
def require_task_type(expected: str) -> ModelConfig:
    config = get_config()
    if config.task_type != expected:
        raise RuntimeError(
            f"ACTIVE_MODEL={ACTIVE_MODEL!r} has task_type={config.task_type!r}, "
            f"but this app expects task_type={expected!r}"
        )
    return config
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: 7 passed (5 existing + 2 new).

- [ ] **Step 5: Write the failing test for `app/model.py`'s `warm_up()`**

`tests/test_model.py` currently has no `pytest` or `unittest.mock` imports. Change its top imports from:

```python
from app import model as model_service
from app.config import get_config
from app.schemas import PredictResponse
```

to:

```python
from unittest.mock import patch

import pytest

from app import model as model_service
from app.config import get_config
from app.schemas import PredictResponse
```

Add at the end of the file:

```python
def test_warm_up_fails_fast_on_task_type_mismatch():
    with patch(
        "app.model.require_task_type", side_effect=RuntimeError("mismatch")
    ) as mock_require:
        with pytest.raises(RuntimeError, match="mismatch"):
            model_service.warm_up()
        mock_require.assert_called_once_with("tabular_classification")
```

- [ ] **Step 6: Run tests to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_model.py -v`
Expected: FAIL with `AttributeError: <module 'app.model' ...> does not have the attribute 'require_task_type'` (patch target doesn't exist yet).

- [ ] **Step 7: Update `app/model.py`**

Change the import line:

```python
from app.config import get_config, model_path
```

to:

```python
from app.config import get_config, model_path, require_task_type
```

(`get_config` stays — `predict()` still needs it for `feature_names`/`class_names`.)

Change:

```python
def warm_up():
    """Force the model config and pickle to load now, rather than lazily on
    the first /predict request. Called at app startup so a typo'd
    ACTIVE_MODEL or a missing/corrupt model.pkl crashes the container at
    startup (visible in logs/orchestrator status) instead of surfacing as a
    500 on the first real request while /health reports green.
    """
    get_config()
    _load()
```

to:

```python
def warm_up():
    """Force the model config and pickle to load now, rather than lazily on
    the first /predict request. Called at app startup so a typo'd
    ACTIVE_MODEL, a task_type/adapter mismatch, or a missing/corrupt
    model.pkl crashes the container at startup (visible in logs/
    orchestrator status) instead of surfacing as a 500 on the first real
    request while /health reports green.
    """
    require_task_type("tabular_classification")
    _load()
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_model.py -v`
Expected: 6 passed (5 existing + 1 new).

- [ ] **Step 9: Write the failing test for `app/vision_main.py`'s lifespan**

Add to `tests/test_vision_api.py`, at the end of the file:

```python
def test_lifespan_fails_fast_on_task_type_mismatch():
    with patch(
        "app.vision_main.require_task_type", side_effect=RuntimeError("mismatch")
    ):
        with pytest.raises(RuntimeError, match="mismatch"):
            with TestClient(app):
                pass
```

(This builds its own `TestClient(app)` directly rather than using the `client` fixture, so it can assert on the exception raised during startup before any request is made.)

- [ ] **Step 10: Run tests to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_vision_api.py -v`
Expected: FAIL with `AttributeError: <module 'app.vision_main' ...> does not have the attribute 'require_task_type'` (doesn't exist yet).

- [ ] **Step 11: Update `app/vision_main.py`**

Change the imports:

```python
import app.db as db
import app.vision_db as vision_db
from app.vision_model import detect
```

to:

```python
import app.db as db
import app.vision_db as vision_db
from app.config import require_task_type
from app.vision_model import detect
```

Change the lifespan:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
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
    yield
```

- [ ] **Step 12: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_vision_api.py -v`
Expected: 6 passed (4 original + Task 3's rate-limit test + this new test).

- [ ] **Step 13: Run the full non-integration suite**

Run: `.venv/bin/python -m pytest tests/ -k "not integration" -v`
Expected: all passing.

- [ ] **Step 14: Commit**

```bash
git add app/config.py app/model.py app/vision_main.py tests/test_config.py tests/test_model.py tests/test_vision_api.py
git commit -m "feat: validate ACTIVE_MODEL's task_type matches the running adapter at startup"
```

---

### Task 6: Split Grafana into profile-gated services

**Files:**

- Move: `grafana/provisioning/dashboards/veille.json` → `grafana/provisioning/dashboards-tabular/veille.json`
- Move: `grafana/provisioning/dashboards/veille-vision.json` → `grafana/provisioning/dashboards-vision/veille-vision.json`
- Create/move: `grafana/provisioning/dashboards-tabular/dashboard.yaml`, `grafana/provisioning/dashboards-vision/dashboard.yaml`
- Delete: `grafana/provisioning/dashboards/` (old shared directory)
- Modify: `docker-compose.yml`
- Modify: `README.md`

**Interfaces:** None — infrastructure/provisioning only.

**Depends on:** none.

- [ ] **Step 1: Restructure the dashboards directory**

```bash
mkdir -p grafana/provisioning/dashboards-tabular grafana/provisioning/dashboards-vision
git mv grafana/provisioning/dashboards/veille.json grafana/provisioning/dashboards-tabular/veille.json
git mv grafana/provisioning/dashboards/veille-vision.json grafana/provisioning/dashboards-vision/veille-vision.json
cp grafana/provisioning/dashboards/dashboard.yaml grafana/provisioning/dashboards-tabular/dashboard.yaml
git mv grafana/provisioning/dashboards/dashboard.yaml grafana/provisioning/dashboards-vision/dashboard.yaml
rmdir grafana/provisioning/dashboards
```

- [ ] **Step 2: Verify `dashboard.yaml`'s content needs no changes**

```bash
cat grafana/provisioning/dashboards-tabular/dashboard.yaml
cat grafana/provisioning/dashboards-vision/dashboard.yaml
```

Expected: both identical —

```yaml
apiVersion: 1
providers:
  - name: veille
    type: file
    options:
      path: /etc/grafana/provisioning/dashboards
```

(The in-container path stays `/etc/grafana/provisioning/dashboards` regardless of which host folder is mounted there — no edit needed. Two separate Grafana instances each loading their own copy of this file is fine; the `name: veille` doesn't need to be unique across instances.)

- [ ] **Step 3: Stage the moves and verify**

```bash
git add -A grafana/provisioning/
git status --short
```

Expected: renames detected for `veille.json`/`veille-vision.json`/the vision `dashboard.yaml`, plus a new file for the tabular `dashboard.yaml` copy.

- [ ] **Step 4: Replace the single `grafana` service in `docker-compose.yml`**

Replace:

```yaml
grafana:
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
    - ./grafana/provisioning:/etc/grafana/provisioning
  depends_on:
    - postgres
```

with:

```yaml
grafana-tabular:
  profiles: [tabular]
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
    - ./grafana/provisioning/dashboards-tabular:/etc/grafana/provisioning/dashboards
  depends_on:
    - postgres

grafana-vision:
  profiles: [vision]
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
    - ./grafana/provisioning/dashboards-vision:/etc/grafana/provisioning/dashboards
  depends_on:
    - postgres
```

- [ ] **Step 5: Verify the tabular profile provisions only its own dashboard**

```bash
cp .env.example .env
docker compose up -d
i=0; until curl -s -o /dev/null -w "%{http_code}" http://localhost:3000/api/health | grep -q 200; do i=$((i+1)); if [ $i -gt 20 ]; then echo TIMEOUT; break; fi; sleep 2; done
curl -s http://localhost:3000/api/search | python3 -m json.tool
docker compose down -v
rm .env
```

Expected: the search results list only the tabular dashboard (`uid: veille-main`), not `veille-vision`.

- [ ] **Step 6: Verify the vision profile provisions only its own dashboard**

```bash
cp .env.example .env
docker compose --profile vision up -d postgres grafana-vision
i=0; until curl -s -o /dev/null -w "%{http_code}" http://localhost:3000/api/health | grep -q 200; do i=$((i+1)); if [ $i -gt 20 ]; then echo TIMEOUT; break; fi; sleep 2; done
curl -s http://localhost:3000/api/search | python3 -m json.tool
docker compose --profile vision down -v
rm .env
```

Expected: the search results list only `veille-vision`, not `veille-main`.

- [ ] **Step 7: Update `README.md`'s Configuration table**

In the `POSTGRES_DB`/`POSTGRES_USER`/`POSTGRES_PASSWORD` rows' "Service" column, replace all three occurrences of `postgres, grafana, app, drift` with `postgres, grafana(-tabular/-vision), app(-vision), drift(-vision)`.

- [ ] **Step 8: Commit**

```bash
git add -A grafana/provisioning/ docker-compose.yml README.md
git commit -m "feat: split Grafana into tabular/vision profile-gated services"
```

---

### Task 7: Record the hardening pass in CLAUDE.md and README.md

**Files:**

- Modify: `CLAUDE.md`
- Modify: `README.md`

**Interfaces:** None — documentation only.

**Depends on:** Tasks 1-6 (documents what they built).

- [ ] **Step 1: Add a new roadmap entry to `CLAUDE.md`**

In `## Roadmap notes`, add a new bullet immediately after the existing `- ~~**Post-merge CI regressions from the object detection adapter**~~ ✅` bullet (before `- Both share a **task-type adapter** architecture...`):

```markdown
- ~~**Hardening pass**~~ ✅ — six independent fixes deferred from the
  object detection adapter's final review, done as one batched effort
  per `docs/superpowers/specs/2026-08-06-hardening-pass-design.md`:
  index on `detections.request_id`; idempotent `sql/init.sql` re-apply on
  every deploy (`deploy.sh` and CI's `deploy` job); rate limiting on
  vision's `/predict` (`10/minute`, vs. tabular's `30/minute` — reflects
  the real per-request cost difference); `Dockerfile.vision`'s `chown`
  narrowed from recursive to just `/app` itself (the only directory
  `ultralytics.YOLO()` actually needs to write into); a new
  `app.config.require_task_type()` helper, called from both
  `app/model.py`'s `warm_up()` and `app/vision_main.py`'s lifespan, so a
  misconfigured `ACTIVE_MODEL` (wrong task type for the running adapter)
  fails fast with a clear message instead of a low-level error deep
  inside model loading; and Grafana split into `grafana-tabular`/
  `grafana-vision` profile-gated services (mirroring `app`/`app-vision`),
  each mounting only its own dashboard folder, so the inactive profile's
  dashboard no longer shows up empty.
```

- [ ] **Step 2: Remove the now-done items from `CLAUDE.md`'s "Next steps" section**

In `## Next steps — ideas to enhance or extend this project`, remove these bullets entirely (now done, documented in Step 1 instead): the "Make new-table DDL idempotent..." bullet, "No rate limiting on vision's `/predict`...", "`Dockerfile.vision`'s `chown -R appuser:appuser /app`...", "No index on `detections.request_id`...", "No startup validation that `ACTIVE_MODEL`'s `task_type`...", and "Both Grafana dashboards are always provisioned...". Leave "Configure the Oracle VM deploy secrets", the `Dockerfile.vision` CI-coverage bullet, and both Platform generalization bullets untouched.

- [ ] **Step 3: Update `README.md`'s Roadmap section**

Add to the "Done" list:

```markdown
- [x] Index on `detections.request_id`
- [x] Idempotent schema re-apply on every deploy
- [x] Rate limiting on the object detection `/predict` endpoint
- [x] Startup validation that `ACTIVE_MODEL`'s `task_type` matches the running adapter
- [x] Split Grafana into profile-gated services (no more empty dashboard for the inactive profile)
```

Remove the four now-completed bullets from "Next steps" (keep "Configure the Oracle VM deploy secrets", "A third task-type adapter...", "Embeddings-based drift...").

- [ ] **Step 4: Review the diff for coherence**

```bash
git diff CLAUDE.md README.md
```

Read through both diffs — no automated check beyond the Trunk pre-commit hook that runs on commit.

- [ ] **Step 5: Commit**

```bash
git add CLAUDE.md README.md
git commit -m "docs: record the hardening pass in CLAUDE.md and README.md"
```
