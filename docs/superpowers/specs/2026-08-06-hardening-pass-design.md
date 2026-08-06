# Hardening Pass Design

Six small, independent fixes surfaced during the object detection adapter's
final whole-branch review and the post-merge follow-up, deferred at the
time as out of scope for that branch. Bundled into one pass since none
individually warrants a full spec/plan cycle, but batched here as one
cohesive design per `superpowers:brainstorming`'s decomposition guidance —
tracked separately from the two larger efforts on the roadmap (a third
task-type adapter, embeddings-based drift for vision), which each get their
own brainstorm → spec → plan cycle.

Explicitly out of scope for this pass: configuring the Oracle VM deploy
secrets, and adding `Dockerfile.vision` to CI's `build` job — both
deferred by the user.

## 1. Index on `detections.request_id`

`fetch_recent_detection_stats()` (`app/vision_db.py`) does
`WHERE request_id = ANY(%s)` against `detections`, with no index on that
FK column. Fine at portfolio-demo scale, but cheap to add now.

**Change:** append to `sql/init.sql`, immediately after the `detections`
table definition:

```sql
CREATE INDEX IF NOT EXISTS idx_detections_request_id ON detections(request_id);
```

## 2. Idempotent schema re-apply on every deploy

`sql/init.sql` only auto-runs via Postgres's `docker-entrypoint-initdb.d`
mechanism against an **empty** data directory. Any future schema addition
(like the object detection adapter's three new tables) silently doesn't
reach an already-deployed host with an existing `postgres_data` volume
until someone manually re-applies it. Since every statement in
`sql/init.sql` is already `CREATE TABLE IF NOT EXISTS` / (after item 1)
`CREATE INDEX IF NOT EXISTS`, re-running it is always safe.

**Change:** add a step to both deploy paths, immediately after the stack
starts:

```bash
docker compose exec -T postgres psql -U veille -d veille < sql/init.sql
```

- `deploy.sh`: after the existing `docker compose up --build -d` line.
- `.github/workflows/ci.yml`'s `deploy` job: after
  `docker compose --profile tabular up -d --no-build` in the SSH script.

## 3. Rate limiting on vision's `/predict`

`app/main.py`'s tabular `/predict` is rate-limited via `slowapi`
(`@limiter.limit("30/minute")`); `app/vision_main.py`'s vision `/predict`
has no limit at all, despite each request being real YOLO inference —
materially more expensive per-request than tabular's RandomForest call.

**Change:** mirror `app/main.py`'s exact wiring in `app/vision_main.py`:

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
...
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/predict")
@limiter.limit("10/minute")
def predict(request: Request, file: UploadFile = File(...)):
    ...
```

Limit is `10/minute` (vs. tabular's `30/minute`), reflecting the real
per-request cost difference. `slowapi==0.1.9` is in `requirements.txt`
(tabular) but not `requirements-vision.txt` — needs adding there too.

## 4. `Dockerfile.vision` — narrow the `chown` scope

`chown -R appuser:appuser /app` grants the non-root runtime user write
access to the entire committed source tree (`app/`, `models/`, `drift/`),
when the actual need is just the `/app` directory itself — the current
working directory `ultralytics.YOLO()` writes `yolov8n.pt` into on first
load.

**Change:** drop `-R`:

```dockerfile
RUN adduser --disabled-password --gecos '' appuser \
    && chown appuser:appuser /app
```

`appuser` can still write new files directly into `/app` (the weights
download target); the recursively-copied subdirectories stay root-owned
and world-readable, which is all running the code needs.

## 5. Startup validation: `ACTIVE_MODEL`'s `task_type` matches the running adapter

Misconfiguring `ACTIVE_MODEL` (e.g. `iris` under `app-vision`, or
`yolov8n` under `app`) currently fails with a low-level, confusing error
deep inside model loading rather than a clear diagnostic at startup.

**Change:** in each app's lifespan, assert the loaded config's `task_type`
matches what that app expects, raising immediately with a clear message
on mismatch — same fail-fast philosophy already used for missing
config/model files (`model_service.warm_up()` in tabular,
`drift/detector.py`'s `main()` calling `get_config()` before the
scheduler starts).

- `app/main.py`: assert `get_config().task_type == "tabular_classification"`.
- `app/vision_main.py`: assert `get_config().task_type == "object_detection"`.

Scoped to these two apps only (not `drift/detector.py` — the user
confirmed just the two API apps for this pass).

## 6. Split Grafana into profile-gated services

Both dashboards are always provisioned regardless of which Compose
profile is active — running `tabular` alone still shows an always-empty
"Veille — Vision Observability" dashboard in the Grafana UI. Fixed
properly, not worked around: two Grafana services, each profile-gated
like `app`/`app-vision` already are.

**Directory restructure:**

```text
grafana/provisioning/
├── datasources/
│   └── postgres.yaml         # shared — same DB, both services mount this
├── dashboards-tabular/
│   ├── dashboard.yaml
│   └── veille.json
└── dashboards-vision/
    ├── dashboard.yaml
    └── veille-vision.json
```

(`dashboards/dashboard.yaml` — the provider config, currently one file
shared by both dashboard JSONs — gets copied unchanged into both new
`dashboards-<profile>/` folders, since its content doesn't reference
specific dashboards, just the directory to scan.)

**`docker-compose.yml`:** replace the single `grafana` service with two,
following the existing `app`/`app-vision` naming and profile pattern:

```yaml
grafana-tabular:
  profiles: [tabular]
  image: grafana/grafana:13.1.1
  ports:
    - 3000:3000
  environment: # same as today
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
  environment: # identical
  volumes:
    - ./grafana/provisioning/datasources:/etc/grafana/provisioning/datasources
    - ./grafana/provisioning/dashboards-vision:/etc/grafana/provisioning/dashboards
  depends_on:
    - postgres
```

Both bind the same host port (3000) — safe, since Compose profiles make
them mutually exclusive, exactly like `app`/`app-vision` both binding
8000 today.

## Testing / verification plan

- SQL: verify `sql/init.sql` still applies cleanly end-to-end (fresh
  Postgres) and that re-running it against an already-initialized
  database is a no-op (idempotency check), same style as the object
  detection adapter's own DDL verification.
- Rate limiting: `tests/test_api.py` has no existing rate-limit test for
  tabular (no precedent to mirror), so add a new focused test in
  `tests/test_vision_api.py` asserting the 11th `/predict` request within
  a minute gets a 429.
- `Dockerfile.vision`: rebuild and confirm `app-vision` still starts
  healthy and can still download+run inference (same live verification
  approach used when this file was first debugged).
- Startup validation: unit tests monkeypatching a mismatched `task_type`
  into `get_config()` and asserting each app's lifespan raises, mirroring
  `tests/test_drift.py::test_main_fails_fast_on_bad_config`'s pattern.
- Grafana split: bring up each profile independently and confirm via the
  Grafana `/api/search` endpoint that only the expected single dashboard
  is provisioned per profile (same check style used when the vision
  dashboard was first added).

## Out of scope (explicitly deferred by the user for this pass)

- Configuring real Oracle VM deploy secrets (`ORACLE_HOST`/
  `ORACLE_SSH_USER`/`ORACLE_SSH_KEY`).
- Adding `Dockerfile.vision`/`Dockerfile.vision-drift` to CI's `build` job.
