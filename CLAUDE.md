# CLAUDE.md — Veille project handoff

This is a working log for whoever (human or Claude) picks this project up
next. The original project brief lives at `~/claude-handoffs/VEILLE_OVERVIEW.md`
on Brian's machine — read that first for the full motivation and scope if
it's still around. This file tracks _implementation_ state.

## What this project is

Veille is a portfolio project: an ML observability platform, originally
built around one intentionally trivial model (Iris RandomForestClassifier).
The point isn't the model — it's the serving/logging/drift-detection/
dashboard layer around it. Built as a deliberate resume gap-filler
(data/orchestration layer of ML systems), second in a sequence after a
prior project called Visionnaire.

**Current direction (as of 2026-08-02):** Veille is being generalized from
"an observability platform for one hardcoded Iris model" into "an
observability platform for _any_ model" — starting with tabular
classifiers (any scikit-learn-style model, not just Iris), then object
detection as proof it generalizes beyond tabular data, with room for more
model types after that. The mechanism is a **task-type adapter**
architecture: each model is a self-contained package (`models/<name>/` +
`config.yaml` declaring its `task_type`), and each task type gets its own
adapter (request schema, DB tables, drift logic, dashboard) while sharing
the same underlying infrastructure (Postgres, the `alerts`/`drift_scores`
tables, Docker Compose, the drift-job scheduling pattern). Full design in
`docs/superpowers/specs/2026-08-02-generalizable-platform-and-tabular-adapter-design.md`
and `docs/superpowers/specs/2026-08-02-object-detection-adapter-design.md`
(both adapters — **implemented**, see Roadmap notes below).

## How we're working

- **Phase by phase.** Each phase is implemented, then the user verifies it
  before moving to the next. Don't jump ahead and implement multiple phases
  without checking in.
- **Commit style:** Conventional commit prefixes (`feat:`, `fix:`, etc.).
  Each phase is split into multiple small, focused commits (e.g. Phase 2 was
  3 commits: schema, DB logging, docker-compose) rather than one big lump.
  Commit messages describe _what changed_, not which phase it belongs to —
  don't write "Phase 2: ..." in a commit message.
- The full original implementation plan (all 6 phases, file-by-file) is
  saved at `~/.claude/plans/i-ve-created-veille-overview-md-under-wobbly-torvalds.md`
  if you need the original spec for phases 3-6.

## Status

### Phase 1 — Model + FastAPI `/predict` endpoint ✅

Commits: `09a7c7e`, `6a1dd87`, `8f44c34`

- `training/train.py` trains `RandomForestClassifier(n_estimators=100)` on
  sklearn's builtin Iris dataset, serializes to `training/iris_rf.pkl` (gitignored).
- `app/schemas.py` — `PredictRequest` (4 floats), `PredictResponse`
  (prediction int, class_name, confidence).
- `app/model.py` — loads the pickle once as a module-level singleton.
- `app/main.py` — `GET /health`, `POST /predict`.

### Phase 2 — Postgres logging + Docker Compose ✅

Commits: `4f1e8a1`, `6df459b`, `bd9de9d`

- `sql/init.sql` — three tables: `predictions`, `reference_samples`, `alerts`
  (alerts schema exists but nothing writes to it yet — that's Phase 4).
- `app/db.py` — psycopg2 `ThreadedConnectionPool` with startup retry logic
  (Postgres isn't always ready the instant the container starts even with a
  healthcheck). `insert_prediction()` and `seed_reference_if_empty()`.
- `app/main.py` — FastAPI `lifespan` calls `init_pool()` +
  `seed_reference_if_empty()` on startup. `/predict` now times inference and
  writes a row per request.
- `docker-compose.yml` — `postgres` (19-alpine on `postgres19_data`, mounts
  `init.sql`, has a healthcheck) + `app` (waits for `postgres: condition: service_healthy`).
- If `POSTGRES_DSN` is unset, `app/db.py` silently no-ops — lets you run the
  API standalone without Docker for quick iteration.

Verified end-to-end: `docker compose up --build`, sent a prediction via curl,
confirmed the row in `predictions`, confirmed 150 rows auto-seeded into
`reference_samples`.

### Phase 3 — Traffic simulation ✅

- `scripts/simulate_traffic.py` — `--phase normal` sends 200 requests sampled
  from real Iris rows with small Gaussian noise (clipped to > 0.01 to satisfy
  `PredictRequest` `gt=0` validators); `--phase shifted` scales
  `petal_length`/`petal_width` ×3. Uses stdlib `urllib.request` only — no
  `requests` dep.

### Phase 4 — Drift detection ✅

- `drift/detector.py` — APScheduler `BlockingScheduler`, fires immediately on
  startup then every `DRIFT_INTERVAL_SECONDS`. Two checks per run:
  chi-squared on prediction class distribution, KS test per feature vs.
  `reference_samples`. Writes to `alerts` table on breach, emits structured
  JSON log line each run regardless.
- New helpers in `app/db.py`: `fetch_recent_predictions()`,
  `fetch_reference_samples()`, `insert_alert()`.
- `drift` service in docker-compose uses same image as `app` with
  `healthcheck: disable: true` (the Dockerfile HEALTHCHECK probes port 8000
  which the drift process doesn't expose).

### Phase 5 — Grafana dashboard ✅

- `grafana/provisioning/datasources/postgres.yaml` — datasource with fixed
  UID `veille-postgres` so dashboard JSON can reference it deterministically.
- `grafana/provisioning/dashboards/veille.json` — 5 panels: request volume,
  latency p50/p95, stacked class distribution, feature KS drift scores
  (threshold line at 0.3), active alerts table.
- `grafana/grafana-oss:latest` service in docker-compose, anonymous access,
  no login required.

### Phase 6 — Polish ✅

- README updated: full quickstart, project structure, env var table,
  DigitalOcean deployment notes.
- `.env.example` added.
- `.gitignore` deduplicated.

### Post-launch — README, Testing & CI ✅

- **README overhauled** to production/open-source quality: Prerequisites and
  License sections added, Architecture bullets replaced with a component table,
  "Environment variables" renamed to "Configuration", internal dev notes
  (sklearn warning, debug psql queries) moved to CLAUDE.md, Deployment and
  Tech stack sections removed.
- **`LICENSE`** — MIT, Copyright 2026 Brian Nguyen.
- **Security scan** — scanned full git history for secrets using grep patterns
  matching known token prefixes (ghp_, sk-, AKIA, etc.). Only credentials
  found were the intentional `veille`/`veille` dev defaults in
  `docker-compose.yml` and `grafana/provisioning/datasources/postgres.yaml`.
- **`requirements/dev.txt`** — `pytest==8.3.4`, `httpx2==2.4.0`.
- **`tests/`** — 27 pytest tests across 4 files, all passing:
  - `test_schemas.py` — Pydantic `gt=0` validation, zero/negative rejection
  - `test_model.py` — model loads, output types/ranges, known setosa sample
  - `test_api.py` — `/health`, `/predict` happy path, all 422 edge cases
  - `test_drift.py` — chi-squared and KS logic via `unittest.mock.patch`
    (no Postgres required locally; CI runs with real Postgres service)
- **`.github/workflows/ci.yml`** — three parallel jobs on push/PR to `main`:
  - `lint` — `trunk-io/trunk-action@v1` runs the full Trunk toolchain
  - `test` — Postgres service container, schema seeded, model trained, pytest
  - `build` — Docker image built, container started, `/health` smoke-tested
- **`.github/workflows/dependabot-auto-merge.yml`** — merges Dependabot minor
  and patch PRs once `Lint`, `Test` and `Build` pass; major updates stay manual
- **Trunk check** — all issues resolved: auto-formatted 3 files, removed
  unused import, added `permissions: contents: read` (CKV2_GHA_1), added
  checkov skip for DSN line (CKV_SECRET_4), excluded `tests/` from bandit
  (B101 false positive for pytest assert statements).
- **Actions upgraded to Node 24** — `actions/checkout@v5`,
  `actions/setup-python@v6`; fixes Node 20 deprecation warning and the
  accompanying `[DEP0169] url.parse()` punycode warning from bundled deps.

## Deployment notes

> **⚠️ BREAKING SCHEMA CHANGE — read this before deploying the tabular-adapter
> branch anywhere with an existing Postgres volume.**
>
> This branch changed `predictions`/`reference_samples` from named float
> columns to a `features JSONB` column (+ a new `prediction_label` column).
> `sql/init.sql` only runs via Postgres's `docker-entrypoint-initdb.d`
> mechanism when the data directory is **empty**. Existing Postgres 15
> installations store their data in the persistent `postgres_data` volume.
>
> **Net effect if this isn't handled:** a manual deploy to a host whose
> `postgres_data` volume has the _old_ schema silently runs new code against
> that schema. `/predict` breaks (missing `features` column), the drift job
> breaks, Grafana panels go blank — and `/health` keeps reporting green the
> whole time, so nothing looks wrong from the outside.
>
> **Run this schema check before upgrading, against the still-running
> Postgres 15 stack.**
>
> ```bash
> ssh <host> "cd ~/veille && docker compose exec -T postgres sh -c 'psql -U \"\$POSTGRES_USER\" -d \"\$POSTGRES_DB\" -c \"\\d predictions\"'"
> ```
>
> This reads the user and database from the container, as `deploy.sh` does.
> If it lists a `features` (`jsonb`) column, keep the volume and follow the
> migration steps below. If the check errors, resolve the error first.
> If the command succeeds and shows the old named-column schema, use a fresh
> database because the migration would copy the legacy schema.
>
> 1. Take a `pg_dump` backup of the Postgres 15 database and verify it.
> 2. Bring down the Postgres 15 stack with `docker compose down` (omit `-v`).
> 3. With the owner's approval, remove only the old database volume with
>    `docker volume rm <project>_postgres_data`.
>
> Deploy Postgres 19 to initialize a fresh database. With the old volume gone
> and no migration marker, the check passes.

### Production live demo on the Oracle VM

The `tabular,demo` profiles run a cycle of 20 minutes normal and 10 minutes
shifted at 0.4 requests per second. Normal cycle traffic rotates through Iris
classes. Run a local cycle with
`python -m scripts.simulate_traffic --cycle normal=20m,shifted=10m --rate 0.4`.
The tabular detector scores every 60 seconds with a 600-second alert cooldown,
and skips scoring until the window holds `DRIFT_WINDOW` predictions, because a
few rows after a restart would otherwise trip the KS tests on noise.
Its independent cleanup job deletes expired predictions and simulator phases,
with 24-hour retention by default. Grafana shows the current phase and filters
recent alerts to the view's time range. The **Traffic phase** state timeline
marks shifted phases everywhere. The PostgreSQL annotation also shades them,
but only on the local dashboard: Grafana 13.3.1 returns only built-in Grafana
annotations on externally shared dashboards.

The shared dashboard runs saved panel queries and is served through nginx, which
allows only the shared page, its data API and Grafana's static `/public/` assets.
It rate-limits the page and data API per client IP but not the static assets,
because one page load fetches about 60 of them. Grafana
uses `veille_grafana`, a SELECT-only role with a five-connection limit and
five-second statement timeout. The production override disables anonymous
Grafana access and publishes no host ports. Veille is capped at 0.5 CPU and
about 1.9 GB of RAM. Prebuilt arm64 images keep builds off the shared VM and
avoid depending on the private amd64-only GHCR images.

Run these steps only after owner approval.

1. Verify that `ubuntu@<vm-host>` is still within Oracle Always Free and
   has at least 10 GB of free disk. Record the image tarball size and
   visionnaire's baseline latency. For a first deployment, check that no
   veille resources exist. Use the existing instance and boot volume.
2. The owner creates a Cloudflare Tunnel named `veille` with
   `veille.nguyenbrian.dev` pointing to `http://gateway:8080`.
3. On the VM, create `~/veille/secrets` with mode 0700, owned by `ubuntu`.
   Write `~/veille/.env` with mode 0600 and these lines.

   ```dotenv
   COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml
   COMPOSE_PROFILES=tabular,demo
   ```

   Also set `POSTGRES_PASSWORD`, `GF_ADMIN_PASSWORD`, and
   `GRAFANA_DB_PASSWORD` to separate hex strings generated on the VM with
   `openssl rand -hex 32`. Generate `GRAFANA_PUBLIC_TOKEN` with
   `openssl rand -hex 16`. Keep the passwords out of terminal output.
   The passwords must use only letters, digits and `. _ ~ -`: service DSNs
   interpolate them into URIs, and Grafana re-expands `$` in provisioned
   secrets. `scripts/check-production-model.py` enforces this before every
   production deploy, along with all seven services, no published ports, and
   a 0.5 CPU total (`VEILLE_CPU_BUDGET` overrides that budget for local
   emulated tests only). The helpers read Compose's resolved values, so `.env`
   quoting only needs to follow Compose's rules. The deploy script writes
   `VEILLE_IMAGE_TAG` after the stack starts, and always recreates the
   gateway, because nginx renders its template only at startup. Deploys
   aren't locked against each other: never run two at once against the same
   host.

   `GF_ADMIN_PASSWORD` only seeds Grafana's admin on the first boot of the
   `grafana_data` volume. To rotate it later, change the stored password first
   (`docker compose exec -T grafana-tabular grafana cli admin
reset-admin-password --password-from-stdin`, piping in the new value), then update
   `.env`, or the next deploy fails at the publish step.

4. The owner writes the tunnel token to `~/veille/secrets/tunnel_token`.
   Set its owner and group to `65532:65532` and its mode to 0400 without
   reading the token.
5. From a clean checkout of merged `main`, run `make setup`, then run
   `./deploy.sh --prebuilt-arm64 ubuntu@<vm-host>`. Check remote free
   disk and visionnaire latency every 10 seconds through image loading, cold
   start, and publishing. Abort and roll back if visionnaire fails twice in
   a row, exceeds three seconds, or free disk drops below 5 GB.
6. Verify that veille services are up and healthy, cloudflared reports
   `Registered tunnel connection`, and `docker stats` is within the caps.
   Check that visionnaire responds within twice its baseline latency. Verify
   that `ss -ltn` still shows only ports 22 and 111. Open
   <https://veille.nguyenbrian.dev/> and check that it redirects to the
   shared dashboard, which shows phase data within one cycle. Check that
   `/login` and `/api/ds/query` return 404.
7. Roll back if verification fails or visionnaire degrades. Ask the owner to
   disable the public hostname, then run `docker compose -p veille down` from
   `~/veille` and remove the `veille-local/*` images. Keep both applications'
   volumes and leave visionnaire running.

On the VM, `docker compose config`, `docker inspect`, and
`docker compose exec … env` can reveal database and Grafana passwords.
Redact their output before sharing it. Keep `.env` and `secrets/` private.

### Upgrading an existing host to Postgres 19

Postgres 19 cannot open a Postgres 15 data directory because the on-disk format
is tied to the major version. Starting with 18, the official image expects a
mount at `/var/lib/postgresql` and keeps the data in a versioned subdirectory
(`/var/lib/postgresql/19/docker` for 19). Veille mounts `postgres19_data` there.

Run the legacy-schema check above first. Once the new Compose files and script
are on the host, migrate on the machine that runs the stack. Use the existing
Compose project name and the same `VEILLE_BACKUP_DIR` for migration and all
later checks, including checks run over SSH by `deploy.sh`.

```bash
ssh <host> "cd ~/veille && ./scripts/upgrade-postgres.sh"
```

For a local stack, run this from the repository root.

```bash
./scripts/upgrade-postgres.sh
```

The migration stops the stack, dumps Postgres 15, restores to Postgres 19,
verifies table contents and sequence state, and applies `sql/init.sql`.
`$VEILLE_BACKUP_DIR` (default `~/veille-backups` on the stack host; the script
refuses a directory inside the repository, which deploys sync) holds the
SQL dump, verification fingerprints, and completion marker
`postgres19-migrated-<project>` outside the deploy sync directory.

The read-only `./scripts/upgrade-postgres.sh --check` exits 0 if a recorded
migration matches the current target volume, its creation time, and the
random migration ID written into it, or if both
the marker and Postgres 15 volume are absent. It exits 3 if migration is pending
or the recorded target is missing or mismatched. After syncing files and
ensuring `.env` exists, `deploy.sh` runs this check over SSH before starting the
stack. It prints the migration command on status 3 and aborts on any nonzero
status, leaving any running stack in place. After a successful migration,
re-run `./deploy.sh` or start the local stack with Compose.

#### Recovery

- If migration fails before writing the marker, the old volume remains
  available. To restart on 15, run `git checkout <pre-upgrade>` and
  `./deploy.sh <user@host>`. To retry, inspect the failed target and remove it with
  `docker volume rm <project>_postgres19_data` before re-running the migration.
- To roll back after cutover, first verify the old volume with
  `docker volume inspect <project>_postgres_data`. Dump any writes made on 19
  since cutover that you need to keep (they do not transfer automatically), then
  run `docker compose down` (without `-v`, since a stopped container still holds
  its volume). Delete the marker from `$VEILLE_BACKUP_DIR`, remove the 19 volume
  with `docker volume rm <project>_postgres19_data` (Docker cannot rename
  volumes), and redeploy the pre-upgrade revision (the commit before the
  Postgres 19 change; `git checkout <pre-upgrade>`) with `./deploy.sh <user@host>`. A
  later upgrade will migrate the current Postgres 15 data.
- Once you have verified the Postgres 19 deployment and are satisfied, retire
  the old volume with `docker volume rm <project>_postgres_data` and keep the
  marker. Rolling back via the previous commit requires the old volume.
  After retirement, restore the latest dump from `$VEILLE_BACKUP_DIR` into
  Postgres 15 on a fresh volume to recover the data as of that dump.

When and how to run this migration on the live VM is the project owner's
decision; nothing here runs it automatically.

The object-detection-adapter branch's new tables (`detection_requests`,
`detections`, `reference_detections`) are additive only — no existing table
is altered, so no volume wipe is needed for this one. But the same
empty-data-directory-only mechanism applies: an already-deployed host with an
existing `postgres_data` volume won't get these tables automatically, so the
`vision` profile will hard-fail there (`relation "detection_requests" does
not exist`) until the new DDL is applied, e.g.
`docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < sql/init.sql`
(safe to re-run — all of its DDL is `IF NOT EXISTS`). As of the hardening
pass, `deploy.sh` re-runs this automatically on every deploy, so this is now a
no-op in practice — the manual command above is only still needed for a host
that hasn't redeployed since that change landed.

The stack is plain Docker Compose — steps are identical on any Linux VM.

> CI's `deploy` job was removed on 2026-11-25 (on its last run the host had
> no `~/veille` checkout), and deployment is now manual via `./deploy.sh`.

### Provider comparison

| Provider           | Free tier                       | Notes                                                                   |
| ------------------ | ------------------------------- | ----------------------------------------------------------------------- |
| Oracle Cloud       | Always Free (2 VMs, permanent)  | Best option for a long-running portfolio demo                           |
| AWS EC2            | t3.micro free for 12 months     | Most resume-relevant name recognition                                   |
| GCP Compute Engine | e2-micro free in `us-*` regions | Good if already in the GCP ecosystem                                    |
| DigitalOcean       | $200 credit (90 days)           | Simplest setup UX, $6/mo after                                          |
| Cloudflare         | —                               | Not a fit — serverless/edge only, no Docker Compose support             |
| Datadog            | —                               | Monitoring SaaS, not a host (though this project covers similar ground) |

### Steps (same on any provider)

```bash
# 1. Provision a VM (Ubuntu 24.04, 1 vCPU / 1 GB RAM is enough) and SSH in
#    once to install Docker:
ssh root@<vm-ip> "curl -fsSL https://get.docker.com | sh"

# 2. Recreate .venv on Python 3.14 and train both models locally.
#    deploy.sh ships the local pickles and checks for the Iris pickle only.
#    After a dependency update (e.g. scikit-learn 1.5 → 1.9), run make setup
#    and deploy only after it succeeds.
make setup

# 3. Sync the repo and start the stack
./deploy.sh root@<vm-ip>
```

`deploy.sh` rsyncs the repo to the VM (excluding `.git`, `.venv`, `.env`, and `secrets/`),
copies `.env.example` → `.env` on the remote only if `.env` doesn't already
exist there (so redeploys never clobber remote-customized credentials), then
checks for a pending Postgres migration, waits for Postgres, applies the schema,
and configures the Grafana database login if a password is configured. It then
runs `docker compose up --build -d` over SSH. Re-running it after a local
change just syncs and restarts — safe to run repeatedly.

Grafana will be at `http://<vm-ip>:3000`, the API at `http://<vm-ip>:8000`.
For a production-grade deployment, put Nginx in front and restrict port 5432.

## Roadmap notes

**Current initiative — generalizable platform (tabular adapter ✅ done, object detection ✅ done):**

- ~~**Tabular classification adapter**~~ ✅ — generalized `PredictRequest`/DB
  schema/drift detector/Grafana panels away from Iris-only hardcoding.
  `models/<name>/config.yaml` (`task_type`, `feature_names`, `class_names`)
  is now the source of truth; `ACTIVE_MODEL` env var selects the package.
  `predictions`/`reference_samples` use a `features JSONB` column instead of
  named float columns. Design:
  `docs/superpowers/specs/2026-08-02-generalizable-platform-and-tabular-adapter-design.md`.
  A final whole-branch review (after all 12 implementation tasks individually
  passed review) caught 8 cross-cutting issues no single task's diff could
  see — most notably that merging this without a `docker compose down -v` on
  any already-deployed host would silently break it (persistent Postgres
  volume keeps the old schema; CI auto-deploys on push without resetting
  volumes — see the callout in "Deployment notes" below), and that
  `ACTIVE_MODEL` wasn't actually wired into `docker-compose.yml` despite
  being the whole point of the adapter. All 8 were fixed in one follow-up
  pass and re-reviewed clean.
- ~~**Drift detector fail-fast gap**~~ ✅ — `app/main.py`'s `lifespan`
  already validated the model config/pickle at startup (`model.warm_up()`),
  but `drift/detector.py`'s `main()` only called `init_pool()` before
  starting the scheduler. A bad `ACTIVE_MODEL` or missing/corrupt config
  let the drift container start and pass its healthcheck, then fail
  _silently_ forever: APScheduler's default executor catches exceptions
  inside scheduled jobs and just logs them rather than crashing the
  process, so there was no visible signal at all, not even a restart loop.
  Caught in the final whole-branch review for the tabular adapter plan;
  correctly left unfixed there since it was out of that finding's scope
  (API-only). Fixed by calling `get_config()` in `main()` before
  `init_pool()`/`scheduler.start()` — doesn't need `model.warm_up()`'s
  model.pkl load since the drift job never calls `predict()`, only reads
  `feature_names`/`class_names` off the config.
- ~~**Object detection adapter**~~ ✅ — `app/vision_main.py`/`app/vision_db.py`/
  `drift/vision_detector.py`, a separate `docker/vision.Dockerfile`, and Docker
  Compose `tabular`/`vision` profiles (mutually exclusive, `COMPOSE_PROFILES`
  in `.env.example` defaults to `tabular`). Real YOLOv8n via `ultralytics`,
  using the two sample images bundled with that package as the reference
  set (`from ultralytics import ASSETS`) rather than sourcing new files.
  Drift is output-level only (detection count, confidence, class mix via
  the same scipy primitives the tabular adapter uses) — no embeddings.
  Design: `docs/superpowers/specs/2026-08-02-object-detection-adapter-design.md`.
  Two real bugs in `docker/vision.Dockerfile` only surfaced once the container
  actually ran `ultralytics` code (no earlier task's tests exercised that
  path): `python:3.11-slim` is missing the `libGL`/`libxcb` shared libraries
  `opencv-python` (a transitive `ultralytics` dependency) needs, and `/app`
  was owned by `root` while the container runs as non-root `appuser`, but
  `YOLO(config.model_file)` downloads `yolov8n.pt` into the current working
  directory (`/app`) on first load. Both fixed (`apt-get install libgl1
libglib2.0-0 libxcb1`, `chown -R appuser:appuser /app`). Also: `*.pt` added
  to `.gitignore` — running the real-inference test or traffic simulator
  locally downloads `yolov8n.pt` to the repo root, which wasn't previously
  ignored.
  A final whole-branch review caught several follow-up gaps, all fixed in one
  pass: CI's `deploy` job now passes `--profile tabular` explicitly on the
  `docker compose` invocations rather than relying on `.env`'s
  `COMPOSE_PROFILES` (the live VM's pre-existing `.env` predates this branch
  and lacks that var, which would've silently frozen `app`/`drift` on their
  merge-time image); `drift-vision` now builds from a new lean
  `docker/vision-drift.Dockerfile`/`requirements/vision-drift.txt` (mirrors
  `docker/drift.Dockerfile`'s pattern — `drift/vision_detector.py` never imports
  `ultralytics`/`app.vision_model`, so it doesn't need torch's ~9GB image
  cost); `requirements/vision.txt` now pins `PyYAML==6.0.2` explicitly
  instead of relying on it arriving transitively via `ultralytics`
  (`app/config.py` imports it directly, same reasoning as the other two
  requirements files); and vision's `/predict` handler in `app/vision_main.py`
  changed from `async def` to plain `def` (with `file.file.read()` instead of
  `await file.read()`) so FastAPI dispatches it to a worker thread instead of
  blocking the event loop for the duration of each YOLO inference call,
  matching the tabular adapter's `/predict` handler.
  `docker/vision.Dockerfile`/`docker/vision-drift.Dockerfile` remain intentionally excluded
  from `.github/workflows/ci.yml`'s `build` job — a deliberate scope decision
  from this plan's own Global Constraints, not an oversight — to keep CI fast
  for the default tabular path (installing torch is slow). This trades off
  automated build-breakage detection for the vision image, a known and
  accepted gap.
  Known accepted gap, worth a future fast-follow: vision's `/predict` has no
  rate limiting, unlike tabular's `@limiter.limit(...)` in `app/main.py` —
  each vision request is real ML inference and more expensive per-request
  than tabular's RandomForest, so this asymmetry is worth closing eventually.
- ~~**Post-merge CI regressions from the object detection adapter**~~ ✅ —
  merging to `main` and pushing surfaced 3 real CI failures invisible to
  local testing throughout implementation and review, because every dev
  venv used that session already had `requirements/vision.txt`'s deps
  installed from earlier work, and `POSTGRES_DSN` was never set locally
  (masking behavior only real Postgres triggers):
  - `tests/test_vision_api.py` failed to even collect in CI
    (`RuntimeError: Form data requires "python-multipart" to be
installed`) — CI's `test` job deliberately installs only
    `requirements/base.txt` and `requirements/dev.txt`, and `python-multipart`
    was only ever declared in `requirements/vision.txt`. Fixed by adding
    it to `requirements/dev.txt` with a comment explaining why (FastAPI
    checks for it eagerly when building routes with `UploadFile`/
    `File(...)`, so just importing `app.vision_main` needs it, independent
    of whether a test exercises real multipart parsing).
  - Once that was collectible, `app/vision_main.py`'s `lifespan` (which
    calls `seed_reference_detections_if_empty()` unconditionally) hit real
    Postgres in CI, found `reference_detections` empty, and imported
    `ultralytics` to seed it — `ModuleNotFoundError`, since CI's `test`
    job intentionally doesn't install `requirements/vision.txt`. Fixed by
    mocking `vision_db.seed_reference_detections_if_empty` in
    `tests/test_vision_api.py`'s `client` fixture (these are API-layer
    unit tests with `detect()` already mocked per-test; real seeding is
    Task 4's concern, covered separately in
    `tests/test_vision_db_integration.py`).
  - CI's `push-image` job ran a bare `docker compose build` with no
    `--profile` flag — since `app`/`drift` became opt-in via
    `profiles: [tabular]` as part of this same initiative, that command
    now built nothing, so `docker push ghcr.io/b-rine/veille:latest`
    failed with "An image does not exist locally with the tag". Flagged as
    an out-of-scope observation during one of the branch's own task
    re-reviews but not acted on until it broke a real push. Fixed the same
    way as the `deploy` job's earlier Critical fix — pass `--profile
tabular` explicitly.
  - All three verified by replicating CI's exact environment locally (a
    clean venv with only `requirements/base.txt` and `requirements/dev.txt`,
    real Postgres, `POSTGRES_DSN` set, no `ultralytics` installed) before
    pushing each fix.
- ~~**Hardening pass**~~ ✅ — six independent fixes deferred from the
  object detection adapter's final review, done as one batched effort
  per `docs/superpowers/specs/2026-08-06-hardening-pass-design.md`:
  index on `detections.request_id`; idempotent `sql/init.sql` re-apply on
  every deploy (`deploy.sh` and CI's `deploy` job); rate limiting on
  vision's `/predict` (`10/minute`, vs. tabular's `30/minute` — reflects
  the real per-request cost difference); `docker/vision.Dockerfile`'s `chown`
  narrowed from recursive to just `/app` itself (the only directory
  `ultralytics.YOLO()` actually needs to write into); a new
  `app.config.require_task_type()` helper, called from both
  `app/model.py`'s `warm_up()` and `app/vision_main.py`'s lifespan, so a
  misconfigured `ACTIVE_MODEL` (wrong task type for the running adapter)
  fails fast with a clear message instead of a low-level error deep
  inside model loading; and Grafana split into `grafana-tabular` and
  `grafana-vision` profile-gated services (mirroring `app` and
  `app-vision`), each mounting only its own dashboard folder, so the
  inactive profile's dashboard no longer shows up empty.
- ~~**Tabular regression adapter**~~ ✅ — Veille's third task-type
  adapter, per
  `docs/superpowers/specs/2026-08-09-tabular-regression-adapter-design.md`.
  A `RandomForestRegressor` on scikit-learn's built-in diabetes dataset
  (`models/diabetes/`), `task_type: tabular_regression`. Unlike the object
  detection adapter, needs no new inference dependency — still plain
  scikit-learn — so `app-regression`/`drift-regression` reuse the existing
  `Dockerfile`/`docker/drift.Dockerfile` images via Compose `command:` overrides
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
  key. **Known limitation, documented but not fixed by this plan:** the
  reference set is only the 2 bundled `ultralytics.ASSETS` images
  (`bus.jpg`/`zidane.jpg`), and with only 2 reference points the KS test's
  empirical CDF is too coarse to meaningfully discriminate drift from
  normal traffic — even genuinely in-distribution input can exceed the
  shared `DRIFT_KS_THRESHOLD` (0.3), empirically observed live: sending
  `bus.jpg` itself (a reference image) through `/predict` produced
  `ks_embedding_similarity=0.5`. As shipped, this check should be read as
  "always signals some drift" rather than a clean drift/no-drift
  discriminator. Expanding the reference image set, or switching the
  statistical approach (e.g. leave-one-out centroids to remove
  self-reference bias, or a proper multivariate two-sample test), would
  address it, but both were out of scope for this plan.
- Both share a **task-type adapter** architecture: model packages under
  `models/<name>/` with a `config.yaml` declaring `task_type`; the
  `alerts`/`drift_scores` tables and the drift-job/cooldown machinery are
  already task-type-agnostic and need no changes for either adapter, or any
  future one.

- ~~**Pin the Grafana image tag**~~ ✅ — `grafana/grafana-oss` is deprecated as of
  Grafana 12.4.0 in favor of the unified `grafana/grafana` repo (same OSS
  image); switched to `grafana/grafana:13.1.1`
- ~~**Chi-squared score panel**~~ ✅ — added "Prediction Drift (chi-squared
  p-value)" panel querying the new `drift_scores` table (see above). Also
  fixed the existing "Feature Drift Scores (KS statistic)" panel, which
  previously queried `alerts` and only plotted isolated points at breach
  moments instead of a continuous trend
- ~~**Confidence score panel**~~ ✅ — new "Prediction Confidence" timeseries panel,
  average `confidence` per minute from the `predictions` table
- ~~**Alert deduplication**~~ ✅ — `_fire_alert()` in `drift/detector.py` tracks
  the current alert "episode" per `(alert_type, feature_name)` in memory
  (last-fired time + the alerts row id). Within `ALERT_COOLDOWN_SECONDS`
  (default 1800) it calls `touch_alert()` to refresh that row's `ts`/score
  instead of inserting a new row; past cooldown (or first time) it inserts
  a fresh row and remembers its id via `insert_alert`'s new `RETURNING id`.
  Caught in review: an earlier version just skipped the write entirely on
  cooldown, which left "Active Alerts" showing a stale first-seen timestamp
  for a condition that was still actively occurring — verified live against
  a real scheduler that repeat cycles now refresh the same row instead of
  duplicating or going stale. State is per-process, so a container restart
  can produce one extra duplicate alert right after — acceptable for a
  single-instance detector. The stdout JSON log still reports every
  breaching condition every cycle regardless of cooldown
- ~~**Remove `sys.path` hack in `drift/detector.py`**~~ ✅ — `drift/` and
  `app/` are already proper packages (`__init__.py` present), so switching
  the compose command from `python drift/detector.py` to
  `python -m drift.detector` puts the repo root on `sys.path` automatically;
  the manual `sys.path.insert(...)` and `import sys` were removed
- ~~**`make setup` target**~~ ✅ — `Makefile` with a `setup` target: creates `.venv`,
  installs `requirements/base.txt`, runs `training/train.py`
- ~~**Integration tests for drift logic**~~ ✅ — `tests/test_drift_integration.py`,
  2 tests calling `check_drift()` unmocked against a real Postgres, seeding via
  `db.seed_reference_if_empty()`/`db.insert_prediction()` and asserting on rows
  read back from `drift_scores`/`alerts`. `pytestmark = skipif(not POSTGRES_DSN)`
  so local runs without Postgres skip cleanly instead of silently no-oping (every
  `app.db` function no-ops on a `None` connection, which would make the tests
  falsely "pass" without checking anything). Needed zero CI changes — the `test`
  job already sets `POSTGRES_DSN` and seeds `sql/init.sql`, so these just run
  alongside the mocked tests. Verified locally against real Postgres, both with
  and without `POSTGRES_DSN` set
- ~~**Basic CI**~~ ✅ — done; see `.github/workflows/ci.yml`
- ~~**Grafana datasource credentials via env vars**~~ ✅ — added
  `POSTGRES_DB`/`POSTGRES_USER`/`POSTGRES_PASSWORD` env vars (default
  `veille`/`veille`/`veille`), referenced via native `${VAR}` interpolation
  in `grafana/provisioning/datasources/postgres.yaml` and by the `postgres`
  service in `docker-compose.yml`. `POSTGRES_DSN` for `app`/`drift` is now
  _built_ from these same vars in `docker-compose.yml` (was previously a
  separately-set string that could silently drift out of sync with the
  component vars — caught in a post-implementation review). The postgres
  healthcheck's `pg_isready -U veille` was also hardcoded and missed in the
  original change; now uses `${POSTGRES_USER:-veille}` too
- ~~**`drift_scores` retention**~~ ✅ — caught in review: `drift_scores` is
  written every cycle (unlike `alerts`, which only grows on breach), so it
  would grow unboundedly on a long-running deployment. Added
  `prune_drift_scores()` in `app/db.py`, called once per cycle in
  `check_drift()` with a new `DRIFT_SCORES_RETENTION_DAYS` env var (default
  30). Verified the `DELETE ... WHERE ts < NOW() - (%s * INTERVAL '1 day')`
  parameterization live — psycopg2 can't parameterize directly inside an
  `INTERVAL '...'` string literal, so the retention value multiplies a
  1-day interval instead
- ~~**Continuous traffic mode**~~ ✅ — `--continuous`/`--rate` flags on
  `scripts/simulate_traffic.py`; loops indefinitely instead of stopping
  after `--count`, handles `KeyboardInterrupt` for a clean Ctrl+C exit
  instead of a traceback. Verified live: ~10 req/s target produced ~33
  requests over 5s (some shortfall from per-request latency, not a bug)
- ~~**Separate drift Dockerfile**~~ ✅ — `docker/drift.Dockerfile` + `requirements/drift.txt`
  (just `psycopg2-binary`, `scipy`, `apscheduler`). Works because `app/__init__.py`
  is empty, so `from app.db import ...` never pulls in `app/model.py`/`schemas.py`
  (and their fastapi/pydantic/scikit-learn deps) — copies only `app/__init__.py`
  - `app/db.py`, not the whole `app/` tree, to fail fast if that ever changes.
    Verified image size dropped from 645MB to 511MB, and no HEALTHCHECK is
    inherited so the old `healthcheck: disable: true` workaround is gone. Also
    removed the now-unnecessary `COPY drift/ ./drift/` from the main `Dockerfile`.
    Trade-off: `psycopg2-binary`'s version now has to be kept in sync manually
    across two requirements files. Added a CI step to build `docker/drift.Dockerfile`
    too, matching the existing app image build check. Follow-up caught by a
    full repo-wide `trunk check --all` (not just the incrementally-changed
    files a pre-commit hook sees): checkov `CKV_DOCKER_2` flagged the missing
    `HEALTHCHECK`. Added `pidof python || exit 1` — first tried `pidof
python3`, which failed because `/proc/1/comm` reports `python` (matching
    the literal `CMD ["python", ...]` argv[0]), not the `python3.11` binary
    it symlinks to. Verified live: container reaches `healthy` status
- ~~**Deploy automation**~~ ✅ — `deploy.sh <user@host> [remote-path]`: rsyncs
  the repo (`--delete`, excludes `.git`/`.venv`/`.env`), seeds remote `.env`
  from `.env.example` only if it's missing (won't clobber remote-customized
  creds on redeploy), then `docker compose up --build -d` over SSH. Couldn't
  test against a real VM, but verified the rsync exclude/`--delete`
  interaction against a local fake-remote directory: `.env` survived, a
  stale file got cleaned up, `.git`/`.venv` stayed excluded, `training/iris_rf.pkl`
  synced correctly
- ~~**Prometheus `/metrics` endpoint**~~ ✅ — scoped down after review: the
  roadmap note as originally written (full Prometheus + Alertmanager) would
  have reversed the earlier confirmed "no webhook/Slack alerting, alerts
  table only" scope decision (Alertmanager's whole purpose is
  webhook/Slack/PagerDuty routing), and would mostly duplicate
  request-volume/latency panels the Postgres+Grafana pipeline already has —
  Prometheus's scrape/time-series model also can't hold the raw per-request
  feature vectors the drift detector needs, so Postgres stays regardless.
  User chose the smaller option: a bare `GET /metrics` on the FastAPI app
  (`prometheus_client` `Counter`/`Histogram` — `predict_requests_total{class_name}`,
  `predict_latency_seconds`) as a pure instrumentation demo. No Prometheus
  server, no scrape config, no new docker-compose service — purely additive,
  nothing scrapes it unless pointed at later. Verified live against both the
  dev venv and the built Docker image

## Useful debug queries

```bash
# Prediction counts by class
docker compose exec postgres psql -U veille -c \
  "SELECT COUNT(*), prediction FROM predictions GROUP BY prediction;"

# Recent drift alerts
docker compose exec postgres psql -U veille -c \
  "SELECT * FROM alerts ORDER BY ts DESC LIMIT 10;"
```

## Gotchas hit so far

- **sklearn version mismatch:** the dev venv was originally created with a
  loose `pip install scikit-learn` (grabbed 1.9.0 latest) while
  `requirements/base.txt` pinned 1.5.2 at the time. The model pickle
  trained under 1.9.0 produced `InconsistentVersionWarning` when unpickled
  under 1.5.2 inside the container. Fix: always `pip install -r
requirements/base.txt` into the venv before running `training/train.py`, so the
  artifact matches what Docker will load.
- **Git history hygiene:** early on, Phase 2 files in the working tree
  leaked into Phase 1 commits a couple of times during reset/recommit
  cycles (psycopg2 ended up in the scaffolding commit, db.py ended up in
  the FastAPI-endpoint commit). When splitting commits via `git reset` +
  selective `git add`, double check `git show <commit>:<file>` after
  committing, not just before.
- **`httpx` → `httpx2`:** Starlette's `TestClient` now requires `httpx2`
  (a Pydantic-maintained fork) instead of the original `httpx`. Using `httpx`
  produces a `StarletteDeprecationWarning` at test time. `requirements/dev.txt`
  already pins `httpx2==2.4.0`.
- **Bandit B101 in test files:** bandit flags every `assert` statement as a
  security issue (B101). This is always a false positive for pytest. Fixed by
  adding an ignore rule for `tests/**` in `.trunk/trunk.yaml`.
- **Checkov in CI workflow:** two checkov issues in `.github/workflows/ci.yml`:
  `CKV2_GHA_1` (missing explicit permissions) — fixed with `permissions: contents: read`;
  `CKV_SECRET_4` (flags the embedded `veille:veille` in `POSTGRES_DSN`) — fixed
  with a `# checkov:skip=CKV_SECRET_4` annotation since it's intentional dev creds.
- **GitHub Actions Node 20 deprecation:** `actions/checkout@v4` and
  `actions/setup-python@v5` both used Node 20, which GitHub deprecated in 2026.
  Updated to `@v5` and `@v6` respectively (both now use Node 24). Also clears
  the `[DEP0169] url.parse()` punycode warning from bundled deps.
- **`trunk-io/trunk-action` Node warning:** `[DEP0169] url.parse()` warning in
  the lint job comes from trunk-action's own internal dependencies — not from
  project code. trunk-action is still on v1.x with no newer major version.
  Non-breaking; will resolve when trunk-io updates their deps.
- **Remote:** pushed to `git@github.com:b-rine/veille.git`. As of the last
  update, `main` is up to date with `origin/main` — no local-only commits.

## Next steps — ideas to enhance or extend this project

Not committed to, not scheduled — genuine opportunities surfaced during
implementation and review that weren't in scope to fix immediately.
Treat this as a starting menu for whoever picks this project up next, not
a backlog.

**Infrastructure / deploy:**

- `docker/vision.Dockerfile`/`docker/vision-drift.Dockerfile` aren't built in CI
  (deliberate, to keep the default tabular CI path fast — torch install is
  slow). If that trade-off stops being acceptable, a separate scheduled or
  manually-triggered workflow would restore automated build-breakage
  detection for the vision image without slowing down every push.

**Drift detection:**

- **Grow the vision embedding drift check's reference set.** As shipped
  (see the "Embeddings-based drift for the vision adapter" roadmap entry
  above), the reference set is only the 2 bundled `ultralytics.ASSETS`
  images, which is too small for the KS statistic to meaningfully
  discriminate drift from normal traffic — it behaves as a near-permanent
  alert rather than useful signal. Expanding the reference set, or
  switching to a statistical approach less sensitive to tiny reference
  samples, would be needed before this check is actually useful.
- **Close the drift-detection loop with a retraining trigger.** Today
  Veille only detects and alerts on drift — nothing acts on it. A natural
  next chapter: when an alert fires (or, better, when a `drift_scores`
  threshold is breached persistently across several consecutive cycles,
  to avoid retraining on one noisy reading), kick off a retraining job
  that reruns the relevant adapter's `training/train*.py` script against
  current data and swaps the resulting `model.pkl` into place. This is a
  materially bigger lift than anything shipped so far: it needs a real
  trigger mechanism (a process watching the `alerts` table, or a
  scheduled job), some notion of model versioning (so a bad retrain can
  be rolled back), and a safe swap-in path — the current
  `warm_up()`/lazy-load pattern assumes a static `model.pkl` per
  `ACTIVE_MODEL`, loaded once at process startup, not one that can be
  hot-swapped mid-run. Turning "observability" into "actionable
  observability" is the strongest remaining narrative gap in the project.

**Model interpretability:**

- **SHAP-based explainability panel.** A new capability, not an
  extension of drift detection: surface _why_ a prediction was made, not
  just whether it drifted. Both tabular adapters
  (`tabular_classification`'s `RandomForestClassifier`,
  `tabular_regression`'s `RandomForestRegressor`) are directly compatible
  with `shap.TreeExplainer` — a plausible first cut computes per-request
  SHAP values in the same `/predict` handler that already logs to
  Postgres, stores the top-N feature contributions alongside each
  prediction row, and adds a new Grafana panel (e.g. average absolute
  SHAP value per feature, aggregated over a time window) showing which
  features are actually driving predictions. Needs a new dependency
  (`shap`), and doesn't naturally extend to the vision adapter — YOLOv8n
  explainability is a genuinely different, harder problem (e.g. saliency
  maps, not per-feature attribution) and would be its own separate
  effort, not a small addition on top of this one.

## Conventions worth preserving

- Dataset choice: Iris, not synthetic data — confirmed with user for
  simplicity.
- No webhook/Slack alerting — alerts table only, confirmed with user to keep
  scope tight.
- Grafana dashboards as code, not manual UI setup — confirmed with user for
  reproducibility.
