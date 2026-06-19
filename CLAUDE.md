# CLAUDE.md — Veille project handoff

This is a working log for whoever (human or Claude) picks this project up
next. The original project brief lives at `~/claude-handoffs/VEILLE_OVERVIEW.md`
on Brian's machine — read that first for the full motivation and scope if
it's still around. This file tracks *implementation* state.

## What this project is

Veille is a portfolio project: an ML observability platform built around an
intentionally trivial model (Iris RandomForestClassifier). The point isn't
the model — it's the serving/logging/drift-detection/dashboard layer around
it. Built as a deliberate resume gap-filler (data/orchestration layer of ML
systems), second in a sequence after a prior project called Visionnaire.

## How we're working

- **Phase by phase.** Each phase is implemented, then the user verifies it
  before moving to the next. Don't jump ahead and implement multiple phases
  without checking in.
- **Commit style:** Conventional commit prefixes (`feat:`, `fix:`, etc.).
  Each phase is split into multiple small, focused commits (e.g. Phase 2 was
  3 commits: schema, DB logging, docker-compose) rather than one big lump.
  Commit messages describe *what changed*, not which phase it belongs to —
  don't write "Phase 2: ..." in a commit message.
- The full original implementation plan (all 6 phases, file-by-file) is
  saved at `~/.claude/plans/i-ve-created-veille-overview-md-under-wobbly-torvalds.md`
  if you need the original spec for phases 3-6.

## Status

### Phase 1 — Model + FastAPI `/predict` endpoint ✅
Commits: `09a7c7e`, `6a1dd87`, `8f44c34`

- `model/train.py` trains `RandomForestClassifier(n_estimators=100)` on
  sklearn's builtin Iris dataset, serializes to `model/iris_rf.pkl` (gitignored).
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
- `docker-compose.yml` — `postgres` (15-alpine, mounts `init.sql`, has a
  healthcheck) + `app` (waits for `postgres: condition: service_healthy`).
- If `POSTGRES_DSN` is unset, `app/db.py` silently no-ops — lets you run the
  API standalone without Docker for quick iteration.

Verified end-to-end: `docker compose up --build`, sent a prediction via curl,
confirmed the row in `predictions`, confirmed 150 rows auto-seeded into
`reference_samples`.

### Phases 3-6 — not started

From the original plan:

3. **Traffic simulation** (`scripts/simulate_traffic.py`) — `--phase normal`
   sends ~200 requests sampled from real Iris rows; `--phase shifted` scales
   `petal_length`/`petal_width` ×3 to push data out-of-distribution. This is
   both the integration test for Phase 2 and the trigger for Phase 4.

4. **Drift detection job** (`drift/detector.py`) — separate process, runs
   every N seconds via APScheduler. Chi-squared test on prediction class
   distribution vs. reference; KS test per feature vs. `reference_samples`.
   Writes to `alerts` on threshold breach. Confirmed with user: DB row only,
   no webhooks/Slack.

5. **Grafana dashboard** — pre-provisioned as code (datasource YAML +
   dashboard JSON under `grafana/provisioning/`), not built manually through
   the UI. Panels: request volume, latency p50/p95, prediction class
   distribution over time, drift scores over time, active alerts table.
   Confirmed with user: anonymous access, no login friction.

6. **Polish** — fill out env var docs, `.env.example`, DigitalOcean Droplet
   deployment notes (same Compose stack).

## Gotchas hit so far

- **sklearn version mismatch:** the dev venv was originally created with a
  loose `pip install scikit-learn` (grabbed 1.9.0 latest) while
  `requirements.txt` pins 1.5.2 for the Docker image. The model pickle
  trained under 1.9.0 produced `InconsistentVersionWarning` when unpickled
  under 1.5.2 inside the container. Fix: always `pip install -r
  requirements.txt` into the venv before running `model/train.py`, so the
  artifact matches what Docker will load.
- **Git history hygiene:** early on, Phase 2 files in the working tree
  leaked into Phase 1 commits a couple of times during reset/recommit
  cycles (psycopg2 ended up in the scaffolding commit, db.py ended up in
  the FastAPI-endpoint commit). When splitting commits via `git reset` +
  selective `git add`, double check `git show <commit>:<file>` after
  committing, not just before.
- Local commits were NOT pushed to `origin` (github.com/b-rine/veille) as of
  this handoff — `git log` will show local commits ahead of `origin/main`.
  Confirm with the user before pushing.

## Conventions worth preserving

- Dataset choice: Iris, not synthetic data — confirmed with user for
  simplicity.
- No webhook/Slack alerting — alerts table only, confirmed with user to keep
  scope tight.
- Grafana dashboards as code, not manual UI setup — confirmed with user for
  reproducibility.
