# Object Detection Adapter Design

Builds on the task-type adapter architecture in
`2026-08-02-generalizable-platform-and-tabular-adapter-design.md`. This is
the second adapter (`task_type: object_detection`), proving the platform
generalizes beyond tabular classification.

## Scope decisions already made

- **Real lightweight pretrained detector**, not a toy/mock — chosen
  deliberately over a fake detector because the point of this adapter is to
  prove the platform genuinely generalizes to a different kind of real
  model, not just that differently-shaped JSON can flow through the same
  pipes.
- **No image persistence** — only detection results (boxes, classes,
  confidences) are logged to Postgres, mirroring how the tabular adapter
  only logs feature values, not e.g. a photo of the physical flower. No new
  object-storage subsystem.

## Model choice

**Ultralytics YOLOv8n** (`ultralytics` package, depends on `torch`). Reasons:

- Turnkey API — load + inference is ~3 lines, returns boxes/classes/
  confidences directly, no manual NMS or output-decoding code needed.
- "n" (nano) is the smallest variant, ~6MB of weights — the _model_ stays
  small even though the _framework dependency_ (torch) doesn't.
- Ships with a real pretrained model (COCO classes) — no training step
  needed to get a working example adapter, unlike Iris which trains from
  scratch.

**Real cost, called out explicitly:** `ultralytics`+`torch` (CPU build) is a
few hundred MB installed, versus the tabular stack's current
scikit-learn/scipy footprint. This directly parallels the `Dockerfile.drift`
split done earlier this session (drift doesn't need FastAPI/scikit-learn, so
it got its own lean image) — the same reasoning applies here in reverse: the
_tabular_ serving path shouldn't pay torch's cost just because the vision
adapter exists.

**Decision: separate Docker Compose profiles**, not one image with every
framework installed:

- `Dockerfile` (existing, tabular — scikit-learn only) stays as-is.
- New `Dockerfile.vision` — `torch`/`ultralytics` only, no scikit-learn/
  fastapi duplication beyond what's needed to run the API shell.
- `docker-compose.yml` gets two `app` variants tagged with Compose
  [profiles](https://docs.docker.com/compose/how-tos/profiles/):
  `app-tabular` (profile `tabular`, default) and `app-vision` (profile
  `vision`). `docker compose --profile vision up` runs the vision stack;
  default `docker compose up` still runs tabular. `drift` similarly needs a
  profile-tagged variant per adapter, since the drift logic itself differs
  (see below).
- This keeps "one active model at a time" consistent with the tabular
  adapter's `ACTIVE_MODEL` pattern — you choose a profile at deploy time,
  not at request time.

## API

`POST /predict` accepts a `multipart/form-data` image upload
(`UploadFile`, FastAPI-native) rather than base64/JSON — standard practice
for image APIs, avoids encoding overhead.

Response:

```json
{
  "detections": [
    {"class_name": "person", "confidence": 0.92, "bbox": [x1, y1, x2, y2]},
    {"class_name": "dog", "confidence": 0.81, "bbox": [x1, y1, x2, y2]}
  ],
  "latency_ms": 143.2
}
```

`bbox` is `[x1, y1, x2, y2]` in pixel coordinates, matching Ultralytics'
native output format directly (no coordinate-system translation needed).

## Database

```sql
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
```

One request → zero-to-many detections (`ON DELETE CASCADE` so pruning a
request cleans up its detections automatically — relevant if a future
retention policy prunes `detection_requests` the way `drift_scores` is
already pruned).

`alerts` and `drift_scores` are reused unchanged from the shared schema —
no vision-specific columns needed there.

### Reference distribution

Tabular's reference distribution is sklearn's built-in Iris dataset — no
such built-in exists for object detection. The vision model package needs
its own small bundled reference image set (a `models/<name>/reference/`
directory of a few dozen permissively-licensed sample images). At startup,
`seed_reference_if_empty()`'s vision equivalent runs the detector once over
that reference set and stores the resulting per-image detection counts,
confidences, and detected classes as the reference distribution — mirroring
how Iris's 150 rows get seeded, just computed once via inference rather than
loaded verbatim from a dataset:

```sql
CREATE TABLE IF NOT EXISTS reference_detections (
    id          SERIAL PRIMARY KEY,
    image_name  TEXT NOT NULL,
    class_name  TEXT NOT NULL,
    confidence  FLOAT NOT NULL
);
```

**To decide during implementation, not blocking this design:** which
specific images to bundle. Needs to be a small set (repo size), permissively
licensed, and produce a reasonably stable/representative reference
distribution when run through YOLOv8n. A few dozen images from a
public-domain source is enough — this is a sourcing/curation task, not a
design fork.

## Drift detection

No embedding-based drift (that's a materially bigger lift — a separate
feature-extractor model, similarity computation, likely a vector store).
Instead, reuse the exact same `scipy.stats.ks_2samp`/`chisquare` primitives
tabular already uses, against **output-level aggregates** instead of input
features:

- `ks_detection_count` — KS test: recent per-image detection counts vs
  reference per-image detection counts. Catches drift like "the camera
  angle changed and now nothing is detected" or "a crowd scene is producing
  way more detections than the reference set ever did."
- `ks_confidence` — KS test: recent detection confidence values vs reference
  confidence values. Catches the model becoming systematically less sure
  (lighting/domain shift) even if the detection _count_ looks normal.
- `chi_class_distribution` — chi-squared test: recent detected-class counts
  vs reference detected-class counts. Directly mirrors tabular's
  `prediction_drift` check, just over detected object classes instead of
  predicted classes.

All three write to the shared `alerts`/`drift_scores` tables via the
existing `insert_alert`/`touch_alert`/`insert_drift_scores` helpers,
unmodified. The vision adapter's `check_drift()` has the same overall shape
as the tabular one (fetch recent, fetch reference, run statistical tests,
write scores, fire alerts on breach, prune old scores) — it's a genuine
parallel implementation, not a variant of the same function.

## Grafana

Separate dashboard file, `grafana/provisioning/dashboards/veille-vision.json`
(same datasource, `veille-postgres`, provisioned the same way). Panels:

- Request volume / latency (same shape as tabular's, querying
  `detection_requests` instead of `predictions`)
- Detections per request over time
- Confidence distribution
- Detected class mix (long-format, same auto-split approach as tabular's
  generalized class-distribution panel)
- Drift scores (`ks_detection_count`, `ks_confidence`, `chi_class_distribution`
  — same long-format pattern as tabular's KS panel)
- Active Alerts (literally the same panel definition as the tabular
  dashboard — `alerts` table is shared)

## Traffic simulator

New `scripts/simulate_vision_traffic.py`, mirroring `simulate_traffic.py`'s
`--phase normal|shifted` structure:

- `normal` — sends images sampled from the bundled reference set (or a
  held-out split of it), producing in-distribution detection statistics.
- `shifted` — sends images chosen/transformed to plausibly drift the
  output distribution (fewer/more objects, different class mix, or
  degraded image quality to depress confidence). Exact transformation
  approach is an implementation detail, not a design fork — the goal is
  just "produces a KS/chi-squared breach," same as tabular's ×3 petal
  scaling does today.

## Testing

- Unit tests with a mocked model (no real torch inference in fast tests) —
  same pattern as `tests/test_drift.py` mocking `app.db`.
- One integration-style test that actually runs YOLOv8n on a real bundled
  sample image and asserts the response shape (at least one detection with
  a plausible class/confidence/bbox) — this one is inherently slower (real
  CPU inference) and heavier (needs torch installed), so it should live
  separately from the fast default test run, likely skipped unless
  `ultralytics` is installed, mirroring how `test_drift_integration.py`
  skips without `POSTGRES_DSN`.
- CI implication: the existing `test` job installs `requirements.txt` only;
  running the real-inference test in CI means either adding
  `requirements-vision.txt` to that job (slower CI, bigger runner download)
  or accepting that this one test only runs when `--profile vision` is
  actually exercised. Worth a explicit decision during implementation, not
  blocking this design — leaning toward _not_ adding torch to the default CI
  test job, to keep CI fast for the common (tabular) path.

## Open risks / to verify during implementation

- Reference image set sourcing/licensing (noted above).
- Actual behavior of the "shifted" transformation needs empirical tuning
  once real images are in hand — same as tabular's ×3 scale factor was
  presumably tuned to reliably breach the KS threshold.
- CPU inference latency for YOLOv8n needs to be measured on whatever host
  actually runs this — if it's too slow for a live demo (`--continuous`
  traffic mode), that's a real UX problem worth knowing about early rather
  than discovering during implementation.
