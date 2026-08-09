# Embeddings-Based Drift Detection for the Vision Adapter

The last item on Veille's "Platform generalization" roadmap: the object
detection adapter's drift detection today is output-level only (detection
count, confidence, class mix via `scipy.stats`), which can't see the case
its own design spec called out at the time — the model producing the same
label/confidence/count profile on visually different content. This was
deliberately deferred at that spec's own design time as "a materially
bigger lift — a separate feature-extractor model, similarity computation,
likely a vector store."

This design delivers that capability while deliberately avoiding the vector
store: a small pretrained CNN extracts one whole-image embedding per
request, embeddings are stored as plain Postgres arrays, and the drift
check itself reduces to the same `ks_2samp` primitive already used
everywhere else in this codebase. Nothing here needs a new kind of
infrastructure — consistent with this project's established preference
(no Prometheus server, no webhook alerting, no vector database) for the
smallest piece of real infrastructure that does the job.

## Why this doesn't reopen `Dockerfile.vision-drift`'s cost tradeoff

`drift-vision` runs from a deliberately lean, torch-free image
(`Dockerfile.vision-drift`), built specifically because `drift/vision_detector.py`
never needed `ultralytics`/`app.vision_model` — a ~9GB image-size saving
documented in CLAUDE.md's Roadmap notes. If embedding computation happened
inside the drift job, it would need torch back, undoing that optimization,
and would additionally need the original request images retained or
re-fetchable — which today's schema doesn't do (only detection metadata is
stored, never the image bytes).

Instead, embeddings are computed once, in `app-vision`, at the moment of
inference — the one place in the whole pipeline that already has torch
loaded and the image bytes in hand. The result (a fixed-length float vector)
is stored in Postgres. `drift-vision` stays exactly as lean as it is today:
it reads stored vectors and does the rest with plain numpy, no ML library
of any kind.

## Embedding model

`torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` with
its final classification layer removed, used as a fixed feature extractor
(no fine-tuning) — pooled output is a 512-dimensional vector per image.
`torchvision` needs **no new dependency**: it's already installed
transitively via `ultralytics` (confirmed: `torchvision==0.28.0` present in
the existing dev venv). `embed()`'s use of `PIL.Image` is likewise already
available transitively (`pillow==12.3.0` present, pulled in by `ultralytics`
itself) — neither needs adding to `requirements-vision.txt`. This was
chosen over CLIP specifically to avoid
adding a new dependency and a new model download to an already-large vision
image — proportionate to this project's portfolio-demo scope, not a
production-grade embedding choice.

`app/vision_model.py` gains a second lazy-loaded model, mirroring the
existing `_load()` pattern for YOLO:

```python
_embedder = None


def _load_embedder():
    global _embedder
    if _embedder is None:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = torch.nn.Identity()  # drop the classification head
        model.eval()
        _embedder = model
    return _embedder


def embed(image_path: str) -> list[float]:
    import torch
    from PIL import Image
    from torchvision.models import ResNet18_Weights

    model = _load_embedder()
    preprocess = ResNet18_Weights.IMAGENET1K_V1.transforms()
    image = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        vector = model(preprocess(image).unsqueeze(0))[0]
    return vector.tolist()
```

Unlike `yolov8n.pt` (which downloads into the current working directory,
requiring the `.gitignore`/`chown` handling `Dockerfile.vision` already has),
`torchvision`'s pretrained weights download to torch's own cache directory
(`~/.cache/torch/hub/checkpoints/`, controlled by `TORCH_HOME`), not the
repo tree — no new `.gitignore` entry needed, but the implementation plan
must confirm `appuser` can write there inside the container (same class of
check `Dockerfile.vision`'s existing YOLO-download fix already established).

## Data model — additive only, no existing table altered

```sql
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

`detection_embeddings` is a new table (one row per request, FK to
`detection_requests`) rather than a new column on `detection_requests`
itself — keeping this project's unbroken convention across all three
adapters so far: every new capability has been a new table, never an
`ALTER` on an existing one. A nullable column addition would have been
technically safe, but this preserves the pattern with zero exceptions and
zero deploy risk to an already-running host with an existing `postgres_data`
volume (picked up automatically via the already-automated idempotent
`sql/init.sql` re-apply, same as every prior additive table).

`reference_embeddings` seeds from the same two bundled `ultralytics.ASSETS`
images `reference_detections` already seeds from — no expansion of the
reference image set, which stays a separate, out-of-scope concern.
`app/vision_db.py` gains:

- `insert_detection_embedding(request_id: int, embedding: list[float]) -> None`
- `fetch_recent_embeddings(window: int) -> list[list[float]]`
- `fetch_reference_embeddings() -> list[list[float]]`
- `seed_reference_embeddings_if_empty() -> None` — mirrors
  `seed_reference_detections_if_empty()`'s shape exactly, calling
  `app.vision_model.embed()` instead of `detect()` per bundled image.

`app/vision_main.py`'s `lifespan` gains a call to
`seed_reference_embeddings_if_empty()` alongside the existing
`seed_reference_detections_if_empty()` call. The `/predict` handler computes
an embedding via `embed()` in the same request (image bytes are already in
hand from the existing `tempfile.NamedTemporaryFile` write) and persists it
via `insert_detection_embedding()`, alongside the existing
`insert_detection_request()` call.

**Necessary small interface change:** `insert_detection_embedding()` needs
the new request's id to satisfy `detection_embeddings`' foreign key, but
`insert_detection_request()` today returns `None` — it fetches the id
internally (`RETURNING id`) only to link `detections` rows, never surfacing
it to its caller. `insert_detection_request()`'s signature changes from
`-> None` to `-> int`, returning that same id. This is the one existing
function this design modifies; every other change is new code.

## Drift check

`drift/vision_detector.py` gains a fourth check, alongside the existing
three (`ks_detection_count`, `ks_confidence`, `chi_class_distribution`):

1. Fetch all `reference_embeddings`; compute their centroid (element-wise
   mean vector) once per cycle.
2. Reduce every embedding — both the reference set and the recent window —
   to a single scalar: cosine similarity to that centroid.
3. Run `ks_2samp(recent_similarities, reference_similarities)`, reusing
   `DRIFT_KS_THRESHOLD` (no new env var — same statistic, same units as
   every other KS-based check in this codebase).
4. New metric name `ks_embedding_similarity`, new alert type
   `embedding_drift` — both following the existing naming convention
   exactly (`ks_<what>`, `<what>_drift`).

This reduction (full embedding → one similarity scalar) is what lets the
check reuse `ks_2samp` instead of needing a genuine multivariate two-sample
test (e.g. Maximum Mean Discrepancy) implemented from scratch — a
deliberate scope choice, not an oversight: a proper MMD-based test would be
more statistically rigorous but is materially more code, unproven in this
codebase, and not needed to demonstrate the core capability (catching
visual drift the output-level stats can't see).

`check_drift()`'s existing skip-if-no-reference-data guard extends
naturally to this check (skip if `reference_embeddings` is empty, same as
the existing skip if `reference_detections` is empty).

## Grafana

One new panel on the vision dashboard (`veille-vision.json`): "Embedding
Similarity Drift (KS)", same visual style (timeseries, threshold line at
0.3) as the existing "Detection Drift Scores (KS)" panel, querying
`drift_scores` where `metric_name = 'ks_embedding_similarity'`.

## Testing

Mirrors the existing three-tier vision test structure:

- **Model-layer unit tests** (`tests/test_vision_model.py`, extended) —
  mock the underlying `resnet18`/preprocessing call (same style as the
  existing `test_detect_parses_boxes_into_detections`'s `_FakeModel`
  pattern), assert `embed()` returns a fixed-length float list.
- **Drift-logic unit tests** (`tests/test_vision_drift.py`, extended) —
  mock `fetch_recent_embeddings`/`fetch_reference_embeddings`, assert the
  centroid/cosine-similarity/KS pipeline fires `embedding_drift` on a
  deliberately shifted synthetic embedding set and not on a matching one.
- **DB integration test** (`tests/test_vision_db_integration.py`, extended)
  — real Postgres, round-trips a `FLOAT[]` embedding through
  `insert_detection_embedding()`/`fetch_recent_embeddings()`, and exercises
  `seed_reference_embeddings_if_empty()`'s idempotency.
- **Real-inference test** (`tests/test_vision_real_inference.py`, extended)
  — like the existing real-YOLO test, one test that actually loads
  `resnet18` and runs `embed()` against a bundled `ultralytics.ASSETS`
  image, confirming the real model/preprocessing pipeline works end to end
  (this is the test that would have caught issues like `Dockerfile.vision`'s
  missing system libraries or write-permission gaps, had those existed for
  this model too).

## Out of scope

- Expanding the reference image set beyond the two bundled `ultralytics.ASSETS`
  images — separate, pre-existing concern, untouched by this design.
- Per-detected-object embeddings (cropping and embedding each bounding box
  individually) — whole-image embedding only, for this first version.
- A proper multivariate two-sample test (MMD or similar) in place of the
  similarity-to-centroid + KS reduction — noted above as a deliberate scope
  choice.
- `pgvector` or any dedicated vector store/index — plain `FLOAT[]` columns
  are sufficient at this project's scale (a handful of reference vectors, a
  `DRIFT_WINDOW`-sized recent set, default 100).
