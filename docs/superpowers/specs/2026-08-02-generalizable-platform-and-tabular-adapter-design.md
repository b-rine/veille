# Generalizable ML Observability Platform — Architecture + Tabular Adapter

## Motivation

Veille started as an observability platform built around one intentionally
trivial model (Iris RandomForestClassifier) — the point was always the
serving/logging/drift-detection/dashboard layer, not the model. The next
phase makes that generalizable: Veille should support swapping in different
models, and eventually different _kinds_ of models (tabular classifiers
today, object detection next, more later), without rebuilding the platform
each time.

This doc covers two things:

1. The shared architecture that makes the platform extensible to new model
   types over time (the "task-type adapter" pattern).
2. The concrete design for the first adapter: tabular classification,
   replacing the current Iris-only hardcoded implementation.

A second spec (`2026-08-02-object-detection-adapter-design.md`) covers the
second adapter, object detection, built on the same architecture.

## Scope decisions already made

- Model support starts with **tabular classification** (any scikit-learn-style
  classifier with `.predict()`/`.predict_proba()` over a configurable set of
  named numeric features) and **object detection** as the second adapter.
  Regression is explicitly out of scope for now.
- Feature values are stored in Postgres as **JSONB**, not fixed named
  columns — the only way to support an arbitrary, per-model feature set.
- No data migration path from the current Iris-only schema — there's no
  production data at stake, so the schema changes ship as a clean
  `sql/init.sql` rewrite against a fresh volume.

## Architecture: task-type adapters

Each model is a self-contained **model package**: a directory under
`models/<name>/` containing the serialized model file plus a `config.yaml`
describing how to use it:

```yaml
task_type: tabular_classification
feature_names: [sepal_length, sepal_width, petal_length, petal_width]
class_names: [setosa, versicolor, virginica]
```

An `ACTIVE_MODEL` env var (default `iris`) tells the app and drift services
which `models/<name>/` directory to load at startup. Swapping models means:
drop a new `models/<yours>/` directory in place, set `ACTIVE_MODEL`, restart
the `app` and `drift` services. No hot-reload — a model swap is a
deployment, same as swapping any other service version.

`task_type` is the dispatch key. Each task type is implemented as an
**adapter**: a small Python module implementing a common shape —

- `load(config) -> Model` — load the serialized model from the package dir
- `predict(model, raw_input) -> result` — run inference
- `log_result(result)` — persist to the task type's own DB tables
- `check_drift()` — the task type's own drift logic, but writing to the
  **shared** `alerts`/`drift_scores` tables (see below)

`app/main.py` and `drift/detector.py` become thin dispatchers: read
`ACTIVE_MODEL`'s `task_type`, load the matching adapter module, delegate to
it. Adding a third model type later means writing a new adapter module, not
touching the dispatch shell.

### What's shared across every adapter, unconditionally

- `alerts` and `drift_scores` tables are already schema-generic
  (`metric_name`/`score`, `alert_type`/`feature_name`/`score`) — they don't
  encode anything about _what_ a metric means. Every adapter's drift checks
  write to these same two tables, using whatever metric names make sense for
  that task type (e.g. `ks_petal_length` for tabular, `ks_detection_count`
  for vision). **No changes needed to these tables for any current or future
  adapter.**
- The cooldown/refresh logic in `drift/detector.py`'s `_fire_alert()`, the
  `insert_alert`/`touch_alert`/`insert_drift_scores`/`prune_drift_scores`
  helpers in `app/db.py`, and the Active Alerts Grafana panel are all
  task-type-agnostic already and need zero changes.
- Docker Compose, the Postgres container, and the overall request→log→drift→
  dashboard flow are shared infrastructure, not part of any adapter.

### What's per-adapter

- Request/response schema (what a client sends/gets back)
- DB tables for the _inputs and raw outputs_ specific to that task type
  (tabular: `predictions`/`reference_samples`; vision: see the CV spec)
- The specific statistical checks run against those inputs/outputs
- The Grafana dashboard (each task type gets its **own** dashboard JSON file,
  not shared panels with conditional logic — cleaner than one dashboard
  trying to represent two different data shapes)
- Traffic simulator script

## Tabular adapter design

### API

`PredictRequest` drops its four hardcoded named fields (`sepal_length`, ...)
for a generic body: a flat JSON object of `{feature_name: value}` pairs,
validated at request time against the active model's `feature_names`. This
is a **wire-compatible** change for existing Iris clients — a JSON object
with keys `sepal_length`/`sepal_width`/`petal_length`/`petal_width` looks
identical whether it's validated by four hardcoded Pydantic fields or a
generic dict checked against config. `curl` examples, `simulate_traffic.py`,
and any external client keep working unchanged for the Iris model.

The Iris-specific `gt=0` validator is dropped — positivity isn't a universal
property of arbitrary features. Per-feature range validation could be added
as optional model-config metadata later; not part of this pass.

`PredictResponse` (`prediction`, `class_name`, `confidence`) is unchanged —
classification-only means this shape still fits.

`app/model.py`'s `predict()` builds the feature vector by reading
`config.feature_names` in order and pulling each value from the request
dict, guaranteeing the vector matches the order the model was trained on
regardless of the JSON's key order.

### Database

```sql
-- replaces the 4 named float columns
ALTER predictions:
  features JSONB NOT NULL          -- {"sepal_length": 5.1, ...}
  prediction INTEGER NOT NULL       -- unchanged
  prediction_label TEXT NOT NULL    -- NEW: denormalized class name, so
                                     -- Grafana doesn't need a config lookup
  confidence, latency_ms, ts        -- unchanged

ALTER reference_samples:
  features JSONB NOT NULL
  label INTEGER NOT NULL            -- unchanged
```

`app/db.py`'s `insert_prediction`, `fetch_recent_predictions`,
`fetch_reference_samples`, and `seed_reference_if_empty` change to
read/write the `features` JSONB column instead of four named columns.
`seed_reference_if_empty` needs a data source per model package — for the
Iris package this stays `sklearn.datasets.load_iris()`; a model package
without a built-in reference dataset would need to ship its own reference
CSV (not needed for Iris, worth a one-line note in the model package
convention for future models).

### Drift detection

`drift/detector.py`'s `FEATURES` list and the hardcoded `np.zeros(3)` /
`len(recent) / 3` in the chi-squared check both become config-driven:
`FEATURES = config.feature_names`, `num_classes = len(config.class_names)`.
The KS-per-feature loop and the chi-squared prediction-drift check are
otherwise unchanged — they were already correctly generic over "however
many features/classes there are," just fed hardcoded constants.

### Grafana

Two panels currently pivot into hardcoded named columns and need to change
their query shape (not their purpose):

- **Feature Drift Scores (KS statistic)** currently does
  `MAX(CASE WHEN metric_name = 'ks_petal_length' THEN score END) AS
petal_length` for each of the 4 known features. Switch to a "long format"
  query — `SELECT ts AS time, metric_name, score FROM drift_scores WHERE
metric_name LIKE 'ks_%'` — and let Grafana's Postgres data source
  auto-split the extra text column into one series per distinct
  `metric_name`, however many there are. To be verified empirically before
  implementation (this is standard Grafana time-series behavior, but must be
  confirmed against this project's actual Grafana version).
- **Prediction Class Distribution** currently pivots
  `SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END) AS setosa` for each of 3
  known classes. Switch to `SELECT date_trunc('minute', ts) AS time,
prediction_label, COUNT(*) FROM predictions GROUP BY 1, 2` in long format,
  same auto-split behavior. This is _why_ `prediction_label` is being added
  to the `predictions` table — grouping by the raw integer `prediction`
  would show unlabeled series.

All other panels (Request Volume, Latency, Prediction Confidence,
Prediction Drift chi-squared, Active Alerts) are already generic and need no
changes.

### Model package

`model/train.py` is restructured to write `models/iris/model.pkl` +
`models/iris/config.yaml` instead of `model/iris_rf.pkl`, establishing the
convention any future model package follows. It remains Iris-specific — it's
the reference _example_ of a training script producing a valid model
package, not a generic trainer.

## Testing

- `tests/test_schemas.py` updates for the generic `dict[str, float]` request
  shape (valid dict, missing feature key, extra unknown key, non-numeric
  value).
- `tests/test_model.py` updates to load config-driven feature order instead
  of hardcoded field names; the known-setosa-sample assertion stays as a
  regression check against the same trained model.
- `tests/test_drift.py`/`tests/test_drift_integration.py` need their mocked/
  seeded data reshaped to use `features` dicts instead of named kwargs, but
  the assertions on chi-squared/KS behavior are unchanged in spirit.
- New: a config-loading test (missing config file, malformed YAML, feature
  count mismatch between config and a real predict call).

## Open risk / to verify during implementation

- The Grafana long-format auto-split behavior described above is an
  assumption based on standard Grafana Postgres data source behavior, not
  yet verified against this project's pinned Grafana version (13.1.1). Must
  be checked live (same way every other Grafana change this project has
  made was checked) before considering the dashboard migration done. If it
  doesn't behave as expected, the fallback is Grafana template variables
  (`$feature`) with a dropdown, at the cost of losing the current "see all
  features overlaid at once" comparison view.
