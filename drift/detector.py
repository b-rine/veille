import json
import math
import os
import time
from datetime import datetime

import numpy as np
from apscheduler.schedulers.blocking import BlockingScheduler
from scipy.stats import MonteCarloMethod, chi2_contingency, ks_2samp

from app.config import get_config
from app.db import (
    fetch_recent_predictions,
    fetch_reference_samples,
    init_pool,
    insert_alert,
    insert_drift_scores,
    prune_drift_scores,
    prune_predictions,
    touch_alert,
)

DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", 100))
DRIFT_INTERVAL_SECONDS = int(os.getenv("DRIFT_INTERVAL_SECONDS", 300))
DRIFT_KS_THRESHOLD = float(os.getenv("DRIFT_KS_THRESHOLD", 0.3))
DRIFT_CHI_PVALUE = float(os.getenv("DRIFT_CHI_PVALUE", 0.05))
if not 1e-5 <= DRIFT_CHI_PVALUE < 1:
    raise ValueError("DRIFT_CHI_PVALUE must be at least 0.00001 and below 1")
# The smallest p-value a simulation can report is 1 / (resamples + 1).
CHI_RESAMPLES = max(9_999, math.ceil(10 / DRIFT_CHI_PVALUE))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", 1800))
PREDICTIONS_RETENTION_HOURS = int(os.getenv("PREDICTIONS_RETENTION_HOURS", 24))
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
    _score_drift()
    prune_drift_scores(DRIFT_SCORES_RETENTION_DAYS)


def _score_drift():
    recent = fetch_recent_predictions(
        DRIFT_WINDOW, max_age_hours=PREDICTIONS_RETENTION_HOURS
    )
    if not recent:
        print(json.dumps({"event": "skip", "reason": "no predictions yet"}), flush=True)
        return
    # Small windows make KS and chi-squared fire on noise, e.g. right after a restart.
    if len(recent) < DRIFT_WINDOW:
        print(
            json.dumps(
                {"event": "skip", "reason": "window not full", "window": len(recent)}
            ),
            flush=True,
        )
        return

    config = get_config()
    features = config.feature_names
    num_classes = len(config.class_names)
    feature_names = set(features)
    reference = []
    reference_counts = np.zeros(num_classes, dtype=int)
    for sample, label in fetch_reference_samples():
        if (
            isinstance(sample, dict)
            and sample.keys() == feature_names
            and 0 <= label < num_classes
            and all(
                type(value) is int or (type(value) is float and math.isfinite(value))
                for value in sample.values()
            )
        ):
            reference.append(sample)
            reference_counts[label] += 1
    if not reference:
        print(
            json.dumps({"event": "skip", "reason": "no compatible reference samples"}),
            flush=True,
        )
        return

    scores = {}
    alerts_fired = []

    # --- prediction distribution drift (chi-squared) ---
    counts = np.zeros(num_classes, dtype=int)
    for row in recent:
        counts[row["prediction"]] += 1
    table = np.stack((reference_counts, counts))
    table = table[:, table.any(axis=0)]
    if table.shape[1] == 1:
        chi_stat, p_value = 0.0, 1.0
    else:
        result = chi2_contingency(
            table,
            correction=False,
            method=MonteCarloMethod(n_resamples=CHI_RESAMPLES, batch=10_000, rng=42),
        )
        chi_stat, p_value = result.statistic, result.pvalue
    scores["prediction_chi_pvalue"] = round(float(p_value), 6)
    scores["prediction_chi_stat"] = round(float(chi_stat), 6)
    if p_value < DRIFT_CHI_PVALUE:
        _fire_alert("prediction_drift", None, float(p_value), DRIFT_CHI_PVALUE)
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


def prune_old_data():
    try:
        prune_predictions(PREDICTIONS_RETENTION_HOURS)
    except Exception as error:
        print(json.dumps({"event": "prune_error", "error": str(error)}), flush=True)


def main():
    # Force config load now: a bad ACTIVE_MODEL would otherwise only surface
    # inside check_drift(), where APScheduler's default executor swallows
    # exceptions and just logs them instead of crashing the process.
    get_config()
    if PREDICTIONS_RETENTION_HOURS <= 0:
        raise SystemExit(
            "PREDICTIONS_RETENTION_HOURS must be a positive number of hours"
        )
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
    for job in (check_drift, prune_old_data):
        scheduler.add_job(
            job,
            "interval",
            seconds=DRIFT_INTERVAL_SECONDS,
            next_run_time=datetime.now(),
        )
    scheduler.start()


if __name__ == "__main__":
    main()
