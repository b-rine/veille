import json
import os
import time

import numpy as np
from apscheduler.schedulers.blocking import BlockingScheduler
from scipy.stats import ks_2samp

from app.config import get_config
from app.db import (
    init_pool,
    insert_alert,
    insert_drift_scores,
    prune_drift_scores,
    touch_alert,
)
from app.regression_db import (
    fetch_recent_regression_predictions,
    fetch_regression_reference_samples,
    fetch_regression_reference_targets,
)

DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", 100))
DRIFT_INTERVAL_SECONDS = int(os.getenv("DRIFT_INTERVAL_SECONDS", 300))
DRIFT_KS_THRESHOLD = float(os.getenv("DRIFT_KS_THRESHOLD", 0.3))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", 1800))
DRIFT_SCORES_RETENTION_DAYS = int(os.getenv("DRIFT_SCORES_RETENTION_DAYS", 30))

# Tracks the current alert "episode" per (alert_type, feature_name), same
# cooldown/refresh pattern as drift/detector.py.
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
    recent = fetch_recent_regression_predictions(DRIFT_WINDOW)
    if not recent:
        print(json.dumps({"event": "skip", "reason": "no predictions yet"}), flush=True)
        return

    if len(recent) < DRIFT_WINDOW:
        print(
            json.dumps(
                {"event": "skip", "reason": "window not full", "window": len(recent)}
            ),
            flush=True,
        )
        return

    reference = fetch_regression_reference_samples()
    reference_targets = fetch_regression_reference_targets()
    config = get_config()
    features = config.feature_names

    scores = {}
    alerts_fired = []

    # --- prediction drift (KS test: recent predictions vs reference targets) ---
    recent_predictions = np.array([r["prediction"] for r in recent])
    ks_stat, _ = ks_2samp(recent_predictions, np.array(reference_targets))
    scores["ks_prediction"] = round(float(ks_stat), 6)
    if ks_stat > DRIFT_KS_THRESHOLD:
        _fire_alert("prediction_drift", None, float(ks_stat), DRIFT_KS_THRESHOLD)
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


def main():
    # Force config load now: a bad ACTIVE_MODEL would otherwise only surface
    # inside check_drift(), where APScheduler's default executor swallows
    # exceptions and just logs them instead of crashing the process.
    get_config()
    init_pool()
    print(
        json.dumps(
            {
                "event": "startup",
                "interval_seconds": DRIFT_INTERVAL_SECONDS,
                "ks_threshold": DRIFT_KS_THRESHOLD,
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
