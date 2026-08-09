import json
import os
import time

import numpy as np
from apscheduler.schedulers.blocking import BlockingScheduler
from scipy.stats import chisquare, ks_2samp

from app.db import (
    init_pool,
    insert_alert,
    insert_drift_scores,
    prune_drift_scores,
    touch_alert,
)
from app.vision_db import (
    fetch_recent_detection_stats,
    fetch_recent_embeddings,
    fetch_reference_detection_stats,
    fetch_reference_embeddings,
)

DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", 100))
DRIFT_INTERVAL_SECONDS = int(os.getenv("DRIFT_INTERVAL_SECONDS", 300))
DRIFT_KS_THRESHOLD = float(os.getenv("DRIFT_KS_THRESHOLD", 0.3))
DRIFT_CHI_PVALUE = float(os.getenv("DRIFT_CHI_PVALUE", 0.05))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", 1800))
DRIFT_SCORES_RETENTION_DAYS = int(os.getenv("DRIFT_SCORES_RETENTION_DAYS", 30))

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


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def check_drift():
    recent = fetch_recent_detection_stats(DRIFT_WINDOW)
    if not recent:
        print(json.dumps({"event": "skip", "reason": "no requests yet"}), flush=True)
        return

    reference = fetch_reference_detection_stats()
    if not reference["confidences"]:
        print(
            json.dumps({"event": "skip", "reason": "no reference detections seeded"}),
            flush=True,
        )
        return

    scores = {}
    alerts_fired = []

    # --- detections-per-request drift (KS test) ---
    rec_counts = np.array([r["detection_count"] for r in recent])
    ref_counts = np.array(list(reference["detection_counts_by_image"].values()))
    ks_stat, _ = ks_2samp(rec_counts, ref_counts)
    scores["ks_detection_count"] = round(float(ks_stat), 6)
    if ks_stat > DRIFT_KS_THRESHOLD:
        _fire_alert("detection_count_drift", None, float(ks_stat), DRIFT_KS_THRESHOLD)
        alerts_fired.append("detection_count_drift")

    # --- confidence drift (KS test) ---
    rec_confidences = np.array([c for r in recent for c in r["confidences"]])
    ref_confidences = np.array(reference["confidences"])
    if len(rec_confidences) > 0:
        ks_stat, _ = ks_2samp(rec_confidences, ref_confidences)
        scores["ks_confidence"] = round(float(ks_stat), 6)
        if ks_stat > DRIFT_KS_THRESHOLD:
            _fire_alert("confidence_drift", None, float(ks_stat), DRIFT_KS_THRESHOLD)
            alerts_fired.append("confidence_drift")

    # --- detected-class distribution drift (chi-squared) ---
    rec_classes = [c for r in recent for c in r["class_names"]]
    ref_classes = reference["class_names"]
    all_classes = sorted(set(rec_classes) | set(ref_classes))
    if rec_classes and all_classes:
        rec_class_counts = np.array(
            [rec_classes.count(c) for c in all_classes], dtype=float
        )
        ref_class_counts = np.array(
            [ref_classes.count(c) for c in all_classes], dtype=float
        )
        ref_total = ref_class_counts.sum()
        if ref_total > 0:
            # scipy's chisquare requires f_obs and f_exp to sum to the same
            # total -- rescale the reference distribution's shape onto the
            # recent sample's total count.
            expected = ref_class_counts / ref_total * rec_class_counts.sum()
            expected = np.where(expected == 0, 1e-6, expected)
            # re-normalize: substituting the epsilon above nudges the total
            # away from rec_class_counts.sum() by a hair, which is enough to
            # trip scipy's strict f_obs/f_exp sum-tolerance check.
            expected = expected / expected.sum() * rec_class_counts.sum()
            chi_stat, p_value = chisquare(rec_class_counts, f_exp=expected)
            scores["chi_class_distribution_pvalue"] = round(float(p_value), 6)
            scores["chi_class_distribution_stat"] = round(float(chi_stat), 6)
            if p_value < DRIFT_CHI_PVALUE:
                _fire_alert(
                    "class_distribution_drift", None, float(chi_stat), DRIFT_CHI_PVALUE
                )
                alerts_fired.append("class_distribution_drift")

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

    insert_drift_scores(scores)
    prune_drift_scores(DRIFT_SCORES_RETENTION_DAYS)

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
    scheduler.add_job(
        check_drift,
        "interval",
        seconds=DRIFT_INTERVAL_SECONDS,
        next_run_time=__import__("datetime").datetime.now(),
    )
    scheduler.start()


if __name__ == "__main__":
    main()
