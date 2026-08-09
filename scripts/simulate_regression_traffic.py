import argparse
import json
import time
import urllib.request
from urllib.parse import urlparse

import numpy as np
from sklearn.datasets import load_diabetes

FEATURE_NAMES = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]


def send_request(url: str, features: dict) -> float:
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Only http/https schemes are permitted, got: {url!r}")
    payload = json.dumps(features).encode()
    req = urllib.request.Request(
        f"{url}/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:  # nosec B310 — scheme validated above
        return json.loads(resp.read())["prediction"]


def build_features(phase: str, X: np.ndarray, rng: np.random.Generator) -> dict:
    row = X[rng.integers(len(X))].copy()

    if phase == "normal":
        noise = rng.normal(0, 0.01, size=row.shape)
        sex_idx = FEATURE_NAMES.index("sex")
        noise[sex_idx] = 0.0
        row += noise
    else:
        bmi_idx = FEATURE_NAMES.index("bmi")
        bp_idx = FEATURE_NAMES.index("bp")
        row[bmi_idx] += 0.08
        row[bp_idx] += 0.08

    return dict(zip(FEATURE_NAMES, map(float, row), strict=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["normal", "shifted"], required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--delay", type=float, default=50, help="ms between requests")
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="run indefinitely at --rate req/s instead of stopping after --count",
    )
    parser.add_argument(
        "--rate", type=float, default=5.0, help="requests per second when --continuous"
    )
    args = parser.parse_args()

    diabetes = load_diabetes()
    X = diabetes.data
    rng = np.random.default_rng()

    if args.continuous:
        delay_seconds = 1 / args.rate if args.rate > 0 else 0
        i = 0
        try:
            while True:
                features = build_features(args.phase, X, rng)
                prediction = send_request(args.url, features)
                i += 1
                print(f"[{i}] prediction={prediction:.1f}", flush=True)
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
        except KeyboardInterrupt:
            print(f"\nStopped after {i} requests.")
        return

    for i in range(args.count):
        features = build_features(args.phase, X, rng)
        prediction = send_request(args.url, features)
        print(f"[{i + 1:>3}/{args.count}] prediction={prediction:.1f}", flush=True)
        if args.delay > 0:
            time.sleep(args.delay / 1000)


if __name__ == "__main__":
    main()
