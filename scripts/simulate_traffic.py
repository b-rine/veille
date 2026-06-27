import argparse
import json
import time
import urllib.request
from collections import Counter
from urllib.parse import urlparse

import numpy as np
from sklearn.datasets import load_iris

CLASSES = {0: "setosa", 1: "versicolor", 2: "virginica"}


def send_request(url: str, features: dict) -> int:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["normal", "shifted"], required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--delay", type=float, default=50, help="ms between requests")
    args = parser.parse_args()

    iris = load_iris()
    X = iris.data
    rng = np.random.default_rng()

    counts = Counter()

    for i in range(args.count):
        row = X[rng.integers(len(X))].copy()

        if args.phase == "normal":
            row += rng.normal(0, 0.05, size=row.shape)
            row = np.maximum(row, 0.01)
        else:
            row[2] *= 3  # petal_length
            row[3] *= 3  # petal_width

        features = {
            "sepal_length": float(row[0]),
            "sepal_width": float(row[1]),
            "petal_length": float(row[2]),
            "petal_width": float(row[3]),
        }

        prediction = send_request(args.url, features)
        counts[prediction] += 1

        dist = " | ".join(f"{CLASSES[c]}: {counts[c]}" for c in sorted(counts))
        print(f"[{i + 1:>3}/{args.count}] {dist}", flush=True)

        if args.delay > 0:
            time.sleep(args.delay / 1000)


if __name__ == "__main__":
    main()
