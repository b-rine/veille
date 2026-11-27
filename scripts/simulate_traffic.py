import argparse
import json
import os
import re
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from queue import Empty, Queue
from select import select
from threading import Thread
from urllib.error import URLError
from urllib.parse import urlparse

import numpy as np
from sklearn.datasets import load_iris

LIVENESS_FILE = Path(tempfile.gettempdir()) / "simulator-alive"
HEARTBEAT_SECONDS = 30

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
    with urllib.request.urlopen(
        req, timeout=10
    ) as resp:  # nosec B310 — scheme validated above
        return json.loads(resp.read())["prediction"]


def parse_cycle(spec: str) -> tuple[tuple[str, int], ...]:
    units = {"s": 1, "m": 60, "h": 3600}
    cycle = []
    for item in spec.split(","):
        match = re.fullmatch(r"(normal|shifted)=([0-9]+)([smh])", item)
        if not match or int(match[2]) == 0:
            raise ValueError(f"Invalid cycle entry: {item!r}")
        phase, duration, unit = match.groups()
        cycle.append((phase, int(duration) * units[unit]))
    if {phase for phase, _ in cycle} != {"normal", "shifted"}:
        raise ValueError("The cycle must include both normal and shifted phases")
    return tuple(cycle)


def phase_at(cycle: tuple[tuple[str, int], ...], elapsed_seconds: float) -> str:
    offset = elapsed_seconds % sum(duration for _, duration in cycle)
    for phase, duration in cycle:
        if offset < duration:
            return phase
        offset -= duration
    return cycle[-1][0]


class RoundRobinSampler:
    def __init__(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator):
        self.rows = [X[y == label] for label in np.unique(y)]
        self.bags: list[list[int]] = [[] for _ in self.rows]
        self.rng = rng
        self.next_class = 0

    def sample(self) -> np.ndarray:
        index = self.next_class
        self.next_class = (index + 1) % len(self.rows)
        bag = self.bags[index]
        rows = self.rows[index]
        if not bag:
            bag.extend(self.rng.permutation(len(rows)))
        return rows[bag.pop()].copy()


def build_features(
    phase: str,
    X: np.ndarray,
    rng: np.random.Generator,
    sampler: RoundRobinSampler | None = None,
) -> dict:
    row = sampler.sample() if sampler is not None else X[rng.integers(len(X))].copy()

    if phase == "normal":
        row += rng.normal(0, 0.05, size=row.shape)
        row = np.maximum(row, 0.01)
    else:
        row[2] *= 3  # petal_length
        row[3] *= 3  # petal_width

    return {
        "sepal_length": float(row[0]),
        "sepal_width": float(row[1]),
        "petal_length": float(row[2]),
        "petal_width": float(row[3]),
    }


def log_error(event: str, error: Exception):
    print(json.dumps({"event": event, "error": str(error)}), flush=True)


def record_phase(recorder, phase: str, *, transition: bool):
    from psycopg2 import InterfaceError, OperationalError

    try:
        if transition:
            recorder.set_phase(phase)
        else:
            recorder.heartbeat(phase)
    except (OperationalError, InterfaceError) as error:
        log_error("phase_connection_error", error)
        recorder.close()
        try:
            recorder.connect()
            recorder.set_phase(phase)
        except (OperationalError, InterfaceError):
            recorder.close()
            raise


def wait_for_postgres(conn, *, clock=time.monotonic):
    from psycopg2 import OperationalError
    from psycopg2.extensions import POLL_OK, POLL_READ, POLL_WRITE

    # Server-side timeouts cannot return a response while Postgres is paused.
    deadline = clock() + 6
    while (state := conn.poll()) != POLL_OK:
        if state not in (POLL_READ, POLL_WRITE):
            raise OperationalError(f"Unexpected Postgres poll state: {state}")
        readers = [conn] if state == POLL_READ else []
        writers = [conn] if state == POLL_WRITE else []
        remaining = deadline - clock()
        if remaining <= 0:
            raise OperationalError("Postgres did not respond within 6 seconds")
        readable, writable, _ = select(readers, writers, [], remaining)
        if not readable and not writable:
            raise OperationalError("Postgres did not respond within 6 seconds")


def record_phases(dsn: str, phases: Queue):
    from psycopg2 import Error
    from psycopg2.extensions import set_wait_callback

    from app.db import PhaseLockHeld, PhaseRecorder

    # The callback is process-wide. This thread owns the simulator's only DB connection.
    set_wait_callback(wait_for_postgres)
    recorder = PhaseRecorder(dsn)
    phase = phases.get()
    transition = True
    try:
        while True:
            try:
                record_phase(recorder, phase, transition=transition)
            except Error as error:
                log_error("phase_recording_error", error)
            try:
                intended = phases.get(timeout=HEARTBEAT_SECONDS)
                transition = intended != phase
                phase = intended
            except Empty:
                transition = False
    except PhaseLockHeld as error:
        log_error("phase_lock_held", error)
        os._exit(1)
    finally:
        recorder.close()


def main(argv=None, *, clock=time.monotonic, sleep=time.sleep, rng=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--phase", choices=["normal", "shifted"])
    mode.add_argument("--cycle", help="repeating phases, e.g. normal=20m,shifted=10m")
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
    args = parser.parse_args(argv)
    cycle = None
    if args.cycle is not None:
        try:
            cycle = parse_cycle(args.cycle)
        except ValueError as error:
            parser.error(str(error))

    iris = load_iris()
    X = iris.data
    if rng is None:
        rng = np.random.default_rng()

    counts = Counter()

    if args.continuous or cycle:
        delay_seconds = 1 / args.rate if args.rate > 0 else 0
        sampler = RoundRobinSampler(X, iris.target, rng) if cycle else None
        dsn = os.getenv("POSTGRES_DSN") if cycle else None
        phases = None
        if dsn:
            phases = Queue(maxsize=1)
            Thread(target=record_phases, args=(dsn, phases), daemon=True).start()
        start = clock()
        phase = args.phase
        i = 0
        try:
            while True:
                LIVENESS_FILE.touch()
                if cycle:
                    intended = phase_at(cycle, clock() - start)
                    if phases is not None and intended != phase:
                        # A blocked recorder needs only the latest intended phase.
                        try:
                            phases.get_nowait()
                        except Empty:
                            pass
                        phases.put_nowait(intended)
                    phase = intended
                features = build_features(
                    phase, X, rng, sampler if phase == "normal" else None
                )
                try:
                    prediction = send_request(args.url, features)
                except (URLError, OSError) as error:
                    log_error("request_error", error)
                    sleep(5)
                    continue
                counts[prediction] += 1
                i += 1

                dist = " | ".join(f"{CLASSES[c]}: {counts[c]}" for c in sorted(counts))
                print(f"[{i}] {dist}", flush=True)

                if delay_seconds > 0:
                    sleep(delay_seconds)
        except KeyboardInterrupt:
            print(f"\nStopped after {i} requests.")
        return

    for i in range(args.count):
        features = build_features(args.phase, X, rng)
        prediction = send_request(args.url, features)
        counts[prediction] += 1

        dist = " | ".join(f"{CLASSES[c]}: {counts[c]}" for c in sorted(counts))
        print(f"[{i + 1:>3}/{args.count}] {dist}", flush=True)

        if args.delay > 0:
            sleep(args.delay / 1000)


if __name__ == "__main__":
    main()
