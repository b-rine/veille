from collections import Counter
from io import BytesIO
from unittest.mock import Mock
from urllib.error import HTTPError

import numpy as np
import pytest

from scripts import simulate_traffic as sim


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "normal=1m",
        "shifted=1s",
        "bad=1s,normal=1s",
        "normal=0s,shifted=1s",
        "normal=1.5m,shifted=1s",
        "normal=1m,shifted=1d",
        "normal=1m,shifted=1s,",
    ],
)
def test_invalid_cycle(spec):
    with pytest.raises(ValueError):
        sim.parse_cycle(spec)


def test_cycle_boundaries_and_wrap():
    cycle = sim.parse_cycle("normal=1h,shifted=2m,normal=1s")
    assert [
        sim.phase_at(cycle, t) for t in (0, 3599.99, 3600, 3719.99, 3720, 7321)
    ] == [
        "normal",
        "normal",
        "shifted",
        "shifted",
        "normal",
        "shifted",
    ]


def test_round_robin_windows_and_shuffle_bags():
    labels = np.repeat(np.arange(3), 50)
    sampler = sim.RoundRobinSampler(
        np.column_stack((labels, np.tile(np.arange(50), 3))),
        labels,
        np.random.default_rng(42),
    )
    rows = [sampler.sample() for _ in range(1000)]
    for start in range(901):
        assert sorted(
            Counter(row[0] for row in rows[start : start + 100]).values()
        ) == [
            33,
            33,
            34,
        ]
    for label in range(3):
        assert len({row[1] for row in rows[label:150:3]}) == 50


@pytest.mark.parametrize(
    "argv", [[], ["--phase", "normal", "--cycle", "normal=1s,shifted=2s"]]
)
def test_phase_and_cycle_argument_rules(argv):
    with pytest.raises(SystemExit, match="2"):
        sim.main(argv)


@pytest.mark.parametrize(
    "mode",
    [["--phase", "normal", "--continuous"], ["--cycle", "normal=1s,shifted=10s"]],
)
def test_continuous_recovers_from_429_and_timeout(mode, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.setattr(sim, "LIVENESS_FILE", tmp_path / "alive")
    request = Mock(
        side_effect=[
            HTTPError("http://localhost", 429, "limited", {}, None),
            TimeoutError("timed out"),
            BytesIO(b'{"prediction": 0}'),
            KeyboardInterrupt,
        ]
    )
    monkeypatch.setattr(sim.urllib.request, "urlopen", request)
    sleep = Mock()
    sim.main(
        [*mode, "--rate", "0.4"],
        clock=lambda: 0,
        sleep=sleep,
        rng=np.random.default_rng(42),
    )
    assert request.call_count == 4
    assert all(call.kwargs == {"timeout": 10} for call in request.call_args_list)
    assert [call.args[0] for call in sleep.call_args_list] == [5, 5, 2.5]
    assert (tmp_path / "alive").exists()
    assert capsys.readouterr().out.count('"event": "request_error"') == 2


@pytest.mark.parametrize("continuous", [[], ["--continuous"]])
def test_manual_modes_never_construct_recorder(monkeypatch, tmp_path, continuous):
    from app import db

    monkeypatch.setenv("POSTGRES_DSN", "unused")
    monkeypatch.setattr(sim, "LIVENESS_FILE", tmp_path / "alive")
    recorder = Mock()
    monkeypatch.setattr(db, "PhaseRecorder", recorder)
    monkeypatch.setattr(sim, "send_request", Mock(side_effect=[0, KeyboardInterrupt]))
    sim.main(
        ["--phase", "normal", "--count", "1", *continuous],
        clock=lambda: 0,
        sleep=Mock(),
        rng=np.random.default_rng(42),
    )
    recorder.assert_not_called()


def test_one_shot_fails_fast_with_timeout(monkeypatch):
    request = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(sim.urllib.request, "urlopen", request)
    with pytest.raises(TimeoutError):
        sim.main(["--phase", "normal", "--count", "1"])
    assert request.call_args.kwargs == {"timeout": 10}
