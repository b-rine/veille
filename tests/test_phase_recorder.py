from unittest.mock import MagicMock, Mock

import psycopg2
import pytest

from app import db
from scripts import simulate_traffic as sim


def _connection(*results):
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchone.side_effect = results
    cursor.rowcount = 1
    return conn, cursor


def test_failed_transition_reissued_by_heartbeat(monkeypatch):
    conn, cursor = _connection((True,), (1,), (2,), (3,))
    monkeypatch.setattr(db.psycopg2, "connect", Mock(return_value=conn))
    recorder = db.PhaseRecorder("dsn")
    recorder.connect()
    recorder.set_phase("normal")
    conn.__exit__.side_effect = psycopg2.DatabaseError
    with pytest.raises(psycopg2.DatabaseError):
        recorder.set_phase("shifted")
    assert recorder.current_phase == "normal"
    conn.__exit__.side_effect = None
    recorder.heartbeat("shifted")
    assert recorder.current_phase == "shifted"
    assert recorder.current_id == 3
    assert cursor.execute.call_args.args[1] == ("shifted",)


def test_lost_connection_reacquires_lock_and_records_phase(monkeypatch):
    first, first_cursor = _connection((True,), (1,))
    second, second_cursor = _connection((True,), (2,))
    connect = Mock(side_effect=[first, second])
    monkeypatch.setattr(db.psycopg2, "connect", connect)
    recorder = db.PhaseRecorder("dsn")
    sim.record_phase(recorder, "normal", transition=True)
    first_cursor.execute.side_effect = psycopg2.OperationalError
    sim.record_phase(recorder, "normal", transition=False)
    assert connect.call_count == 2
    assert connect.call_args.kwargs == {
        "connect_timeout": 5,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 3,
        "options": "-c statement_timeout=5s -c lock_timeout=5s",
    }
    first.close.assert_called_once()
    assert "pg_try_advisory_lock" in second_cursor.execute.call_args_list[0].args[0]
    assert recorder.current_id == 2
    assert recorder.current_phase == "normal"


def test_lock_held_closes_connection(monkeypatch):
    conn, cursor = _connection((False,))
    monkeypatch.setattr(db.psycopg2, "connect", Mock(return_value=conn))
    recorder = db.PhaseRecorder("dsn")
    with pytest.raises(db.PhaseLockHeld):
        recorder.connect()
    conn.close.assert_called_once()
    assert cursor.execute.call_count == 1


def test_transport_deadline_errors_when_database_stops_responding(monkeypatch):
    from psycopg2.extensions import POLL_READ, POLL_WRITE

    conn = Mock()
    conn.poll.side_effect = [POLL_WRITE, POLL_READ]
    wait = Mock(side_effect=[([], [conn], []), ([], [], [])])
    monkeypatch.setattr(sim, "select", wait)
    clock = Mock(side_effect=[100, 101, 105])
    with pytest.raises(psycopg2.OperationalError, match="did not respond"):
        sim.wait_for_postgres(conn, clock=clock)
    assert [call.args for call in wait.call_args_list] == [
        ([], [conn], [], 5),
        ([conn], [], [], 1),
    ]
