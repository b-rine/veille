"""Integration tests for app/db.py's JSONB features round-trip — no
mocking. Requires POSTGRES_DSN (set by CI's postgres service; run
`docker compose up -d postgres` locally with POSTGRES_DSN exported to
run these outside CI).
"""

import os

import pytest
from psycopg2.extras import Json

import app.db as db
from app import config

pytestmark = pytest.mark.skipif(
    not os.getenv("POSTGRES_DSN"),
    reason="requires POSTGRES_DSN (real Postgres) — set by CI, or run "
    "docker compose up -d postgres locally and export POSTGRES_DSN",
)


@pytest.fixture(scope="module", autouse=True)
def _pool():
    db.init_pool()


@pytest.fixture(autouse=True)
def _clean_state():
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE predictions, reference_samples, alerts, drift_scores, "
                "simulation_phases RESTART IDENTITY"
            )
    yield


def test_insert_and_fetch_prediction_roundtrips_features_dict():
    features = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    db.insert_prediction(
        features=features,
        prediction=0,
        prediction_label="setosa",
        confidence=0.97,
        latency_ms=4.2,
    )

    rows = db.fetch_recent_predictions(window=10)

    assert len(rows) == 1
    row = rows[0]
    assert row["prediction"] == 0
    assert row["sepal_length"] == 5.1
    assert row["sepal_width"] == 3.5
    assert row["petal_length"] == 1.4
    assert row["petal_width"] == 0.2


def test_prediction_compatibility_before_limit(iris_sample):
    db.insert_prediction(iris_sample, 0, "setosa", 1, 1)
    db.insert_prediction({}, 0, "setosa", 1, 1)
    db.insert_prediction(dict(iris_sample, extra=1), 0, "setosa", 1, 1)
    db.insert_prediction(iris_sample, 1, "setosa", 1, 1)
    db.insert_prediction(iris_sample, -1, "virginica", 1, 1)
    db.insert_prediction(iris_sample, 3, "other", 1, 1)

    assert db.fetch_recent_predictions(1, max_age_hours=24) == [
        dict(iris_sample, prediction=0)
    ]


def test_seed_reference_if_empty_writes_flattened_features():
    db.seed_reference_if_empty()

    rows = db.fetch_reference_samples()

    assert len(rows) == 150  # Iris dataset size
    assert {label for _, label in rows} == {0, 1, 2}
    assert set(rows[0][0]) == {
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    }


def test_seed_reference_if_empty_is_idempotent():
    db.seed_reference_if_empty()
    db.seed_reference_if_empty()

    rows = db.fetch_reference_samples()

    assert len(rows) == 150


def test_seed_reference_if_empty_skips_for_non_iris_model(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_MODEL", "some-other-model")

    db.seed_reference_if_empty()

    rows = db.fetch_reference_samples()
    assert rows == []


@pytest.fixture
def recorder():
    phase_recorder = db.PhaseRecorder(os.environ["POSTGRES_DSN"])
    phase_recorder.connect()
    try:
        yield phase_recorder
    finally:
        phase_recorder.close()


def _phase_rows():
    with db.get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT phase, started_at, heartbeat_at, ended_at FROM simulation_phases ORDER BY id"
        )
        return cur.fetchall()


def test_record_transition_and_heartbeat(recorder):
    recorder.set_phase("normal")
    initial = _phase_rows()[0]
    recorder.heartbeat("normal")
    normal = _phase_rows()[0]
    assert normal[:2] == initial[:2]
    assert normal[2] > initial[2]
    recorder.set_phase("shifted")
    normal, shifted = _phase_rows()
    assert normal[3] == shifted[1]
    assert shifted[0] == "shifted"
    assert shifted[3] is None


def test_failed_transition_rolls_back(recorder):
    recorder.set_phase("normal")
    with pytest.raises(db.psycopg2.errors.CheckViolation):
        recorder.set_phase("invalid")
    (normal,) = _phase_rows()
    assert normal[0] == "normal"
    assert normal[3] is None


def test_unique_index_rejects_second_open_row(recorder):
    recorder.set_phase("normal")
    with pytest.raises(db.psycopg2.errors.UniqueViolation):
        with db.get_conn() as conn, conn.cursor() as cur:
            cur.execute("INSERT INTO simulation_phases (phase) VALUES ('shifted')")


def test_recorder_lock_and_reconciliation(recorder):
    recorder.set_phase("normal")
    other = db.PhaseRecorder(os.environ["POSTGRES_DSN"])
    try:
        with pytest.raises(db.PhaseLockHeld):
            other.connect()
        recorder.close()
        other.connect()
        (normal,) = _phase_rows()
        assert normal[2] == normal[3]
    finally:
        other.close()


@pytest.mark.parametrize("stale", [True, False])
def test_prediction_and_phase_retention(stale, iris_sample):
    with db.get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """INSERT INTO predictions (ts, features, prediction, prediction_label,
                                        confidence, latency_ms)
               VALUES (NOW() - INTERVAL '25 hours', %s, 0, 'setosa', 1, 1),
                      (NOW() - INTERVAL '23 hours', %s, 1, 'versicolor', 1, 1)""",
            (Json(iris_sample), Json(iris_sample)),
        )
        cur.execute(
            """INSERT INTO simulation_phases (phase, started_at, heartbeat_at, ended_at)
               VALUES ('normal', NOW() - INTERVAL '26 hours',
                       NOW() - INTERVAL '25 hours', NOW() - INTERVAL '25 hours'),
                      ('shifted', NOW() - INTERVAL '26 hours',
                       NOW() - (%s * INTERVAL '1 hour'), NULL)""",
            (25 if stale else 1,),
        )
    retained = [dict(iris_sample, prediction=1)]
    assert len(db.fetch_recent_predictions(10)) == 2
    assert db.fetch_recent_predictions(10, max_age_hours=24) == retained
    db.prune_predictions(24)
    assert db.fetch_recent_predictions(10) == retained
    assert [row[0] for row in _phase_rows()] == ([] if stale else ["shifted"])


def test_grafana_role_and_idempotent_schema():
    from pathlib import Path
    from uuid import uuid4

    schema = (Path(__file__).resolve().parents[1] / "sql/init.sql").read_text()
    # Session SET ROLE would bypass the role's login-time settings.
    with db.get_conn() as conn:
        dsn = conn.get_dsn_parameters()
        password = uuid4().hex
        with conn.cursor() as cur:
            cur.execute(schema)
            cur.execute(schema)
            cur.execute("ALTER ROLE veille_grafana LOGIN PASSWORD %s", (password,))
    dsn.update(user="veille_grafana", password=password)
    try:
        login = db.psycopg2.connect(**dsn)
        try:
            login.autocommit = True
            with login.cursor() as cur:
                cur.execute("SHOW statement_timeout")
                assert cur.fetchone() == ("5s",)
                for table in (
                    "predictions",
                    "alerts",
                    "drift_scores",
                    "simulation_phases",
                ):
                    cur.execute(f"SELECT * FROM {table} LIMIT 1")
                for statement in (
                    "INSERT INTO predictions DEFAULT VALUES",
                    "UPDATE predictions SET prediction = 0",
                    "DELETE FROM predictions",
                    "CREATE TEMP TABLE grafana_test (id int)",
                    "CREATE TABLE public.grafana_test (id int)",
                    "SELECT * FROM reference_samples",
                ):
                    with pytest.raises(db.psycopg2.errors.InsufficientPrivilege):
                        cur.execute(statement)
        finally:
            login.close()
    finally:
        with db.get_conn() as conn, conn.cursor() as cur:
            cur.execute("ALTER ROLE veille_grafana NOLOGIN PASSWORD NULL")


def test_prune_predictions_commits_when_phase_table_is_missing(caplog):
    for _ in range(2):
        db.insert_prediction({}, 0, "setosa", 0.97, 4.2)
    with db.get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE predictions SET ts = NOW() - INTERVAL '2 days' WHERE id = 1"
        )
        cur.execute("ALTER TABLE simulation_phases RENAME TO simulation_phases_hidden")

    try:
        db.prune_predictions(retention_hours=24)
        with db.get_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT id FROM predictions")
            assert cur.fetchall() == [(2,)]
        assert "simulation_phases" in caplog.text
    finally:
        with db.get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                "ALTER TABLE simulation_phases_hidden RENAME TO simulation_phases"
            )
