def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_valid(client, iris_sample):
    resp = client.post("/predict", json=iris_sample)
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert "class_name" in body
    assert "confidence" in body


def test_predict_prediction_range(client, iris_sample):
    body = client.post("/predict", json=iris_sample).json()
    assert body["prediction"] in {0, 1, 2}


def test_predict_confidence_range(client, iris_sample):
    body = client.post("/predict", json=iris_sample).json()
    assert 0.0 < body["confidence"] <= 1.0


def test_predict_missing_field_rejected(client, iris_sample):
    del iris_sample["petal_length"]
    resp = client.post("/predict", json=iris_sample)
    assert resp.status_code == 422


def test_predict_extra_feature_rejected(client, iris_sample):
    iris_sample["bonus_feature"] = 1.0
    resp = client.post("/predict", json=iris_sample)
    assert resp.status_code == 422


def test_predict_nan_feature_rejected(client):
    # Python's json module accepts the bare NaN literal (non-standard JSON,
    # but valid per json.dumps(allow_nan=True)), so send it as a raw body —
    # client.post(json=...) can't produce this without going through the
    # same encoder we're testing against.
    body = '{"sepal_length": NaN, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
    resp = client.post(
        "/predict", content=body, headers={"Content-Type": "application/json"}
    )
    assert resp.status_code == 422


def test_metrics_exposes_prediction_counters(client, iris_sample):
    client.post("/predict", json=iris_sample)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "predict_requests_total" in resp.text
    assert "predict_latency_seconds" in resp.text
