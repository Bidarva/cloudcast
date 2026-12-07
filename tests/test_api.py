import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
META = json.loads((Path(__file__).resolve().parents[1] / "models" / "metrics.json").read_text())


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_root_points_to_docs():
    assert client.get("/").json()["docs"] == "/docs"


def test_predict_returns_one_hour_with_range():
    r = client.post("/predict", json={"cpu": [40.0] * 288})
    assert r.status_code == 200
    body = r.json()
    assert len(body["forecast"]) == len(body["lower"]) == len(body["upper"]) == 12
    for lo, f, hi in zip(body["lower"], body["forecast"], body["upper"]):
        assert lo < f < hi
    # a flat 40 % history should give a forecast close to 40 %
    assert abs(sum(body["forecast"]) / 12 - 40) < 5
    assert body["coverage"] == pytest.approx(0.90)


def test_predict_rejects_wrong_length():
    r = client.post("/predict", json={"cpu": [40.0] * 10})
    assert r.status_code == 400
    assert "288" in r.json()["detail"]


def test_saved_metrics_have_results():
    assert set(META["results"]) == {"calibration", "test"}
    assert 0 < META["live_radius"] < 50
