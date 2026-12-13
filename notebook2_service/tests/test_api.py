import json
import math
import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

HERE = Path(__file__).parent
os.environ.setdefault("MODEL_DIR", str(HERE.parent / "model_bundle"))
from app.main import app
from app.schemas import EXAMPLE


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_prediction_contract(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert math.isfinite(body["predicted_return"])
    assert body["model_version"] == r.headers["x-model-version"]


@pytest.mark.parametrize("change", [{"fund_return_2017": "bad"},
                                    {"fund_return_2018": "0.10"},
                                    {"fund_return_2019": True},
                                    {"fund_return_2021_q1": 0.1}])
def test_invalid_input_is_rejected(client, change):
    assert client.post("/predict", json={**EXAMPLE, **change}).status_code == 422


def test_missing_required_field(client):
    body = {k: v for k, v in EXAMPLE.items() if k != "fund_return_2017"}
    assert client.post("/predict", json=body).status_code == 422


def test_null_is_imputed(client):
    r = client.post("/predict", json={**EXAMPLE, "fund_return_2017": None})
    assert r.status_code == 200
    assert math.isfinite(r.json()["predicted_return"])


def test_repeatable(client):
    assert client.post("/predict", json=EXAMPLE).json() == client.post("/predict", json=EXAMPLE).json()


def test_batch_equals_single(client):
    funds = [EXAMPLE, {**EXAMPLE, "fund_return_2018": None}]
    batch = client.post("/predict/batch", json={"funds": funds}).json()
    singles = [client.post("/predict", json=f).json() for f in funds]
    assert batch["count"] == 2
    for a, b in zip(batch["predictions"], singles):
        assert a["predicted_return"] == pytest.approx(b["predicted_return"], abs=1e-6)
        assert a["model_version"] == b["model_version"]


def test_batch_limit(client):
    assert client.post("/predict/batch", json={"funds": [EXAMPLE] * 101}).status_code == 422
    assert client.post("/predict/batch", json={"funds": []}).status_code == 422


def test_training_serving_parity(client):
    cases = json.loads((HERE / "fixtures" / "dev_parity.json").read_text())
    for case in cases:
        r = client.post("/predict", json=case["request"])
        assert r.status_code == 200
        assert r.json()["predicted_return"] == pytest.approx(case["expected_return"], abs=1e-6)
