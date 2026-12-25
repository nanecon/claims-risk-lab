import pandas as pd
import pytest
from fastapi.testclient import TestClient

from claims_risk import artifact
from claims_risk.demo import fake_people
from claims_risk.features import make_features
from claims_risk.service import Member, create_app, to_survey_rows

HEALTHY = {"age": 28, "sex": "male", "total_spending": 200}
SICK = {"age": 60, "sex": "female", "total_spending": 90_000, "drug_spending": 30_000,
        "office_visits": 25, "hospital_stays": 2, "diabetes": True, "fair_or_poor_health": True}


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    file = tmp_path_factory.mktemp("model") / "m.joblib"
    artifact.save(artifact.train(fake_people(), trained_on="test"), file)
    return file


@pytest.fixture(scope="module")
def client(path):
    with TestClient(create_app(path)) as c:
        yield c


def test_health_and_model_info(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/model").json()["levels_served"] == [25_000, 100_000]


def test_quote_adds_up(client):
    r = client.post("/quote", json={"members": [HEALTHY, SICK], "load": 0.25})
    assert r.status_code == 200
    q = r.json()
    dollars = [s["expected_dollars_above_level"] for s in q["scores"]]
    assert q["expected_claims"] == pytest.approx(sum(dollars), abs=0.02)
    assert q["premium"] == pytest.approx(1.25 * q["expected_claims"], abs=0.02)
    assert dollars[1] > dollars[0]


def test_higher_level_costs_less(client):
    cost = [client.post("/quote", json={"members": [SICK], "level": a}).json()["expected_claims"]
            for a in (25_000, 50_000, 100_000)]
    assert cost[0] > cost[1] > cost[2] > 0


@pytest.mark.parametrize("change", [
    {"level": 5_000}, {"level": 1_000_000}, {"members": []}, {"load": -1},
    {"members": [{**HEALTHY, "age": 70}]},
    {"members": [{**HEALTHY, "drug_spending": 500}]},
    {"members": [{**HEALTHY, "race": "x"}]},
])
def test_bad_requests_are_refused(client, change):
    assert client.post("/quote", json={"members": [HEALTHY], **change}).status_code == 422


def test_errors_do_not_repeat_health_data(client):
    r = client.post("/quote", json={"members": [{**HEALTHY, "total_spending": -98765}]})
    assert r.status_code == 422
    assert "98765" not in r.text


def test_serving_builds_the_same_features_as_training():
    survey = pd.DataFrame([{
        "AGEY1X": 60, "SEX": 2, "TOTEXPY1": 90_000, "RXEXPY1": 30_000, "OBTOTVY1": 25, "ERTOTY1": 0,
        "IPDISY1": 2, "RTHLTH2": 5, "PRVEVY1": 1, "INSCOVY1": 1, "DIABDXY1_M18": 1, "HIBPDXY1": 2,
        "CHDDXY1": 2, "STRKDXY1": 2, "EMPHDXY1": 2, "ARTHDXY1": 2,
    }])
    pd.testing.assert_frame_equal(make_features(to_survey_rows([Member(**SICK)])), make_features(survey))


def test_model_from_other_library_versions_is_refused(path, tmp_path):
    bundle = artifact.load(path)
    old = {**bundle, "info": {**bundle["info"], "libraries": {"numpy": "0.0"}}}
    artifact.save(old, tmp_path / "old.joblib")
    with pytest.raises(RuntimeError, match="Retrain"):
        artifact.load(tmp_path / "old.joblib")
