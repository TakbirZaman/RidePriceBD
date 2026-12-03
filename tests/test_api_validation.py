"""Request validation tests for the Flask fare API."""
from api import app, LOCS, VEHICLES

client = app.test_client()


def valid_payload():
    locations = sorted(LOCS)
    return {
        "from_loc": locations[0],
        "to_loc": locations[-1],
        "vehicle": next(iter(VEHICLES)),
        "weather": "Sunny",
        "hour": 12,
        "demand": 0.3,
    }


def test_rejects_non_json_payload():
    response = client.post("/predict", data="not-json", content_type="text/plain")
    assert response.status_code == 400


def test_rejects_missing_fields():
    response = client.post("/predict", json={"from_loc": "somewhere"})
    assert response.status_code == 400
    assert response.json["fields"]


def test_rejects_invalid_hour():
    for value in (-1, 24, 2.5, True, "12"):
        payload = valid_payload()
        payload["hour"] = value
        assert client.post("/predict", json=payload).status_code == 400


def test_rejects_invalid_demand():
    for value in (-0.1, 1.1, float("nan"), float("inf"), True, "0.3"):
        payload = valid_payload()
        payload["demand"] = value
        assert client.post("/predict", json=payload).status_code == 400


def test_rejects_unknown_weather():
    payload = valid_payload()
    payload["weather"] = "Hurricane"
    assert client.post("/predict", json=payload).status_code == 400
