"""Request validation tests for the Flask fare API."""
import api\nfrom api import app, LOCS, VEHICLES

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



def test_accepts_json_array_as_invalid_object():
    response = client.post("/predict", json=["not", "an", "object"])
    assert response.status_code == 400
    assert "JSON object" in response.json["error"]


def test_rejects_empty_location_vehicle_and_weather():
    for field in ("from_loc", "to_loc", "vehicle", "weather"):
        payload = valid_payload()
        payload[field] = ""
        assert client.post("/predict", json=payload).status_code == 400


def test_rejects_unknown_location_and_vehicle():
    payload = valid_payload()
    payload["from_loc"] = "Unknown Location"
    assert client.post("/predict", json=payload).status_code == 400

    payload = valid_payload()
    payload["vehicle"] = "Unknown Vehicle"
    assert client.post("/predict", json=payload).status_code == 400


def test_zero_model_prediction_still_reports_model_difference(monkeypatch):
    class ZeroModel:
        def predict(self, features):
            return [0]

    monkeypatch.setattr(api, "model", ZeroModel())
    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200
    assert response.json["model_price"] == 0
    assert response.json["model_diff_pct"] is not None


def test_non_finite_model_prediction_is_omitted(monkeypatch):
    class InvalidModel:
        def predict(self, features):
            return [float("nan")]

    monkeypatch.setattr(api, "model", InvalidModel())
    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200
    assert response.json["model_price"] is None
    assert response.json["model_diff_pct"] is None
