"""Integration tests for FastAPI endpoints."""

from unittest.mock import patch

import pytest


def test_health_check(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_register_and_login(client):
    reg = client.post("/auth/register", json={"username": "alice", "password": "password1"})
    assert reg.status_code == 201
    assert "access_token" in reg.json()

    login = client.post(
        "/auth/login",
        data={"username": "alice", "password": "password1"},
    )
    assert login.status_code == 200
    assert "access_token" in login.json()


def test_predict_requires_auth(client):
    resp = client.post("/predict", json={"symbol": "AAPL", "horizon": 7})
    assert resp.status_code == 401


@patch("src.api.routes.predict.prediction_service.predict")
def test_predict_with_mock(mock_predict, client, auth_headers):
    mock_predict.return_value = {
        "symbol": "MSFT",
        "predicted_prices": [420.0, 421.0, 422.0],
        "confidence_score": 75.5,
        "signal": "BUY",
        "historical": [{"date": "2024-01-01", "close": 400.0}],
        "disclaimer": "Not financial advice. For educational purposes only.",
    }
    resp = client.post(
        "/predict",
        json={"symbol": "MSFT", "horizon": 3},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["symbol"] == "MSFT"
    assert len(data["predicted_prices"]) == 3
    assert data["signal"] == "BUY"


def test_watchlist_crud(client, auth_headers):
    add = client.post("/watchlist", json={"symbol": "AAPL"}, headers=auth_headers)
    assert add.status_code == 201

    listing = client.get("/watchlist", headers=auth_headers)
    assert listing.status_code == 200
    symbols = [item["symbol"] for item in listing.json()]
    assert "AAPL" in symbols

    delete = client.delete("/watchlist/AAPL", headers=auth_headers)
    assert delete.status_code == 204

    listing2 = client.get("/watchlist", headers=auth_headers)
    assert "AAPL" not in [item["symbol"] for item in listing2.json()]
