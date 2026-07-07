"""Integration tests for predict error paths."""

from unittest.mock import patch


def test_predict_model_not_found(client, auth_headers):
    with patch("src.api.routes.predict.prediction_service.predict") as mock_predict:
        mock_predict.side_effect = FileNotFoundError("No model")
        resp = client.post(
            "/predict",
            json={"symbol": "ZZZZ", "horizon": 7},
            headers=auth_headers,
        )
    assert resp.status_code == 404


def test_predict_invalid_symbol(client, auth_headers):
    with patch("src.api.routes.predict.prediction_service.predict") as mock_predict:
        mock_predict.side_effect = ValueError("Insufficient data")
        resp = client.post(
            "/predict",
            json={"symbol": "BAD", "horizon": 7},
            headers=auth_headers,
        )
    assert resp.status_code == 400


def test_register_duplicate_user(client, auth_headers):
    resp = client.post("/auth/register", json={"username": "dupuser", "password": "pass1234"})
    assert resp.status_code == 201
    resp2 = client.post("/auth/register", json={"username": "dupuser", "password": "pass1234"})
    assert resp2.status_code == 400


def test_watchlist_duplicate(client, auth_headers):
    client.post("/watchlist", json={"symbol": "MSFT"}, headers=auth_headers)
    resp = client.post("/watchlist", json={"symbol": "MSFT"}, headers=auth_headers)
    assert resp.status_code == 400


def test_watchlist_remove_missing(client, auth_headers):
    resp = client.delete("/watchlist/FAKE", headers=auth_headers)
    assert resp.status_code == 404
