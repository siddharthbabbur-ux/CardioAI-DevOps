import app as cardioai
import pytest


@pytest.fixture
def client(tmp_path, monkeypatch):
    test_db = tmp_path / "test_cardioai.db"
    monkeypatch.setattr(cardioai, "DB_PATH", test_db)
    cardioai.init_db()

    cardioai.app.config["TESTING"] = True

    with cardioai.app.test_client() as test_client:
        yield test_client


def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200


def test_application_status(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    assert "model_ready" in response.get_json()


def test_metrics_endpoint(client):
    response = client.get("/api/metrics")
    assert response.status_code in (200, 404)


def test_history_endpoint(client):
    response = client.get("/api/history")
    assert response.status_code == 200


def test_overview_endpoint(client):
    response = client.get("/api/overview")
    assert response.status_code == 200
