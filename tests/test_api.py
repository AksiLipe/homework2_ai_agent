from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_success() -> None:
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["class_name"] in {"setosa", "versicolor", "virginica"}
    assert len(body["probabilities"]) == 3


def test_predict_validation_error() -> None:
    payload = {
        "sepal_length": -1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_llm_endpoint_handles_missing_service() -> None:
    payload = {"prompt": "Say hi", "model": "llama3.2:1b"}
    response = client.post("/llm/generate", json=payload)
    assert response.status_code in {200, 503}
