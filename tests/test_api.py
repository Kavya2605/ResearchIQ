
import time

from fastapi.testclient import TestClient

import app.main as api


client = TestClient(api.app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_reject_short_question():
    response = client.post(
        "/research",
        json={"question": "AI"},
    )

    assert response.status_code == 422


def test_research_task_success(monkeypatch):
    def fake_research(question):
        return {
            "status": "completed",
            "answer": "A test research answer.",
            "sub_questions": [],
            "execution_trace": [],
        }

    monkeypatch.setattr(
        api,
        "execute_research",
        fake_research,
    )

    response = client.post(
        "/research",
        json={"question": "Explain vector databases"},
    )

    assert response.status_code == 202
    task_id = response.json()["task_id"]

    # Poll until the background task finishes.
    result = None

    for _ in range(50):
        result = client.get(f"/research/{task_id}")

        if result.json()["status"] != "queued" and (
            result.json()["status"] != "running"
        ):
            break

        time.sleep(0.05)

    assert result.status_code == 200
    assert result.json()["status"] == "completed"
    assert result.json()["result"]["answer"] == (
        "A test research answer."
    )


def test_unknown_task():
    response = client.get(
        "/research/unknown-task-id"
    )

    assert response.status_code == 404
