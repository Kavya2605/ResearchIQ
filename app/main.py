
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException

from app.schemas import (
    ResearchAccepted,
    ResearchRequest,
    ResearchTaskResponse,
)
from app.service import execute_research


app = FastAPI(
    title="ResearchIQ API",
    description="Adaptive Multi-Source Agentic RAG Research Assistant",
    version="1.0.0",
)

# In-memory task storage: suitable for local development only.
tasks: dict[str, dict] = {}
tasks_lock = Lock()

# Keep the number of simultaneous research jobs bounded.
executor = ThreadPoolExecutor(max_workers=2)


def run_task(task_id: str, question: str) -> None:
    with tasks_lock:
        tasks[task_id]["status"] = "running"

    try:
        result = execute_research(question)

        with tasks_lock:
            tasks[task_id]["result"] = result
            tasks[task_id]["status"] = result.get(
                "status", "failed"
            )

            if tasks[task_id]["status"] not in {
                "completed",
                "needs_review",
                "insufficient_evidence",
                "citation_invalid",
            }:
                tasks[task_id]["status"] = "failed"

            if tasks[task_id]["status"] == "failed":
                tasks[task_id]["error"] = result.get(
                    "error", "Research workflow failed."
                )

    except Exception as exc:
        with tasks_lock:
            tasks[task_id]["status"] = "failed"
            tasks[task_id]["error"] = str(exc)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ResearchIQ API",
    }


@app.post(
    "/research",
    response_model=ResearchAccepted,
    status_code=202,
)
def create_research(request: ResearchRequest):
    task_id = str(uuid4())

    with tasks_lock:
        tasks[task_id] = {
            "task_id": task_id,
            "question": request.question,
            "status": "queued",
            "result": None,
            "error": None,
        }

    try:
        executor.submit(
            run_task,
            task_id,
            request.question,
        )
    except Exception:
        with tasks_lock:
            tasks[task_id]["status"] = "failed"
            tasks[task_id]["error"] = "Could not schedule task."

        raise HTTPException(
            status_code=503,
            detail="Research service is currently unavailable.",
        )

    return ResearchAccepted(task_id=task_id)


@app.get(
    "/research/{task_id}",
    response_model=ResearchTaskResponse,
)
def get_research(task_id: str):
    with tasks_lock:
        task = tasks.get(task_id)

        if task is None:
            raise HTTPException(
                status_code=404,
                detail="Research task not found.",
            )

        return dict(task)
