#!/usr/bin/env python3
"""Step 28: expose one executor as an A2A-style peer.

    python serve.py --port 8101 --name small --capabilities calc
"""
from __future__ import annotations

import argparse
import threading

from fastapi import FastAPI, HTTPException

from agent_card import AgentCard
from budget import Budget
from executor import ExecutorError, LocalExecutor
from protocol import TaskStore


def create_app(name: str, capabilities: list[str]) -> FastAPI:
    app = FastAPI(title=f"step28-{name}")
    store = TaskStore()
    executor = LocalExecutor(name, capabilities)
    card = AgentCard(name=name, capabilities=capabilities,
                     endpoints={"tasks": "/tasks"},
                     input_schema={"type": "object"},
                     cost_hint={"unit": "call"})

    @app.get("/agent.json")
    def agent_card():
        return card.as_dict()

    @app.post("/tasks")
    def create_task(payload: dict):
        task = store.create(payload.get("prompt", ""), payload.get("budget"))
        store.transition(task.id, "working")

        def work():
            if store.should_stop(task.id):
                return
            budget = Budget(**task.budget)
            try:
                budget.spend()
                result = executor.run(payload.get("payload", {}))
                if store.should_stop(task.id):
                    return
                store.transition(task.id, "completed", result=result, usage=budget.usage())
            except ExecutorError as exc:
                store.transition(task.id, "failed",
                                 error={"code": exc.code, "message": str(exc)},
                                 usage=budget.usage())

        threading.Thread(target=work, daemon=True).start()
        return {"id": task.id, "state": task.state}

    @app.get("/tasks/{task_id}")
    def get_task(task_id: str):
        task = store.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="not_found")
        return {"id": task.id, "state": task.state, "result": task.result,
                "error": task.error, "usage": task.usage}

    @app.post("/tasks/{task_id}/cancel", status_code=204)
    def cancel_task(task_id: str):
        if not store.cancel(task_id):
            raise HTTPException(status_code=409, detail="not_cancelable")

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--name", default="small")
    parser.add_argument("--capabilities", nargs="+", default=["calc"])
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(args.name, args.capabilities), host="127.0.0.1", port=args.port,
                log_level="error")


if __name__ == "__main__":
    main()
