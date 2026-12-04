"""Background job manager for dataset prep and TalkNet + RVC v2 training with live status & loss curves."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class TrainingJobState:
    job_id: str
    kind: str  # "slice" | "transcribe" | "train"
    project: str
    status: str = "running"  # running | completed | cancelled | error
    stage: str = "init"
    message: str = "Starting..."
    progress: float = 0.0
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    loss_history: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class TrainingJobManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._jobs: dict[str, TrainingJobState] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_job_id: Optional[str] = None

    def start_job(
        self,
        kind: str,
        project: str,
        fn: Callable[[Callable[[dict], None], threading.Event], Any],
    ) -> TrainingJobState:
        with self._lock:
            if self._active_job_id and self._jobs[self._active_job_id].status == "running":
                raise RuntimeError("Another training or preparation job is already running. Cancel or wait for it first.")

            jid = f"{kind}_{uuid.uuid4().hex[:8]}"
            state = TrainingJobState(job_id=jid, kind=kind, project=project)
            cancel_ev = threading.Event()
            self._jobs[jid] = state
            self._cancel_events[jid] = cancel_ev
            self._active_job_id = jid

        def progress_cb(ev: dict[str, Any]) -> None:
            with self._lock:
                state.stage = str(ev.get("stage", state.stage))
                if "message" in ev:
                    state.message = str(ev["message"])
                    state.logs.append(f"[{state.stage}] {state.message}")
                    if len(state.logs) > 200:
                        state.logs = state.logs[-200:]
                if "progress" in ev:
                    state.progress = float(ev["progress"])
                if "loss" in ev:
                    state.loss_history.append(
                        {
                            "stage": state.stage,
                            "epoch": ev.get("epoch", len(state.loss_history) + 1),
                            "loss": float(ev["loss"]),
                        }
                    )
                    if len(state.loss_history) > 500:
                        state.loss_history = state.loss_history[-500:]

        def worker() -> None:
            try:
                res = fn(progress_cb, cancel_ev)
                with self._lock:
                    state.status = "completed"
                    state.progress = 1.0
                    state.result = res if isinstance(res, dict) else {"done": True}
                    state.finished_at = time.time()
            except InterruptedError:
                with self._lock:
                    state.status = "cancelled"
                    state.message = "Cancelled by user."
                    state.finished_at = time.time()
            except Exception as exc:
                with self._lock:
                    state.status = "error"
                    state.error = f"{exc}\n{traceback.format_exc()}"
                    state.message = f"Error: {exc}"
                    state.finished_at = time.time()

        t = threading.Thread(target=worker, daemon=True, name=f"talknet2-{jid}")
        t.start()
        return state

    def cancel(self, job_id: Optional[str] = None) -> bool:
        with self._lock:
            target = job_id or self._active_job_id
            if not target or target not in self._cancel_events:
                return False
            self._cancel_events[target].set()
            return True

    def get(self, job_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        with self._lock:
            target = job_id or self._active_job_id
            if not target or target not in self._jobs:
                return None
            st = self._jobs[target]
            return {
                "job_id": st.job_id,
                "kind": st.kind,
                "project": st.project,
                "status": st.status,
                "stage": st.stage,
                "message": st.message,
                "progress": st.progress,
                "elapsed_sec": round((st.finished_at or time.time()) - st.started_at, 1),
                "loss_history": st.loss_history,
                "logs": st.logs[-60:],
                "result": st.result,
                "error": st.error,
            }
