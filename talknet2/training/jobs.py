"""Background job manager for dataset prep and TalkNet + RVC v2 training with live status & loss curves."""

from __future__ import annotations

import inspect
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
    metrics: Optional[dict[str, Any]] = None
    logs: list[str] = field(default_factory=list)
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class TrainingJobManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._jobs: dict[str, TrainingJobState] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._stop_early_events: dict[str, threading.Event] = {}
        self._active_job_id: Optional[str] = None

    def start_job(
        self,
        kind: str,
        project: str,
        fn: Callable[..., Any],
    ) -> TrainingJobState:
        with self._lock:
            if self._active_job_id and self._jobs[self._active_job_id].status == "running":
                raise RuntimeError("Another training or preparation job is already running. Cancel or wait for it first.")

            jid = f"{kind}_{uuid.uuid4().hex[:8]}"
            state = TrainingJobState(job_id=jid, kind=kind, project=project)
            cancel_ev = threading.Event()
            stop_early_ev = threading.Event()
            self._jobs[jid] = state
            self._cancel_events[jid] = cancel_ev
            self._stop_early_events[jid] = stop_early_ev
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
                    entry = {
                        "stage": state.stage,
                        "epoch": ev.get("epoch", len(state.loss_history) + 1),
                        "total_epochs": ev.get("total_epochs"),
                        "loss": float(ev["loss"]),
                        "val_loss": float(ev["val_loss"]) if ev.get("val_loss") is not None else None,
                        "best_loss": float(ev["best_loss"]) if ev.get("best_loss") is not None else None,
                        "best_epoch": ev.get("best_epoch"),
                        "lr": float(ev["lr"]) if ev.get("lr") is not None else None,
                        "patience": ev.get("patience"),
                        "max_patience": ev.get("max_patience"),
                    }
                    state.loss_history.append(entry)
                    if len(state.loss_history) > 2500:
                        state.loss_history = state.loss_history[-2500:]
                    state.metrics = {
                        "epoch": entry["epoch"],
                        "total_epochs": entry["total_epochs"],
                        "loss": entry["loss"],
                        "val_loss": entry["val_loss"],
                        "best_loss": entry["best_loss"],
                        "best_epoch": entry["best_epoch"],
                        "lr": entry["lr"],
                        "patience": entry["patience"],
                        "max_patience": entry["max_patience"],
                    }

        def _invoke_fn() -> Any:
            try:
                sig = inspect.signature(fn)
                params = sig.parameters.values()
                takes_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
                n_pos = sum(
                    1
                    for p in params
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                )
                if takes_varargs or n_pos >= 3:
                    return fn(progress_cb, cancel_ev, stop_early_ev)
            except (ValueError, TypeError):
                pass
            return fn(progress_cb, cancel_ev)

        def worker() -> None:
            try:
                res = _invoke_fn()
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

    def stop_early(self, job_id: Optional[str] = None) -> bool:
        with self._lock:
            target = job_id or self._active_job_id
            if not target or target not in self._stop_early_events:
                return False
            st = self._jobs.get(target)
            if st is None or st.status != "running":
                return False
            self._stop_early_events[target].set()
            return True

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
                "metrics": st.metrics,
                "logs": st.logs[-60:],
                "result": st.result,
                "error": st.error,
            }
