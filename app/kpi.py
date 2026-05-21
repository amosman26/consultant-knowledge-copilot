from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from app.config import KPI_FILE, METRICS_DIR


@dataclass
class KpiRun:
    timestamp_utc: str
    task_id: str
    mode: str
    duration_sec: float
    notes: str


def _ensure_store() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    if not KPI_FILE.exists():
        pd.DataFrame(
            columns=["timestamp_utc", "task_id", "mode", "duration_sec", "notes"]
        ).to_csv(KPI_FILE, index=False)


def record_kpi_run(task_id: str, mode: str, duration_sec: float, notes: str = "") -> dict:
    clean_mode = mode.strip().lower()
    if clean_mode not in {"manual", "copilot"}:
        raise ValueError("mode must be one of: manual, copilot")

    if duration_sec <= 0:
        raise ValueError("duration_sec must be > 0")

    _ensure_store()
    row = KpiRun(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        task_id=task_id.strip(),
        mode=clean_mode,
        duration_sec=float(duration_sec),
        notes=notes.strip(),
    )
    pd.DataFrame([row.__dict__]).to_csv(KPI_FILE, mode="a", header=False, index=False)

    return row.__dict__


def kpi_summary(task_id: str | None = None) -> dict:
    _ensure_store()
    df = pd.read_csv(KPI_FILE)
    if df.empty:
        return {
            "samples": 0,
            "manual_avg_sec": 0.0,
            "copilot_avg_sec": 0.0,
            "time_saved_pct": 0.0,
            "time_saved_sec": 0.0,
        }

    if task_id:
        df = df[df["task_id"] == task_id]

    if df.empty:
        return {
            "samples": 0,
            "manual_avg_sec": 0.0,
            "copilot_avg_sec": 0.0,
            "time_saved_pct": 0.0,
            "time_saved_sec": 0.0,
        }

    manual = df[df["mode"] == "manual"]["duration_sec"]
    copilot = df[df["mode"] == "copilot"]["duration_sec"]

    manual_avg = float(manual.mean()) if not manual.empty else 0.0
    copilot_avg = float(copilot.mean()) if not copilot.empty else 0.0

    time_saved_sec = max(0.0, manual_avg - copilot_avg)
    time_saved_pct = (time_saved_sec / manual_avg) if manual_avg > 0 else 0.0

    return {
        "samples": int(len(df)),
        "manual_avg_sec": round(manual_avg, 2),
        "copilot_avg_sec": round(copilot_avg, 2),
        "time_saved_pct": round(time_saved_pct, 4),
        "time_saved_sec": round(time_saved_sec, 2),
    }


def read_kpi_runs(task_id: str | None = None) -> pd.DataFrame:
    _ensure_store()
    df = pd.read_csv(KPI_FILE)
    if task_id:
        df = df[df["task_id"] == task_id]
    return df
