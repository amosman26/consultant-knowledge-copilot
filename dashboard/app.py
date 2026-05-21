from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.config import METRICS_DIR
from app.kpi import kpi_summary, read_kpi_runs

st.set_page_config(page_title="RAG Evaluation Dashboard", layout="wide")
st.title("Consultant Knowledge Copilot - Evaluation Dashboard")

summary_path = METRICS_DIR / "eval_summary.json"
rows_path = METRICS_DIR / "eval_rows.csv"

if not summary_path.exists() or not rows_path.exists():
    st.warning("No evaluation output found yet. Run /evaluate or scripts/evaluate.py first.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
rows = pd.read_csv(rows_path)

col1, col2, col3 = st.columns(3)
col1.metric("Samples", int(summary["samples"]))
col2.metric("Retrieval Recall@K", f"{summary['retrieval_recall_at_k']:.2%}")
col3.metric("Average Confidence", f"{summary['avg_confidence']:.3f}")

st.subheader("Per-Question Results")
st.dataframe(rows, use_container_width=True)

st.subheader("Failure Cases")
fails = rows[rows["found_in_top_k"] == False]
st.dataframe(fails, use_container_width=True)

st.divider()
st.header("Business KPI - Prep Time Reduction")

kpi = kpi_summary()
k1, k2, k3 = st.columns(3)
k1.metric("Manual Avg Time", f"{kpi['manual_avg_sec']:.1f}s")
k2.metric("Copilot Avg Time", f"{kpi['copilot_avg_sec']:.1f}s")
k3.metric("Time Saved", f"{kpi['time_saved_pct']:.2%}")

st.caption(f"Estimated time saved per task: {kpi['time_saved_sec']:.1f}s")

kpi_rows = read_kpi_runs()
if kpi_rows.empty:
    st.info("No KPI runs yet. Use scripts/kpi.py add to log manual and copilot timings.")
else:
    st.subheader("KPI Run Log")
    st.dataframe(kpi_rows, use_container_width=True)
