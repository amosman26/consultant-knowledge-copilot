from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.config import METRICS_DIR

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
