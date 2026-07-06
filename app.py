import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent / "data"

st.set_page_config(page_title="AI Triage Dashboard", layout="wide")
st.title("AI Triage Dashboard")

results_path = DATA_DIR / "results.json"
if not results_path.exists():
    st.warning("No results yet. Run `python -m src.pipeline` first.")
    st.stop()

results = json.loads(results_path.read_text(encoding="utf-8"))
df = pd.DataFrame([
    {
        "id": r["id"],
        "message": r["original_message"][:100],
        "category": r["category"],
        "priority": r["priority"],
        "needs_human": r["needs_human"],
        "confidence": r["confidence"],
        "summary": r["summary"],
        "suggested_action": r["suggested_action"],
        "latency_ms": r["_meta"].get("latency_ms"),
        "tokens": r["_meta"].get("total_tokens"),
    }
    for r in results
])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total messages", len(df))
col2.metric("Flagged for human", int(df["needs_human"].sum()))
col3.metric("Avg confidence", f"{df['confidence'].mean():.2f}")
col4.metric("Avg latency (ms)", f"{df['latency_ms'].mean():.0f}")

st.divider()

c1, c2 = st.columns(2)
with c1:
    show_human_only = st.checkbox("Show only needs_human", value=False)
with c2:
    priority_filter = st.multiselect("Priority", ["P0", "P1", "P2", "P3"], default=["P0", "P1", "P2", "P3"])

view = df[df["priority"].isin(priority_filter)]
if show_human_only:
    view = view[view["needs_human"]]

st.dataframe(
    view.sort_values(["priority", "confidence"]),
    use_container_width=True,
    hide_index=True,
)
