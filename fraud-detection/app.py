from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.config import PATHS
from fraud_detection.graph_store import LocalGraphStore
from fraud_detection.pipeline import load_dashboard_context, run_end_to_end


def baseline_frame(metrics: dict) -> pd.DataFrame:
    rows = []
    for model_name, payload in metrics.items():
        row = {"model": model_name}
        row.update({key: value for key, value in payload.items() if key != "confusion_matrix"})
        rows.append(row)
    return pd.DataFrame(rows)


def draw_graph(store: LocalGraphStore) -> plt.Figure:
    graph = store.build_networkx_graph(limit=120)
    suspicious = {item["account_id"] for item in store.suspicious_accounts(top_n=10)}

    figure, axis = plt.subplots(figsize=(11, 7))
    if graph.number_of_nodes() == 0:
        axis.text(0.5, 0.5, "Run the pipeline to generate graph data.", ha="center", va="center")
        axis.axis("off")
        return figure

    position = nx.spring_layout(graph, seed=42, k=1.2)
    colors = ["#d94841" if node in suspicious else "#8ecae6" for node in graph.nodes]
    sizes = [580 if node in suspicious else 320 for node in graph.nodes]
    nx.draw_networkx(
        graph,
        pos=position,
        node_color=colors,
        node_size=sizes,
        edge_color="#b7c3d0",
        font_size=7,
        arrows=True,
        width=0.8,
        ax=axis,
    )
    axis.set_title("Recent transfer graph snapshot")
    axis.axis("off")
    return figure


st.set_page_config(page_title="Graph AML Detection", layout="wide")
st.title("Realtime graph-based AML detection")
st.caption(
    "End-to-end demo aligned with the thesis architecture: ingest, stream processing, graph store, "
    "offline training, alert engine, decision engine and online scoring."
)

with st.sidebar:
    st.subheader("Pipeline controls")
    force_regenerate = st.checkbox("Regenerate synthetic AML dataset", value=False)
    live_messages = st.slider("Live messages to replay", min_value=40, max_value=400, value=250, step=10)
    run_clicked = st.button("Run full pipeline", type="primary")

if run_clicked or not PATHS.pipeline_summary.exists():
    with st.spinner("Running offline and online pipeline..."):
        run_end_to_end(force_regenerate=force_regenerate, live_messages=live_messages)

context = load_dashboard_context()
store = LocalGraphStore(PATHS.graph_state)
graph_snapshot = context["graph"]
decision_counts = context["decision_summary"].get("decision_counts", {})

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Transfers in graph", len(graph_snapshot.get("transfers", [])))
col2.metric("Accounts", len(graph_snapshot.get("accounts", {})))
col3.metric("Alerts", len(graph_snapshot.get("alerts", [])))
col4.metric("Blocked", int(decision_counts.get("BLOCK", 0)))
col5.metric("Review", int(decision_counts.get("REVIEW", 0)))

tab1, tab2, tab3, tab4 = st.tabs(["Architecture", "Offline model", "Alerts and decisions", "Graph trace"])

with tab1:
    st.markdown(
        """
        ### Implemented blocks
        - `producer/app.py`: replay historical transactions to the history topic.
        - `stream_processing/stream_to_neo4j.py`: consume topic records and persist them into the graph store.
        - `training/feature_extraction.py`: build leakage-safe graph features in chronological order.
        - `training/train_baseline.py` and `training/train_random_forest.py`: baseline and final model training.
        - `scoring/alert_engine.py`: offline alert scoring on the held-out test window.
        - `decision/block_engine.py`: ALLOW, ALERT_ONLY, REVIEW, BLOCK policy engine.
        - `online/send_live_from_dataset.py` and `online/online_scoring_consumer.py`: near real-time replay and scoring.
        - `artifacts/graph/graph_state.json`: local graph persistence for demo mode.
        """
    )
    st.info(
        "The demo keeps the architecture from the diagram but defaults to a local topic and a local graph "
        "store so it can run without Kafka, Spark, and Neo4j already provisioned."
    )

with tab2:
    baselines = baseline_frame(context["baseline_metrics"])
    if not baselines.empty:
        st.subheader("Baseline validation metrics")
        st.dataframe(baselines, use_container_width=True)

    test_metrics = context["model_metrics"].get("test_metrics", {})
    if test_metrics:
        st.subheader("Random forest test metrics")
        st.json(test_metrics, expanded=False)

    importance = context["feature_importance"]
    if not importance.empty:
        st.subheader("Top feature importance")
        st.bar_chart(importance.head(12).set_index("feature"))

with tab3:
    scored = context["offline_scored"]
    decisions = context["decisions"]
    online_summary = context["online_summary"]

    if not scored.empty:
        st.subheader("Offline suspicious transactions")
        st.dataframe(
            scored.sort_values("score", ascending=False).head(20)[
                ["transfer_id", "sender_account", "receiver_account", "score", "predicted_label", "is_laundering"]
            ],
            use_container_width=True,
        )

    if not decisions.empty:
        st.subheader("Decision breakdown")
        st.dataframe(
            decisions[["transfer_id", "sender_account", "receiver_account", "score", "decision"]].head(25),
            use_container_width=True,
        )

    latest_results = pd.DataFrame(online_summary.get("latest_results", []))
    if not latest_results.empty:
        st.subheader("Latest online decisions")
        st.dataframe(latest_results, use_container_width=True)

with tab4:
    suspicious_accounts = pd.DataFrame(store.suspicious_accounts(top_n=15))
    if not suspicious_accounts.empty:
        st.subheader("Suspicious accounts")
        st.dataframe(suspicious_accounts, use_container_width=True)

    st.subheader("Transfer graph")
    st.pyplot(draw_graph(store), clear_figure=True)
