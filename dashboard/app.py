import time
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Spark Commerce AI | Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: #111827; border: 1px solid #1f2937;
        border-radius: 12px; padding: 1rem 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fetch_json(path: str):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=5)
        r.raise_for_status()
        return r.json(), None
    except Exception as exc:
        return None, str(exc)


def post_json(path: str, payload: dict):
    try:
        t0 = time.time()
        r = requests.post(f"{API_BASE}{path}", json=payload, timeout=15)
        latency_ms = round((time.time() - t0) * 1000, 1)
        r.raise_for_status()
        return r.json(), latency_ms, None
    except Exception as exc:
        return None, 0.0, str(exc)


# Sidebar Navigation
with st.sidebar:
    st.markdown("## ⚡ Spark Commerce AI")
    st.caption("Autonomous Commerce Intelligence v1.0")
    st.divider()

    page = st.radio(
        "Workspace",
        [
            "Executive Overview",
            "Engine 1: Fraud Shield",
            "Engine 2: Demand & Inventory",
            "Engine 3: RAG Copilot",
            "Unified Ops Simulator",
        ],
    )

    st.divider()
    root_data, _ = fetch_json("/")
    if root_data:
        st.success("Gateway Online (`127.0.0.1:8000`)")
        for eng, status in root_data.get("engines", {}).items():
            st.markdown(f"- `{eng}`: **{status.upper()}**")
    else:
        st.error("Gateway Offline. Start Uvicorn on port 8000.")
    st.markdown("[Open Swagger UI](http://127.0.0.1:8000/docs)")


# ---------------------------------------------------------
# PAGE 1: EXECUTIVE OVERVIEW
# ---------------------------------------------------------
if page == "Executive Overview":
    st.title("⚡ Spark Commerce AI — Executive Command Center")
    st.caption("Unified Real-Time Fraud Shield • Demand Forecasting & Inventory Optimizer • Hybrid FAISS+BM25 RAG Copilot")

    fraud_m, _ = fetch_json("/fraud/metrics")
    fc_m, _ = fetch_json("/forecast/metrics")
    cop_s, _ = fetch_json("/copilot/status")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active AI Engines", "3 / 3", "100% Online")
    c2.metric("Fraud Shield ROC-AUC", f"{fraud_m['roc_auc']:.4f}" if fraud_m else "—", f"PR-AUC {fraud_m['pr_auc']:.3f}" if fraud_m else "")
    c3.metric("Forecast MAPE (30d)", f"{fc_m['mape_percent']:.2f}%" if fc_m else "—", f"MAE {fc_m['mae']:.2f}" if fc_m else "")
    c4.metric("RAG Indexed Chunks", f"{cop_s['indexed_chunks']}" if cop_s else "—", cop_s.get("retriever", "") if cop_s else "")

    st.divider()
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Platform Architecture")
        st.markdown(
            """
            - **Unified Gateway:** FastAPI + CORS + Prometheus `/metrics` middleware
            - **Engine 1 (Fraud Shield):** Imbalanced LightGBM classifier trained on 20k transactions
            - **Engine 2 (Demand Forecast):** Multi-SKU LightGBM regressor with lag/rolling features & safety stock optimizer
            - **Engine 3 (RAG Copilot):** Hybrid Dense (`all-MiniLM-L6-v2` + FAISS) & Sparse (`BM25Okapi`) retrieval with exact citations
            """
        )

    with col_r:
        st.subheader("Monitored SKU Catalog")
        if fc_m and "skus" in fc_m:
            sku_df = pd.DataFrame(fc_m["skus"])
            st.dataframe(sku_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Live System Observability")
    if st.button("Refresh Prometheus Metrics Snapshot"):
        try:
            raw_metrics = requests.get(f"{API_BASE}/metrics", timeout=5).text
            lines = [ln for ln in raw_metrics.splitlines() if ln.startswith("spark_http_")]
            st.code("\n".join(lines[:25]) or "No custom spark_http_ metrics yet.", language="text")
        except Exception as e:
            st.error(f"Could not fetch metrics: {e}")


# ---------------------------------------------------------
# PAGE 2: ENGINE 1 - FRAUD SHIELD
# ---------------------------------------------------------
elif page == "Engine 1: Fraud Shield":
    st.title("🛡️ Engine 1: Real-Time Fraud Shield")
    st.caption("Sub-150ms LightGBM risk scoring with automated escalation tiers.")

    col_form, col_res = st.columns([1.1, 1])

    with col_form:
        with st.form("fraud_form"):
            st.subheader("Transaction Payload")
            f1, f2 = st.columns(2)
            amount = f1.number_input("Transaction Amount ($)", min_value=1.0, value=450.0, step=10.0)
            avg_user_amount = f2.number_input("User Avg Amount ($)", min_value=1.0, value=60.0, step=5.0)
            tx_count_5min = f1.number_input("Tx Count (Last 5 min)", min_value=0, value=4, step=1)
            tx_count_1hr = f2.number_input("Tx Count (Last 1 hr)", min_value=0, value=7, step=1)
            distance_from_home_km = f1.number_input("Distance from Home (km)", min_value=0.0, value=120.5, step=5.0)
            hour_of_day = f2.slider("Hour of Day (0-23)", 0, 23, 2)
            is_new_device = f1.selectbox("New Device?", [0, 1], index=1)
            is_international = f2.selectbox("International?", [0, 1], index=1)

            submitted = st.form_submit_button("⚡ Score Transaction", use_container_width=True, type="primary")

    with col_res:
        st.subheader("Risk Assessment")
        if submitted:
            payload = {
                "amount": amount,
                "tx_count_5min": tx_count_5min,
                "tx_count_1hr": tx_count_1hr,
                "avg_user_amount": avg_user_amount,
                "distance_from_home_km": distance_from_home_km,
                "hour_of_day": hour_of_day,
                "is_new_device": is_new_device,
                "is_international": is_international,
            }
            res, lat, err = post_json("/fraud/score", payload)
            if err:
                st.error(f"Scoring failed: {err}")
            else:
                prob_pct = res["fraud_probability"] * 100
                risk = res["risk_level"]
                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob_pct,
                        number={"suffix": "%"},
                        title={"text": f"Fraud Probability ({risk})"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#ef4444" if risk == "HIGH" else "#f59e0b" if risk == "MEDIUM" else "#10b981"},
                            "steps": [
                                {"range": [0, 40], "color": "#064e3b"},
                                {"range": [40, 70], "color": "#78350f"},
                                {"range": [70, 100], "color": "#7f1d1d"},
                            ],
                        },
                    )
                )
                fig.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
                st.plotly_chart(fig, use_container_width=True)

                action = (
                    "🚫 BLOCK & MANUAL REVIEW (2h SLA)" if risk == "HIGH"
                    else "🔐 STEP-UP VERIFICATION (OTP / 3DS)" if risk == "MEDIUM"
                    else "✅ AUTO-APPROVE"
                )
                st.info(f"**Recommended Action:** {action}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Amount Ratio", f"{res['amount_ratio']}x")
                m2.metric("API Latency", f"{lat} ms")
                m3.metric("Model", res["model_version"])
        else:
            st.caption("Adjust the transaction payload on the left and click **Score Transaction**.")


# ---------------------------------------------------------
# PAGE 3: ENGINE 2 - DEMAND & INVENTORY
# ---------------------------------------------------------
elif page == "Engine 2: Demand & Inventory":
    st.title("📈 Engine 2: Demand Forecasting & Inventory Optimizer")
    st.caption("Multi-SKU LightGBM forecasting with automated safety stock, reorder point, and purchase order recommendations.")

    sku_data, _ = fetch_json("/forecast/skus")
    sku_ids = [s["sku_id"] for s in sku_data["skus"]] if sku_data else ["SKU-101"]

    c1, c2, c3, c4 = st.columns(4)
    sku_id = c1.selectbox("Select SKU", sku_ids)
    current_stock = c2.number_input("Current Stock (Units)", min_value=0, value=200, step=10)
    horizon_days = c3.slider("Forecast Horizon (Days)", 3, 30, 14)
    promo_active = c4.selectbox("Promo Active?", [0, 1], index=0)

    if st.button("🚀 Generate Forecast & Reorder Plan", type="primary"):
        res, lat, err = post_json(
            "/forecast/predict",
            {
                "sku_id": sku_id,
                "current_stock": current_stock,
                "horizon_days": horizon_days,
                "promo_active": promo_active,
            },
        )
        if err:
            st.error(f"Forecast failed: {err}")
        else:
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Stockout Risk", res["stockout_risk"])
            k2.metric("Forecasted Demand", f"{res['total_forecasted_demand']} u")
            k3.metric("Safety Stock", f"{res['safety_stock']} u")
            k4.metric("Reorder Point", f"{res['reorder_point']} u")
            k5.metric("Recommended PO", f"{res['recommended_order_qty']} u", f"${res['estimated_order_cost']:,.0f}")

            df_fc = pd.DataFrame(res["daily_forecast"])
            fig = px.area(
                df_fc,
                x="date",
                y="predicted_demand",
                title=f"{res['sku_id']} — {res['sku_name']} Daily Demand Forecast ({lat} ms)",
                markers=True,
            )
            fig.add_hline(y=res["avg_daily_demand"], line_dash="dash", line_color="#f59e0b", annotation_text="Avg Daily Demand")
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("View Daily Forecast Table"):
                st.dataframe(df_fc, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# PAGE 4: ENGINE 3 - RAG COPILOT
# ---------------------------------------------------------
elif page == "Engine 3: RAG Copilot":
    st.title("🤖 Engine 3: Production RAG Copilot")
    st.caption("Hybrid Dense (FAISS `all-MiniLM-L6-v2`) + Sparse (`BM25Okapi`) operational intelligence with exact citations.")

    sample_qs = [
        "When should a transaction be blocked as HIGH fraud risk?",
        "How are safety stock and reorder point calculated?",
        "What is the SLA latency target and drift retraining threshold?",
        "What is the return policy for electronics and loyalty credit?",
    ]
    selected = st.selectbox("Quick Operational Questions", ["Custom..."] + sample_qs)
    default_q = "" if selected == "Custom..." else selected

    question = st.text_input("Ask the Spark Commerce AI Copilot:", value=default_q, placeholder="e.g. What is the lead time for SKU-104 Smart Watch?")
    top_k = st.slider("Top-K Citations", 1, 4, 2)

    if st.button("🔎 Ask Copilot", type="primary") and question.strip():
        res, lat, err = post_json("/copilot/ask", {"question": question, "top_k": top_k})
        if err:
            st.error(f"Copilot error: {err}")
        else:
            st.markdown(f"**Retriever:** `{res['retriever']}` | **Engine Latency:** `{res['latency_ms']} ms` | **Roundtrip:** `{lat} ms`")
            st.success(res["answer"])
            st.subheader("Sources & Citations")
            for i, cite in enumerate(res["citations"], 1):
                with st.expander(f"[{i}] {cite['source']} — {cite['section']} (Score: {cite['relevance_score']})"):
                    st.markdown(cite["excerpt"])


# ---------------------------------------------------------
# PAGE 5: UNIFIED OPS SIMULATOR
# ---------------------------------------------------------
elif page == "Unified Ops Simulator":
    st.title("🧪 Unified Autonomous Ops Simulator")
    st.caption("Trigger all 3 AI engines in one single end-to-end decision workflow.")

    sku_data, _ = fetch_json("/forecast/skus")
    sku_ids = [s["sku_id"] for s in sku_data["skus"]] if sku_data else ["SKU-104"]

    s1, s2, s3 = st.columns(3)
    sim_sku = s1.selectbox("Order SKU", sku_ids, index=min(3, len(sku_ids) - 1))
    sim_stock = s2.number_input("Current Warehouse Stock", min_value=0, value=150)
    sim_amt = s3.number_input("Order Amount ($)", min_value=10.0, value=890.0)

    if st.button("⚡ Run End-to-End 3-Engine Check", type="primary", use_container_width=True):
        with st.spinner("Running Fraud Shield → Demand Optimizer → RAG Policy Copilot..."):
            fraud_res, f_lat, _ = post_json("/fraud/score", {
                "amount": sim_amt, "tx_count_5min": 3, "tx_count_1hr": 6,
                "avg_user_amount": 120.0, "distance_from_home_km": 95.0,
                "hour_of_day": 3, "is_new_device": 1, "is_international": 1,
            })
            fc_res, fc_lat, _ = post_json("/forecast/predict", {
                "sku_id": sim_sku, "current_stock": sim_stock, "horizon_days": 7, "promo_active": 1,
            })
            rag_res, r_lat, _ = post_json("/copilot/ask", {
                "question": f"What policy applies to {fraud_res['risk_level']} fraud risk and {fc_res['stockout_risk']} stockout risk?",
                "top_k": 2,
            })

        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("1. Fraud Verdict")
            st.metric("Risk Level", fraud_res["risk_level"], f"{fraud_res['fraud_probability']*100:.1f}% prob")
            st.caption(f"Latency: {f_lat} ms")
        with c2:
            st.subheader("2. Inventory Verdict")
            st.metric("Stockout Risk", fc_res["stockout_risk"], f"PO: {fc_res['recommended_order_qty']} units")
            st.caption(f"Latency: {fc_lat} ms")
        with c3:
            st.subheader("3. Policy Verdict")
            st.metric("Retriever", rag_res["retriever"], f"{r_lat} ms")
            st.caption(f"Top citation: {rag_res['citations'][0]['section']}")

        st.divider()
        st.subheader("Applicable Operations Policy")
        st.info(rag_res["answer"])