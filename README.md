\# âš¡ Spark Commerce AI



\*\*Unified Autonomous Commerce Intelligence Platform\*\* combining three production AI engines behind a single observability-enabled FastAPI gateway and an interactive Streamlit Executive Command Center.



\## Architecture



\- \*\*Unified Gateway (`backend/app/main.py`):\*\* FastAPI + CORS + Prometheus `/metrics` middleware + auto-generated OpenAPI/Swagger UI (`/docs`).

\- \*\*Engine 1 â€” Real-Time Fraud Shield (`/fraud`):\*\* Imbalanced LightGBM classifier trained on 20,000 e-commerce transactions.

&#x20; - \*\*ROC-AUC:\*\* `0.8283` | \*\*PR-AUC:\*\* `0.4875` | \*\*F1:\*\* `0.456`

\- \*\*Engine 2 â€” Demand Forecasting \& Inventory Optimizer (`/forecast`):\*\* Multi-SKU LightGBM regressor with lag/rolling features, safety stock, reorder point, and purchase order optimization.

&#x20; - \*\*30-Day Backtest MAPE:\*\* `13.55%` | \*\*MAE:\*\* `7.78`

\- \*\*Engine 3 â€” Production RAG Copilot (`/copilot`):\*\* Hybrid dense (`all-MiniLM-L6-v2` + FAISS) and sparse (`BM25Okapi`) retrieval over operational playbooks with exact section citations and latency tracking.

\- \*\*Executive Command Center (`dashboard/app.py`):\*\* Interactive Streamlit + Plotly UI featuring real-time fraud scoring gauges, demand forecast charts, RAG citations, and an end-to-end 3-engine \*\*Unified Ops Simulator\*\*.



\## Quickstart (Local)



```bash

\# 1. Start the FastAPI Gateway

uvicorn backend.app.main:app --reload --port 8000



\# 2. Start the Streamlit Command Center (in a second terminal)

streamlit run dashboard/app.py

```



\- \*\*Command Center UI:\*\* http://localhost:8501

\- \*\*Swagger API Docs:\*\* http://127.0.0.1:8000/docs

\- \*\*Prometheus Metrics:\*\* http://127.0.0.1:8000/metrics



\## Run Automated Tests



```bash

pytest -v

```



\## Run with Docker



```bash

docker compose up --build

```
## Deployment (Render Free Tier)
- **Live API & Swagger Docs:** https://spark-commerce-ai.onrender.com/docs
- **Cold Start:** Free Docker instances spin down when idle; expect roughly ~50 seconds on the first request.
- **Memory & Thread Caps:** Runs on 512 MB RAM with `libgomp1`, single-worker Uvicorn (`--workers 1`), and `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` / `MKL_NUM_THREADS=1`.
- **Lazy-Loaded RAG Retrieval:** `HybridRAGEngine` defers dense FAISS + `all-MiniLM-L6-v2` loading so startup stays within free-tier memory limits.
