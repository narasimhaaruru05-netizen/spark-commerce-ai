from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time

from backend.app.routers import fraud, forecast, copilot

app = FastAPI(
    title="Spark Commerce AI",
    description="Unified Autonomous Commerce Intelligence Platform: Real-Time Fraud Shield, Demand Forecasting & Inventory Optimizer, and Production RAG Copilot.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register Engine Routers
app.include_router(fraud.router)
app.include_router(forecast.router)
app.include_router(copilot.router)

# Prometheus Observability Metrics
REQUEST_COUNT = Counter(
    "spark_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "spark_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
)

@app.middleware("http")
async def track_metrics(request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    endpoint = request.url.path
    REQUEST_COUNT.labels(request.method, endpoint, response.status_code).inc()
    REQUEST_LATENCY.labels(request.method, endpoint).observe(duration)
    return response

@app.get("/", tags=["Gateway"])
def root():
    return {
        "platform": "Spark Commerce AI",
        "version": "1.0.0",
        "engines": {
            "fraud_shield": "online",
            "demand_forecast": "online",
            "rag_copilot": "online",
        },
        "docs": "/docs",
    }

@app.get("/health", tags=["Gateway"])
def health():
    return {"status": "ok", "service": "spark-commerce-ai-gateway"}

@app.get("/metrics", tags=["Observability"])
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)