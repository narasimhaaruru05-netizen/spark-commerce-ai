import json
import joblib
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/fraud", tags=["Engine 1: Fraud Shield"])

MODEL_PATH = "backend/app/models/fraud_lgbm.joblib"
METRICS_PATH = "backend/app/models/fraud_metrics.json"

model = joblib.load(MODEL_PATH)
with open(METRICS_PATH, "r") as f:
    metrics = json.load(f)


class TransactionRequest(BaseModel):
    amount: float = Field(..., example=450.0)
    tx_count_5min: int = Field(..., example=4)
    tx_count_1hr: int = Field(..., example=7)
    avg_user_amount: float = Field(..., example=60.0)
    distance_from_home_km: float = Field(..., example=120.5)
    hour_of_day: int = Field(..., ge=0, le=23, example=2)
    is_new_device: int = Field(..., ge=0, le=1, example=1)
    is_international: int = Field(..., ge=0, le=1, example=1)


@router.get("/metrics")
def get_fraud_metrics():
    return metrics


@router.post("/score")
def score_transaction(tx: TransactionRequest):
    try:
        amount_ratio = round(tx.amount / (tx.avg_user_amount + 1.0), 3)
        features = np.array([[
            tx.amount,
            tx.tx_count_5min,
            tx.tx_count_1hr,
            tx.avg_user_amount,
            amount_ratio,
            tx.distance_from_home_km,
            tx.hour_of_day,
            tx.is_new_device,
            tx.is_international,
        ]])
        prob = float(model.predict_proba(features)[0][1])
        risk_level = (
            "HIGH" if prob >= 0.70 else "MEDIUM" if prob >= 0.40 else "LOW"
        )
        return {
            "fraud_probability": round(prob, 4),
            "is_fraud_flagged": prob >= 0.50,
            "risk_level": risk_level,
            "amount_ratio": amount_ratio,
            "model_version": "fraud_lgbm_v1",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))