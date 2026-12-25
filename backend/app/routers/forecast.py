import json
import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/forecast", tags=["Engine 2: Demand Forecast"])

MODEL_PATH = "backend/app/models/forecast_lgbm.joblib"
METRICS_PATH = "backend/app/models/forecast_metrics.json"
SALES_DATA_PATH = "data/raw/sales_demand.csv"

model = joblib.load(MODEL_PATH)
with open(METRICS_PATH, "r") as f:
    metrics = json.load(f)

sku_lookup = {s["sku_id"]: (idx, s) for idx, s in enumerate(metrics["skus"])}


class ForecastRequest(BaseModel):
    sku_id: str = Field(..., example="SKU-101")
    current_stock: int = Field(..., ge=0, example=200)
    horizon_days: int = Field(7, ge=1, le=30, example=7)
    promo_active: int = Field(0, ge=0, le=1, example=0)


@router.get("/metrics")
def get_forecast_metrics():
    return metrics


@router.get("/skus")
def list_skus():
    return {"skus": metrics["skus"]}


@router.post("/predict")
def predict_demand(req: ForecastRequest):
    if req.sku_id not in sku_lookup:
        raise HTTPException(
            status_code=404,
            detail=f"SKU '{req.sku_id}' not found. Available SKUs: {list(sku_lookup.keys())}",
        )

    try:
        sku_idx, sku_info = sku_lookup[req.sku_id]
        df = pd.read_csv(SALES_DATA_PATH)
        sku_hist = df[df["sku_id"] == req.sku_id].sort_values("date")
        recent_demands = sku_hist["demand"].values[-14:].tolist()

        last_date = pd.to_datetime(sku_hist["date"].iloc[-1])
        predictions = []

        for step in range(1, req.horizon_days + 1):
            pred_date = last_date + pd.Timedelta(days=step)
            dow = pred_date.dayofweek
            month = pred_date.month
            is_weekend = int(dow >= 5)
            lag_7 = recent_demands[-7]
            lag_14 = recent_demands[-14]
            rolling_mean_7 = float(np.mean(recent_demands[-7:]))

            features = np.array([[
                sku_idx,
                dow,
                month,
                is_weekend,
                req.promo_active,
                lag_7,
                lag_14,
                rolling_mean_7,
            ]])
            pred = max(1, int(round(float(model.predict(features)[0]))))
            recent_demands.append(pred)
            predictions.append({
                "date": pred_date.strftime("%Y-%m-%d"),
                "predicted_demand": pred,
            })

        total_forecast = sum(p["predicted_demand"] for p in predictions)
        avg_daily = total_forecast / req.horizon_days
        safety_stock = int(round(avg_daily * 2))
        reorder_point = int(round(avg_daily * sku_info["lead_time_days"] + safety_stock))
        recommended_order_qty = max(0, reorder_point + total_forecast - req.current_stock)
        stockout_risk = "HIGH" if req.current_stock < avg_daily * sku_info["lead_time_days"] else (
            "MEDIUM" if req.current_stock < reorder_point else "LOW"
        )

        return {
            "sku_id": req.sku_id,
            "sku_name": sku_info["name"],
            "current_stock": req.current_stock,
            "horizon_days": req.horizon_days,
            "total_forecasted_demand": total_forecast,
            "avg_daily_demand": round(avg_daily, 2),
            "safety_stock": safety_stock,
            "reorder_point": reorder_point,
            "recommended_order_qty": recommended_order_qty,
            "estimated_order_cost": round(recommended_order_qty * sku_info["unit_cost"], 2),
            "stockout_risk": stockout_risk,
            "daily_forecast": predictions,
            "model_version": "forecast_lgbm_v1",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))