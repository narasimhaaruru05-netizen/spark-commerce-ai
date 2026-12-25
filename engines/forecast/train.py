import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb

RANDOM_STATE = 42
os.makedirs("data/raw", exist_ok=True)
os.makedirs("backend/app/models", exist_ok=True)

SKUS = [
    {"sku_id": "SKU-101", "name": "Wireless Earbuds", "base_demand": 85, "lead_time_days": 5, "unit_cost": 35.0},
    {"sku_id": "SKU-102", "name": "Mechanical Keyboard", "base_demand": 40, "lead_time_days": 7, "unit_cost": 65.0},
    {"sku_id": "SKU-103", "name": "USB-C Hub", "base_demand": 60, "lead_time_days": 4, "unit_cost": 22.0},
    {"sku_id": "SKU-104", "name": "Smart Watch", "base_demand": 30, "lead_time_days": 10, "unit_cost": 120.0},
    {"sku_id": "SKU-105", "name": "Laptop Stand", "base_demand": 55, "lead_time_days": 3, "unit_cost": 28.0},
]

def generate_sales_data(days: int = 365) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    dates = pd.date_range(end="2026-12-25", periods=days, freq="D")
    rows = []

    for sku_idx, sku in enumerate(SKUS):
        for i, date in enumerate(dates):
            dow = date.dayofweek
            month = date.month
            is_weekend = int(dow >= 5)
            promo_active = int(rng.random() < 0.12)

            seasonal = 1.0 + 0.20 * np.sin(2 * np.pi * i / 365.0)
            weekend_boost = 1.18 if is_weekend else 1.0
            promo_boost = 1.35 if promo_active else 1.0
            noise = rng.normal(0, sku["base_demand"] * 0.12)

            demand = max(1, int(round(sku["base_demand"] * seasonal * weekend_boost * promo_boost + noise)))
            rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "sku_id": sku["sku_id"],
                "sku_idx": sku_idx,
                "sku_name": sku["name"],
                "day_of_week": dow,
                "month": month,
                "is_weekend": is_weekend,
                "promo_active": promo_active,
                "lead_time_days": sku["lead_time_days"],
                "unit_cost": sku["unit_cost"],
                "demand": demand,
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    df["lag_7"] = df.groupby("sku_id")["demand"].shift(7).bfill()
    df["lag_14"] = df.groupby("sku_id")["demand"].shift(14).bfill()
    df["rolling_mean_7"] = (
        df.groupby("sku_id")["demand"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
        .bfill()
    )
    return df

def train_forecast_model():
    print("Generating synthetic multi-SKU daily sales data...")
    df = generate_sales_data(365)
    raw_path = "data/raw/sales_demand.csv"
    df.to_csv(raw_path, index=False)
    print(f"Saved {len(df)} records to {raw_path}")

    feature_cols = ["sku_idx", "day_of_week", "month", "is_weekend", "promo_active", "lag_7", "lag_14", "rolling_mean_7"]
    
    # Time-based split: last 30 days as test set
    cutoff = sorted(df["date"].unique())[-30]
    train_df = df[df["date"] < cutoff]
    test_df = df[df["date"] >= cutoff]

    model = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    model.fit(train_df[feature_cols], train_df["demand"])

    preds = np.clip(model.predict(test_df[feature_cols]), 1, None)
    actuals = test_df["demand"].values

    mae = float(mean_absolute_error(actuals, preds))
    rmse = float(np.sqrt(mean_squared_error(actuals, preds)))
    mape = float(np.mean(np.abs((actuals - preds) / np.maximum(actuals, 1))) * 100)

    metrics = {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_percent": round(mape, 2),
        "features": feature_cols,
        "skus": SKUS,
    }

    print("\n=== Demand Forecast Evaluation (30-Day Backtest) ===")
    print(json.dumps(metrics, indent=2))

    model_path = "backend/app/models/forecast_lgbm.joblib"
    metrics_path = "backend/app/models/forecast_metrics.json"
    joblib.dump(model, model_path)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model to {model_path} and metrics to {metrics_path}")

if __name__ == "__main__":
    train_forecast_model()