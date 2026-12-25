import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, classification_report
import lightgbm as lgb

RANDOM_STATE = 42
os.makedirs("data/raw", exist_ok=True)
os.makedirs("backend/app/models", exist_ok=True)

def generate_synthetic_transactions(n_samples: int = 20000) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    
    # Realistic e-commerce transaction features
    amount = np.round(rng.lognormal(mean=4.0, sigma=1.1, size=n_samples), 2)
    tx_count_5min = rng.poisson(lam=1.2, size=n_samples)
    tx_count_1hr = tx_count_5min + rng.poisson(lam=2.5, size=n_samples)
    avg_user_amount = np.round(rng.lognormal(mean=3.8, sigma=0.7, size=n_samples), 2)
    amount_ratio = np.round(amount / (avg_user_amount + 1.0), 3)
    distance_from_home_km = np.round(rng.exponential(scale=18.0, size=n_samples), 2)
    hour_of_day = rng.integers(0, 24, size=n_samples)
    is_new_device = rng.binomial(1, 0.12, size=n_samples)
    is_international = rng.binomial(1, 0.08, size=n_samples)

    # Fraud risk logit (imbalanced ~3-5% fraud rate)
    risk_score = (
        -4.2
        + 0.45 * np.clip(amount_ratio - 2.0, 0, 10)
        + 0.55 * np.clip(tx_count_5min - 2, 0, 10)
        + 0.03 * np.clip(distance_from_home_km - 50, 0, 200)
        + 1.35 * is_new_device
        + 1.15 * is_international
        + 0.65 * ((hour_of_day >= 1) & (hour_of_day <= 5)).astype(int)
    )
    prob = 1.0 / (1.0 + np.exp(-risk_score))
    is_fraud = rng.binomial(1, prob)

    df = pd.DataFrame({
        "amount": amount,
        "tx_count_5min": tx_count_5min,
        "tx_count_1hr": tx_count_1hr,
        "avg_user_amount": avg_user_amount,
        "amount_ratio": amount_ratio,
        "distance_from_home_km": distance_from_home_km,
        "hour_of_day": hour_of_day,
        "is_new_device": is_new_device,
        "is_international": is_international,
        "is_fraud": is_fraud,
    })
    return df

def train_fraud_model():
    print("Generating synthetic e-commerce transactions...")
    df = generate_synthetic_transactions(20000)
    raw_path = "data/raw/fraud_transactions.csv"
    df.to_csv(raw_path, index=False)
    print(f"Saved {len(df)} transactions to {raw_path} (Fraud rate: {df['is_fraud'].mean():.2%})")

    feature_cols = [c for c in df.columns if c != "is_fraud"]
    X = df[feature_cols]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "fraud_rate": round(float(df["is_fraud"].mean()), 4),
        "features": feature_cols,
    }

    print("\n=== Fraud Shield Evaluation ===")
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, preds, digits=4))

    model_path = "backend/app/models/fraud_lgbm.joblib"
    metrics_path = "backend/app/models/fraud_metrics.json"
    joblib.dump(model, model_path)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model to {model_path} and metrics to {metrics_path}")

if __name__ == "__main__":
    train_fraud_model()