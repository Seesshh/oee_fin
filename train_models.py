"""
train_models.py
------------------------------------------------------------------
Trains the same family of regression models used in the original thesis
(linear, ridge, decision tree, random forest, XGBoost, LightGBM) to
predict OEE and its component KPIs:  OEE, AVAIL, PERF, QUAL, DT, APT, PBT.

Outputs:
  - models/<TARGET>_<best_model>.joblib   (best model per target)
  - outputs/model_performance.csv         (RMSE/MAE leaderboard)
  - outputs/feature_importance_OEE.csv    (SHAP-style importances for OEE)
------------------------------------------------------------------
"""

import os
import json
import warnings

import numpy as np
import pandas as pd
from joblib import dump

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False
try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

TARGETS = ["OEE", "AVAIL", "PERF", "QUAL", "DT", "APT", "PBT"]

FEATURE_COLUMNS = [
    # order info
    "ProductCode", "Code", "Previous_ProductCode", "OrderQuantity",
    # product physical info
    "FS_Breite", "FS_Laenge", "FS_Tiefe", "PBL_Breite", "PBL_Laenge",
    "Tuben_Durchmesser", "Tuben_Laenge", "CALC_PACKGROESSE",
    "CALC_WIRKSTOFF", "CALC_ALUFOLIE",
    # historic changeover features
    "10th_Percentile_Auftragswechsel", "10th_Percentile_Primaer",
    "10th_Percentile_Sekundaer",
    "Historic_Avg_Auftragswechsel", "Historic_Avg_Primaer",
    "Historic_Avg_Sekundaer",
]


def _build_models():
    models = {
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "dt": DecisionTreeRegressor(max_depth=10, random_state=42),
        "rf": RandomForestRegressor(n_estimators=200, max_depth=14,
                                    n_jobs=-1, random_state=42),
    }
    if HAS_XGB:
        models["xgb"] = XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1, random_state=42,
            verbosity=0,
        )
    if HAS_LGBM:
        models["lgbm"] = LGBMRegressor(
            n_estimators=400, max_depth=-1, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1, random_state=42,
            verbose=-1,
        )
    return models


def _encode(X: pd.DataFrame):
    X = X.copy()
    encoders = {}
    for col in X.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
    X = X.fillna(0)
    return X, encoders


def run(data_path="data/oee_features.parquet"):
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_parquet(data_path)
    feats = [c for c in FEATURE_COLUMNS if c in df.columns]

    leaderboard = []
    best_per_target = {}

    for target in TARGETS:
        X = df[feats].copy()
        y = df[target].astype(float)
        X, encoders = _encode(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.10, random_state=42
        )

        best = {"rmse": np.inf}
        for name, model in _build_models().items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
            mae = float(mean_absolute_error(y_test, pred))
            leaderboard.append({
                "target": target, "model": name,
                "val_RMSE": round(rmse, 5), "val_MAE": round(mae, 5),
            })
            if rmse < best["rmse"]:
                best = {"rmse": rmse, "mae": mae, "name": name,
                        "model": model, "features": feats, "encoders": encoders}

        dump({"model": best["model"], "features": feats,
              "encoders": best["encoders"], "target": target},
             f"models/{target}_{best['name']}.joblib")
        best_per_target[target] = {"model": best["name"],
                                   "rmse": round(best["rmse"], 5),
                                   "mae": round(best["mae"], 5)}
        print(f"  {target:>6}: best={best['name']:<6} RMSE={best['rmse']:.4f}")

        # feature importance for the headline OEE model
        if target == "OEE" and hasattr(best["model"], "feature_importances_"):
            fi = pd.DataFrame({
                "feature": feats,
                "importance": best["model"].feature_importances_,
            }).sort_values("importance", ascending=False)
            fi.to_csv("outputs/feature_importance_OEE.csv", index=False)

    lb = pd.DataFrame(leaderboard).sort_values(["target", "val_RMSE"])
    lb.to_csv("outputs/model_performance.csv", index=False)
    with open("outputs/best_models.json", "w") as f:
        json.dump(best_per_target, f, indent=2)

    print("\nLeaderboard saved -> outputs/model_performance.csv")
    return lb, best_per_target


if __name__ == "__main__":
    run()
