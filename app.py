"""
app.py
------------------------------------------------------------------
Flask web interface (replaces the original Flask frontend). Lets a
planner pick a product / line / order quantity, predicts OEE + KPIs
with the trained models, and shows the financial impact live.

Run:  python app.py   ->   http://localhost:8000

------------------------------------------------------------------
"""

import os
import glob

import numpy as np
import pandas as pd
from joblib import load
from flask import Flask, render_template, request, jsonify

import financials as fin

app = Flask(__name__)

DATA = pd.read_parquet("data/oee_features.parquet")
MODELS = {}


def _load_models():
    for path in glob.glob("models/*.joblib"):
        bundle = load(path)
        MODELS[bundle["target"]] = bundle


def _predict(row: pd.DataFrame, target: str) -> float:
    bundle = MODELS[target]
    X = row[bundle["features"]].copy()
    for col, le in bundle["encoders"].items():
        if col in X.columns:
            X[col] = X[col].astype(str).map(
                lambda v: le.transform([v])[0] if v in le.classes_ else 0
            )
    X = X.fillna(0)
    return float(bundle["model"].predict(X)[0])


@app.route("/")
def index():
    import json as _json
    products = sorted(DATA["ProductCode"].unique().tolist())
    lines = sorted(DATA["Code"].unique().tolist())
    server_data = _json.dumps({"products": products, "lines": lines})
    html = render_template("index.html", products=products, lines=lines)
    # inject the server-side product/line lists into the static placeholder
    html = html.replace("__SERVER_DATA__", server_data)
    return html


@app.route("/api/insights")
def insights():
    """Serves all aggregates the dashboard charts need (live from data)."""
    import json as _json
    df = pd.read_parquet("data/oee_financials.parquet")

    # OEE histogram
    hist, edges = np.histogram(df["OEE"], bins=20, range=(0, 1))

    # per-line performance
    line = (df.groupby("Code")
              .agg(oee=("OEE", "mean"), avail=("AVAIL", "mean"),
                   perf=("PERF", "mean"), qual=("QUAL", "mean"),
                   loss=("cost_oee_loss_total", "sum"), orders=("OEE", "size"))
              .round(4).reset_index())

    # top-loss products
    prod = (df.groupby("ProductCode")
              .agg(oee=("OEE", "mean"), loss=("cost_oee_loss_total", "sum"),
                   orders=("OEE", "size"))
              .round(2).sort_values("loss", ascending=False)
              .head(12).reset_index())

    # loss split per line (stacked)
    line_split = (df.groupby("Code")
                    .agg(avail_loss=("cost_availability_loss", "sum"),
                         perf_loss=("cost_performance_loss", "sum"),
                         qual_loss=("cost_quality_loss", "sum"))
                    .round(0).reset_index())

    out = {
        "summary": {
            "orders": int(len(df)),
            "products": int(df["ProductCode"].nunique()),
            "lines": int(df["Code"].nunique()),
            "mean_oee": round(float(df["OEE"].mean()), 4),
            "mean_avail": round(float(df["AVAIL"].mean()), 4),
            "mean_perf": round(float(df["PERF"].mean()), 4),
            "mean_qual": round(float(df["QUAL"].mean()), 4),
        },
        "histogram": {"counts": [int(x) for x in hist],
                      "edges": [round(float(e), 3) for e in edges]},
        "by_line": _json.loads(line.to_json(orient="records")),
        "top_products": _json.loads(prod.to_json(orient="records")),
        "line_loss_split": _json.loads(line_split.to_json(orient="records")),
    }
    # attach financial summary + leaderboard if present
    try:
        out["financial_summary"] = _json.load(open("outputs/financial_summary.json"))
    except Exception:
        out["financial_summary"] = {}
    try:
        lb = pd.read_csv("outputs/model_performance.csv")
        out["leaderboard"] = _json.loads(lb.to_json(orient="records"))
    except Exception:
        out["leaderboard"] = []
    try:
        fi = pd.read_csv("outputs/feature_importance_OEE.csv").head(15)
        out["feature_importance"] = _json.loads(fi.to_json(orient="records"))
    except Exception:
        out["feature_importance"] = []
    return jsonify(out)


@app.route("/predict", methods=["POST"])
def predict():
    req = request.get_json()
    product = req["product"]
    line = req["line"]
    order_qty = float(req.get("order_qty", 20000))

    # take a representative feature row for this product/line
    subset = DATA[(DATA["ProductCode"] == product)]
    if subset.empty:
        subset = DATA
    row = subset.iloc[[0]].copy()
    row["Code"] = line
    row["OrderQuantity"] = order_qty

    preds = {t: _predict(row, t) for t in ["OEE", "AVAIL", "PERF", "QUAL"]}

    # financial impact for this order at predicted KPIs
    margin = fin.COST_PARAMS["revenue_per_unit"] - fin.COST_PARAMS["variable_cost_per_unit"]
    good_units = order_qty * preds["OEE"]
    realised = good_units * margin
    ideal = order_qty * margin
    lost = ideal - realised

    return jsonify({
        "predictions": {k: round(v, 4) for k, v in preds.items()},
        "financials": {
            "ideal_contribution": round(ideal, 2),
            "realised_contribution": round(realised, 2),
            "contribution_lost": round(lost, 2),
            "loss_pct": round(100 * lost / ideal, 1) if ideal else 0.0,
        },
    })


if __name__ == "__main__":
    _load_models()
    print("Models loaded:", list(MODELS.keys()))
    print("Open http://localhost:8000")
    app.run(host="0.0.0.0", port=8000, debug=False)
