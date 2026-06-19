"""
features.py
------------------------------------------------------------------
Feature engineering that recreates the spirit of the original
ML_Feature_Creator: changeover-category percentile features and
per-product historic average times. Operates on the synthetic dataset.
------------------------------------------------------------------
"""

import numpy as np
import pandas as pd

CHANGE_FIELDS = ["Auftragswechsel", "Primaer", "Sekundaer"]
MS_PER_HOUR = 3600 * 1000


def build_features(df: pd.DataFrame, threshold_h: float = 8.0) -> pd.DataFrame:
    df = df.copy()

    # drop rows with no previous product (first run on each line)
    df = df[df["Previous_ProductCode"].astype(str).str.strip() != ""].copy()

    # unique changeover identifier (as in the original)
    df["ProductChange"] = df["Previous_ProductCode"] + "-" + df["ProductCode"]

    # convert changeover times from ms to hours
    for f in CHANGE_FIELDS:
        df[f + "_h"] = df[f] / MS_PER_HOUR

    # ---- Percentile features per changeover category --------------------
    perc_frames = []
    for f in CHANGE_FIELDS:
        fh = f + "_h"
        tmp = df[["ProductChange", fh]].copy()
        tmp.loc[tmp[fh] > threshold_h, fh] = threshold_h
        p = (
            tmp.groupby("ProductChange")[fh]
            .quantile([0.0, 0.10, 0.25])
            .unstack()
        )
        p.columns = [f"0th_Percentile_{f}", f"10th_Percentile_{f}", f"25th_Percentile_{f}"]
        perc_frames.append(p)
    perc = pd.concat(perc_frames, axis=1).reset_index()

    # ---- Historic average changeover times per product -----------------
    hist = (
        df.groupby("ProductCode")[[f + "_h" for f in CHANGE_FIELDS]]
        .mean()
        .reset_index()
    )
    hist.columns = ["ProductCode"] + [f"Historic_Avg_{f}" for f in CHANGE_FIELDS]

    # ---- Merge back -----------------------------------------------------
    out = df.merge(perc, on="ProductChange", how="left")
    out = out.merge(hist, on="ProductCode", how="left")

    return out


if __name__ == "__main__":
    df = pd.read_parquet("data/oee_dataset.parquet")
    feat = build_features(df)
    feat.to_parquet("data/oee_features.parquet", index=False)
    print(f"Features built: {feat.shape[0]:,} rows x {feat.shape[1]} cols")
    new_cols = [c for c in feat.columns if "Percentile" in c or "Historic" in c]
    print("New feature columns:", new_cols)
