"""
generate_data.py
------------------------------------------------------------------
Synthesises a realistic manufacturing OEE dataset that mirrors the
schema expected by the original ML_Prediction_OEE thesis pipeline
(Dr. Pfleger Arzneimittel / FASTEC + Formate + Ruestmatrix sources).

The original project relied on proprietary data pulled from an Azure ML
datastore, which is not distributed with the repo -- hence the "dataset
problem". This module replaces that missing data with a defensible
synthetic generator so the whole pipeline runs end-to-end offline.

OEE accounting follows the standard definition:
    OEE  = Availability x Performance x Quality
    AVAIL = Run Time / Planned Production Time
    PERF  = (Ideal Cycle Time x Total Count) / Run Time
    QUAL  = Good Count / Total Count

We add a financial layer (see financials.py) translating every OEE loss
into monetary impact, which is what the "Elements of Financial
Engineering" subject cares about.
------------------------------------------------------------------
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG = np.random.default_rng(42)

# --- Plant configuration -------------------------------------------------
N_RECORDS      = 6000          # production orders
N_PRODUCTS     = 40            # distinct SKUs (pharma tube / blister products)
N_LINES        = 6            # packaging lines
SHIFT_HOURS    = 8.0
START_DATE     = datetime(2023, 1, 1)

LINE_CODES   = [f"LINE_{i:02d}" for i in range(1, N_LINES + 1)]
PRODUCT_CODES = [f"P{1000 + i}" for i in range(N_PRODUCTS)]
PRODUCT_GROUPS = ["Cream", "Ointment", "Gel", "Solution", "Tablet"]
ACTIVE_SUBSTANCE = ["WS_A", "WS_B", "WS_C", "WS_D", "WS_E", "Unbekannt"]


def _product_master():
    """Static physical attributes per product (drives changeover difficulty)."""
    rows = []
    for pc in PRODUCT_CODES:
        rows.append({
            "ProductCode": pc,
            "ProductGroupCode": RNG.choice(PRODUCT_GROUPS),
            "ProductDescription": f"Product {pc}",
            "FS_Breite": round(RNG.uniform(30, 120), 1),     # folding-box width
            "FS_Laenge": round(RNG.uniform(50, 200), 1),     # folding-box length
            "FS_Tiefe": round(RNG.uniform(10, 60), 1),       # folding-box depth
            "PBL_Breite": round(RNG.uniform(20, 90), 1),     # leaflet width
            "PBL_Laenge": round(RNG.uniform(40, 160), 1),    # leaflet length
            "Tuben_Durchmesser": round(RNG.uniform(10, 40), 1),  # tube diameter
            "Tuben_Laenge": round(RNG.uniform(60, 160), 1),      # tube length
            "CALC_WIRKSTOFF": RNG.choice(ACTIVE_SUBSTANCE),      # active substance
            "CALC_ALUFOLIE": RNG.choice(["Ja", "Nein"]),         # aluminium foil
            "CALC_PACKGROESSE": int(RNG.choice([10, 20, 30, 50, 100])),  # pack size
            # ideal cycle rate (units/hour) -- intrinsic line speed for the SKU
            "ideal_rate_uph": RNG.uniform(2500, 9000),
        })
    return pd.DataFrame(rows)


def generate(n_records: int = N_RECORDS) -> pd.DataFrame:
    pm = _product_master().set_index("ProductCode")

    records = []
    # track the previous product per line to build changeover features
    prev_product_per_line = {lc: "" for lc in LINE_CODES}
    clock = {lc: START_DATE for lc in LINE_CODES}

    for _ in range(n_records):
        line = RNG.choice(LINE_CODES)
        product = RNG.choice(PRODUCT_CODES)
        prod = pm.loc[product]
        prev_product = prev_product_per_line[line]

        order_qty = int(RNG.uniform(2000, 60000))

        # ---- Planned production time (ms) -------------------------------
        planned_production_time = SHIFT_HOURS * 3600 * 1000  # PBT in ms

        # ---- Changeover (Ruestmatrix) -----------------------------------
        # harder changeover when physical attributes differ a lot
        if prev_product and prev_product in pm.index:
            pprev = pm.loc[prev_product]
            dissim = (
                abs(prod.FS_Breite - pprev.FS_Breite) / 120
                + abs(prod.Tuben_Durchmesser - pprev.Tuben_Durchmesser) / 40
                + (prod.CALC_WIRKSTOFF != pprev.CALC_WIRKSTOFF) * 1.0
                + (prod.ProductGroupCode != pprev.ProductGroupCode) * 0.8
            )
        else:
            dissim = 1.5
        # changeover split into total / primary / secondary (ms)
        base_change_h = 0.3 + dissim * RNG.uniform(0.4, 1.1)
        auftragswechsel = base_change_h * 3600 * 1000               # total changeover
        primaer = auftragswechsel * RNG.uniform(0.45, 0.7)          # primary setup
        sekundaer = auftragswechsel - primaer                       # secondary setup

        # ---- Down time & losses -----------------------------------------
        # unplanned downtime grows with changeover difficulty + random faults
        downtime_h = max(0.0, RNG.normal(0.6 + dissim * 0.25, 0.4))
        downtime_ms = downtime_h * 3600 * 1000                       # DT

        operating_time_ms = planned_production_time - downtime_ms - auftragswechsel
        operating_time_ms = max(operating_time_ms, 0.15 * planned_production_time)

        # ---- Availability -----------------------------------------------
        avail = operating_time_ms / planned_production_time
        avail = float(np.clip(avail, 0.30, 0.99))

        # ---- Performance -------------------------------------------------
        # achieved rate vs ideal rate; degraded by minor stops / speed loss
        speed_loss = np.clip(RNG.normal(0.12, 0.06), 0.0, 0.45)
        perf = float(np.clip(1.0 - speed_loss - dissim * 0.01, 0.40, 0.99))

        # ---- Quality -----------------------------------------------------
        # reject rate driven by active-substance changeover & random scrap
        reject_rate = np.clip(
            RNG.normal(0.02 + (prod.CALC_WIRKSTOFF == "Unbekannt") * 0.02, 0.015),
            0.001, 0.20,
        )
        qual = float(1.0 - reject_rate)

        oee = avail * perf * qual

        # ---- Derived counts ---------------------------------------------
        run_time_h = operating_time_ms / 3600 / 1000
        total_count = int(prod.ideal_rate_uph * run_time_h * perf)
        good_count = int(total_count * qual)

        start = clock[line]
        clock[line] = start + timedelta(hours=SHIFT_HOURS)

        records.append({
            "OrderDate": start,
            "Code": line,                          # production line code
            "ProductCode": product,
            "Previous_ProductCode": prev_product,
            "ProductGroupCode": prod.ProductGroupCode,
            "OrderQuantity": order_qty,
            # physical product attributes (German column names kept for fidelity)
            "FS_Breite": prod.FS_Breite,
            "FS_Laenge": prod.FS_Laenge,
            "FS_Tiefe": prod.FS_Tiefe,
            "PBL_Breite": prod.PBL_Breite,
            "PBL_Laenge": prod.PBL_Laenge,
            "Tuben_Durchmesser": prod.Tuben_Durchmesser,
            "Tuben_Laenge": prod.Tuben_Laenge,
            "CALC_WIRKSTOFF": prod.CALC_WIRKSTOFF,
            "CALC_ALUFOLIE": prod.CALC_ALUFOLIE,
            "CALC_PACKGROESSE": prod.CALC_PACKGROESSE,
            # changeover times (ms) -- as in the original Ruestmatrix integration
            "Auftragswechsel": auftragswechsel,
            "Primaer": primaer,
            "Sekundaer": sekundaer,
            # time accounting (ms)
            "PBT": planned_production_time,        # planned busy time
            "DT": downtime_ms,                     # downtime
            "APT": operating_time_ms,              # actual production time
            "OT": operating_time_ms,               # operating time
            "total_count": total_count,
            "good_count": good_count,
            # ---- KPI targets (0..1) -------------------------------------
            "AVAIL": round(avail, 4),
            "PERF": round(perf, 4),
            "QUAL": round(qual, 4),
            "OEE": round(oee, 4),
        })

        prev_product_per_line[line] = product

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = generate()
    df.to_parquet("data/oee_dataset.parquet", index=False)
    df.to_csv("data/oee_dataset.csv", index=False)
    print(f"Generated {len(df):,} records -> data/oee_dataset.parquet")
    print(df[["OEE", "AVAIL", "PERF", "QUAL"]].describe().round(3))
