"""
financials.py
------------------------------------------------------------------
The financial-engineering layer. This is the contribution that ties the
OEE/ML work to the subject "Elements of Financial Engineering:
Machine Learning for Production Efficiency and Financial Performance
Analysis".

Core idea: every OEE loss is a cash loss. We monetise the three OEE
buckets (availability, performance, quality) and the changeover time,
then expose metrics a financial analyst cares about:

  - Loss bridge (waterfall): where money is lost vs. the OEE=1 ideal
  - Cost of poor OEE per order and aggregated
  - Marginal value of a +1pp OEE improvement
  - Simple NPV of an efficiency-improvement project

All money figures are illustrative and parameterised in COST_PARAMS so a
reviewer can swap in real plant economics.
------------------------------------------------------------------
"""

import numpy as np
import pandas as pd

MS_PER_HOUR = 3600 * 1000

# --- Editable plant economics -------------------------------------------
COST_PARAMS = {
    "revenue_per_unit": 0.85,        # selling price per packaged unit (currency)
    "variable_cost_per_unit": 0.35,  # material + direct variable cost per unit
    "machine_cost_per_hour": 240.0,  # fully-loaded line cost (labour+overhead+depr)
    "scrap_cost_per_unit": 0.40,     # cost of a rejected unit (material + disposal)
    "discount_rate": 0.10,           # annual discount rate for NPV
}

# contribution margin per good unit
def _margin():
    return COST_PARAMS["revenue_per_unit"] - COST_PARAMS["variable_cost_per_unit"]


def enrich_financials(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-order financial impact columns derived from OEE accounting."""
    df = df.copy()
    p = COST_PARAMS
    margin = _margin()

    pbt_h = df["PBT"] / MS_PER_HOUR          # planned busy time (hours)
    dt_h = df["DT"] / MS_PER_HOUR            # downtime (hours)
    change_h = df["Auftragswechsel"] / MS_PER_HOUR

    # --- Availability loss cost: lost capacity priced at machine rate -----
    # downtime + changeover hours that could have produced sellable units
    df["cost_availability_loss"] = (dt_h + change_h) * p["machine_cost_per_hour"]

    # --- Performance loss cost: speed loss -> foregone margin -------------
    # ideal units that *could* have run in operating time minus actual
    # approximate ideal from actual / PERF
    ideal_units = df["total_count"] / df["PERF"].clip(lower=0.01)
    perf_lost_units = (ideal_units - df["total_count"]).clip(lower=0)
    df["cost_performance_loss"] = perf_lost_units * margin

    # --- Quality loss cost: scrap + foregone margin ----------------------
    reject_units = (df["total_count"] - df["good_count"]).clip(lower=0)
    df["cost_quality_loss"] = reject_units * (p["scrap_cost_per_unit"] + margin)

    # --- Total cost of poor OEE per order --------------------------------
    df["cost_oee_loss_total"] = (
        df["cost_availability_loss"]
        + df["cost_performance_loss"]
        + df["cost_quality_loss"]
    )

    # --- Realised contribution from good units ---------------------------
    df["contribution_realised"] = df["good_count"] * margin

    # --- Theoretical max contribution at OEE = 1 -------------------------
    df["contribution_ideal"] = df["contribution_realised"] + (
        df["cost_performance_loss"] + df["cost_quality_loss"]
    )

    return df


def loss_bridge(df: pd.DataFrame) -> dict:
    """Aggregate waterfall from ideal contribution down to realised."""
    return {
        "ideal_contribution": float(df["contribution_ideal"].sum()),
        "availability_loss": float(df["cost_availability_loss"].sum()),
        "performance_loss": float(df["cost_performance_loss"].sum()),
        "quality_loss": float(df["cost_quality_loss"].sum()),
        "realised_contribution": float(df["contribution_realised"].sum()),
        "total_oee_loss": float(df["cost_oee_loss_total"].sum()),
    }


def marginal_value_of_oee(df: pd.DataFrame, pp: float = 0.01) -> float:
    """
    Estimated annualised financial value of improving average OEE by `pp`
    (e.g. 0.01 = +1 percentage point), holding volume constant.
    """
    margin = _margin()
    # good units scale ~ linearly with OEE for a fixed planned time & volume
    total_good = df["good_count"].sum()
    avg_oee = (df["OEE"] * df["good_count"]).sum() / max(total_good, 1)
    if avg_oee <= 0:
        return 0.0
    uplift_units = total_good * (pp / avg_oee)
    return float(uplift_units * margin)


def project_npv(annual_benefit: float, capex: float, years: int = 5) -> dict:
    """Simple NPV / payback for an efficiency-improvement investment."""
    r = COST_PARAMS["discount_rate"]
    cashflows = [-capex] + [annual_benefit] * years
    npv = sum(cf / (1 + r) ** t for t, cf in enumerate(cashflows))
    payback = capex / annual_benefit if annual_benefit > 0 else float("inf")
    irr_proxy = annual_benefit / capex if capex > 0 else float("inf")
    return {
        "npv": float(npv),
        "payback_years": float(payback),
        "simple_roi": float(irr_proxy),
        "discount_rate": r,
        "horizon_years": years,
    }


if __name__ == "__main__":
    df = pd.read_parquet("data/oee_features.parquet")
    df = enrich_financials(df)
    bridge = loss_bridge(df)
    print("\n=== OEE Loss Bridge (aggregate) ===")
    for k, v in bridge.items():
        print(f"  {k:>22}: {v:14,.0f}")
    mv = marginal_value_of_oee(df, 0.01)
    print(f"\nValue of +1pp average OEE: {mv:,.0f}")
    npv = project_npv(annual_benefit=mv, capex=mv * 1.5)
    print("Illustrative project NPV:", {k: round(v, 2) for k, v in npv.items()})
