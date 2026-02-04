from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ensure_dir, save_csv


def run_business_question_outputs(cfg: dict) -> None:
    processed_dir = Path(cfg["paths"]["processed_dir"])
    tables_dir = Path(cfg["paths"]["reports_tables_dir"])
    ensure_dir(tables_dir)

    df = pd.read_parquet(processed_dir / "shipments_curated.parquet")

    # Q1) Worst pockets by lane+carrier+service
    lane_perf = df.groupby(["lane_id", "carrier_id", "service_level"]).agg(
        shipments=("shipment_id", "count"),
        on_time_rate=("on_time", "mean"),
        late_rate=("late", "mean"),
        avg_days_late=("days_late", "mean"),
        avg_cost=("total_cost_usd", "mean"),
        avg_cost_per_mile=("cost_per_mile", "mean"),
    ).reset_index()

    # Filter to meaningful volume
    lane_perf = lane_perf[lane_perf["shipments"] >= 120].copy()
    lane_perf["late_rate"] = lane_perf["late_rate"].astype(float)

    # Rank worst by late rate and volume
    lane_perf["risk_score"] = lane_perf["late_rate"] * np.log1p(lane_perf["shipments"])
    lane_perf = lane_perf.sort_values(["risk_score", "shipments"], ascending=False)

    save_csv(lane_perf, tables_dir / "lane_performance.csv")

    # Q2) Delay drivers: simple correlations on numeric fields
    numeric_cols = [
        "distance_miles",
        "weight_lbs",
        "packages",
        "origin_congestion_factor",
        "dest_congestion_factor",
        "had_weather_shock",
        "ship_month",
        "ship_weekday",
        "cost_per_mile",
        "late",
        "days_late",
    ]
    corr = df[numeric_cols].corr(numeric_only=True)["late"].sort_values(ascending=False).reset_index()
    corr.columns = ["feature", "corr_with_late"]
    save_csv(corr, tables_dir / "delay_driver_correlations.csv")

    # Q3) Carrier scorecard: combine cost + performance
    carrier = df.groupby("carrier_id").agg(
        shipments=("shipment_id", "count"),
        on_time_rate=("on_time", "mean"),
        avg_days_late_when_late=("days_late", lambda s: float(s[s > 0].mean()) if (s > 0).any() else 0.0),
        avg_cost=("total_cost_usd", "mean"),
        avg_cost_per_mile=("cost_per_mile", "mean"),
    ).reset_index()

    # Composite score: reward on-time, penalize cost & lateness
    # (This is a business-friendly ranking example; can be replaced by stakeholder-weighted scoring.)
    carrier["score"] = (
        0.60 * carrier["on_time_rate"]
        - 0.20 * (carrier["avg_cost_per_mile"] / carrier["avg_cost_per_mile"].median())
        - 0.20 * (carrier["avg_days_late_when_late"] / max(0.1, carrier["avg_days_late_when_late"].median()))
    )
    carrier = carrier.sort_values("score", ascending=False)
    save_csv(carrier, tables_dir / "carrier_scorecard.csv")
