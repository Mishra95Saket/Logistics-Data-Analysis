from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .utils import ensure_dir, save_csv, add_distance_bucket


def run_kpi_outputs(cfg: dict) -> None:
    processed_dir = Path(cfg["paths"]["processed_dir"])
    tables_dir = Path(cfg["paths"]["reports_tables_dir"])
    figs_dir = Path(cfg["paths"]["reports_figures_dir"])
    ensure_dir(tables_dir)
    ensure_dir(figs_dir)

    df = pd.read_parquet(processed_dir / "shipments_curated.parquet")
    df = add_distance_bucket(df)

    # KPI summary
    kpi = {
        "shipments": len(df),
        "on_time_rate": float(df["on_time"].mean()),
        "avg_cost_usd": float(df["total_cost_usd"].mean()),
        "avg_cost_per_mile": float(df["cost_per_mile"].mean()),
        "avg_days_late_when_late": float(df.loc[df["late"] == 1, "days_late"].mean() if (df["late"] == 1).any() else 0.0),
    }
    kpi_df = pd.DataFrame([kpi])
    save_csv(kpi_df, tables_dir / "kpi_summary.csv")

    # On-time by carrier chart
    by_carrier = df.groupby("carrier_id").agg(
        shipments=("shipment_id", "count"),
        on_time_rate=("on_time", "mean"),
        avg_cost=("total_cost_usd", "mean"),
        avg_cost_per_mile=("cost_per_mile", "mean"),
    ).reset_index().sort_values("on_time_rate")

    save_csv(by_carrier, tables_dir / "on_time_by_carrier.csv")

    plt.figure()
    plt.bar(by_carrier["carrier_id"], by_carrier["on_time_rate"])
    plt.title("On-time Rate by Carrier")
    plt.xlabel("Carrier")
    plt.ylabel("On-time Rate")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(figs_dir / "on_time_by_carrier.png", dpi=160)
    plt.close()

    # Late rate by distance bucket
    by_dist = df.groupby("distance_bucket").agg(
        shipments=("shipment_id", "count"),
        late_rate=("late", "mean"),
        avg_cost=("total_cost_usd", "mean"),
    ).reset_index()

    save_csv(by_dist, tables_dir / "late_rate_by_distance_bucket.csv")

    plt.figure()
    plt.bar(by_dist["distance_bucket"].astype(str), by_dist["late_rate"])
    plt.title("Late Rate by Distance Bucket")
    plt.xlabel("Distance Bucket (miles)")
    plt.ylabel("Late Rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(figs_dir / "late_rate_by_distance_bucket.png", dpi=160)
    plt.close()

    # Cost vs on-time scatter by carrier
    plt.figure()
    plt.scatter(by_carrier["avg_cost_per_mile"], by_carrier["on_time_rate"])
    for _, r in by_carrier.iterrows():
        plt.annotate(r["carrier_id"], (r["avg_cost_per_mile"], r["on_time_rate"]))
    plt.title("Cost vs On-time (Carrier)")
    plt.xlabel("Avg Cost per Mile ($)")
    plt.ylabel("On-time Rate")
    plt.tight_layout()
    plt.savefig(figs_dir / "cost_vs_ontime_scatter.png", dpi=160)
    plt.close()
