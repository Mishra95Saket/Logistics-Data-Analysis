from __future__ import annotations

from pathlib import Path

import pandas as pd
from rich import print

REQUIRED_FILES = ["hubs.csv", "customers.csv", "carriers.csv", "lanes.csv", "shipments.csv", "weather_events.csv"]

REQUIRED_SHIPMENTS_COLS = {
    "shipment_id", "customer_id", "ship_date", "origin_hub", "dest_hub", "carrier_id",
    "service_level", "distance_miles", "promised_date", "delivered_date",
    "on_time", "total_cost_usd", "actual_transit_days", "sla_days"
}


def run_validation(cfg: dict) -> None:
    raw_dir = Path(cfg["paths"]["raw_dir"])

    missing = [f for f in REQUIRED_FILES if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw files: {missing}")

    shipments = pd.read_csv(raw_dir / "shipments.csv", parse_dates=["ship_date", "promised_date", "delivered_date"])

    missing_cols = REQUIRED_SHIPMENTS_COLS - set(shipments.columns)
    if missing_cols:
        raise ValueError(f"shipments.csv missing columns: {sorted(missing_cols)}")

    # Sanity rules
    if (shipments["distance_miles"] <= 0).any():
        raise ValueError("Found non-positive distance_miles")

    if (shipments["total_cost_usd"] <= 0).any():
        raise ValueError("Found non-positive total_cost_usd")

    if (shipments["delivered_date"] < shipments["ship_date"]).any():
        raise ValueError("Found delivered_date earlier than ship_date")

    if not set(shipments["service_level"].unique()).issubset({"Standard", "Expedited"}):
        raise ValueError("Unexpected service_level values")

    # Basic uniqueness
    if shipments["shipment_id"].duplicated().any():
        raise ValueError("Duplicate shipment_id found")

    print("[green]Validation passed:[/green] schema + sanity checks OK")
