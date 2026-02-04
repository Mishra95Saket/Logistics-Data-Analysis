from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import save_parquet, ensure_dir, add_distance_bucket


def run_etl(cfg: dict) -> None:
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    ensure_dir(processed_dir)

    shipments = pd.read_csv(raw_dir / "shipments.csv", parse_dates=["ship_date", "promised_date", "delivered_date"])
    carriers = pd.read_csv(raw_dir / "carriers.csv")
    hubs = pd.read_csv(raw_dir / "hubs.csv")

    # Clean types
    shipments["on_time"] = shipments["on_time"].astype(int)
    shipments["late"] = (1 - shipments["on_time"]).astype(int)

    # Derive time features
    shipments["ship_month"] = shipments["ship_date"].dt.month
    shipments["ship_weekday"] = shipments["ship_date"].dt.dayofweek
    shipments["ship_week"] = shipments["ship_date"].dt.isocalendar().week.astype(int)

    # Delay metrics
    shipments["days_late"] = (shipments["delivered_date"] - shipments["promised_date"]).dt.total_seconds() / (3600 * 24)
    shipments["days_late"] = shipments["days_late"].clip(lower=0.0)

    # Unit economics
    shipments["cost_per_mile"] = shipments["total_cost_usd"] / shipments["distance_miles"]
    shipments["cost_per_lb"] = shipments["total_cost_usd"] / shipments["weight_lbs"].clip(lower=1.0)

    # Merge carrier/hub metadata (optional, but realistic)
    shipments = shipments.merge(carriers, on="carrier_id", how="left", suffixes=("", "_carrier"))
    shipments = shipments.merge(hubs.add_prefix("origin_"), left_on="origin_hub", right_on="origin_hub_id", how="left")
    shipments = shipments.merge(hubs.add_prefix("dest_"), left_on="dest_hub", right_on="dest_hub_id", how="left")

    shipments = add_distance_bucket(shipments, col="distance_miles")

    # Feature table for modeling
    feature_cols = [
        "shipment_id",
        "carrier_id",
        "service_level",
        "distance_miles",
        "weight_lbs",
        "packages",
        "origin_congestion_factor",
        "dest_congestion_factor",
        "had_weather_shock",
        "ship_month",
        "ship_weekday",
        "late",
    ]
    model_features = shipments[feature_cols].copy()

    save_parquet(shipments, processed_dir / "shipments_curated.parquet")
    save_parquet(model_features, processed_dir / "model_features.parquet")
