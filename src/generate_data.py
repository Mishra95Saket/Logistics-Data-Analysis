from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import date_range_days, ensure_dir, save_csv, sigmoid, weighted_choice, clip


@dataclass
class CarrierProfile:
    carrier_id: str
    base_cost_per_mile: float
    reliability: float  # higher = fewer delays
    expedited_multiplier: float


def _make_hubs(rng: np.random.Generator, n_hubs: int) -> pd.DataFrame:
    # Create hubs with pseudo geo coords (not real cities) for distance simulation
    hub_ids = [f"HUB_{i:02d}" for i in range(1, n_hubs + 1)]
    lats = rng.uniform(29.0, 46.0, size=n_hubs)      # roughly US-ish lat range
    lons = rng.uniform(-118.0, -74.0, size=n_hubs)   # roughly US-ish lon range
    congestion = rng.uniform(0.7, 1.3, size=n_hubs)  # multiplier
    df = pd.DataFrame({"hub_id": hub_ids, "hub_lat": lats, "hub_lon": lons, "hub_congestion_factor": congestion})
    return df


def _haversine_miles(lat1, lon1, lat2, lon2) -> float:
    # Approx haversine (miles)
    r = 3958.8
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return float(r * c)


def _make_carriers(rng: np.random.Generator, n_carriers: int) -> list[CarrierProfile]:
    profiles = []
    for i in range(1, n_carriers + 1):
        carrier_id = f"CAR_{i:02d}"
        base_cost = rng.uniform(1.7, 3.1)                  # $/mile
        reliability = rng.uniform(0.65, 0.92)              # 0-1
        expedited_mult = rng.uniform(1.15, 1.50)
        profiles.append(CarrierProfile(carrier_id, base_cost, reliability, expedited_mult))
    # Make one “cheap but risky” and one “premium reliable”
    if profiles:
        profiles[0].base_cost_per_mile *= 0.85
        profiles[0].reliability *= 0.88
        profiles[-1].base_cost_per_mile *= 1.20
        profiles[-1].reliability = min(0.97, profiles[-1].reliability * 1.10)
    return profiles


def _make_customers(rng: np.random.Generator, n_customers: int = 1200) -> pd.DataFrame:
    tiers = ["SMB", "MidMarket", "Enterprise"]
    tier_weights = [0.55, 0.30, 0.15]
    customer_ids = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]
    customer_tiers = weighted_choice(rng, tiers, tier_weights, n_customers)
    df = pd.DataFrame({"customer_id": customer_ids, "customer_tier": customer_tiers})
    return df


def _seasonality_factor(dt: pd.Timestamp) -> float:
    # Simple peak season bump (Nov/Dec) and slight summer bump
    if dt.month in (11, 12):
        return 1.18
    if dt.month in (6, 7, 8):
        return 1.06
    return 1.0


def generate_all_raw(cfg: dict, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)

    raw_dir = Path(cfg["paths"]["raw_dir"])
    ensure_dir(raw_dir)

    dg = cfg["data_generation"]
    n_shipments = int(dg["n_shipments"])
    start_date = dg["start_date"]
    end_date = dg["end_date"]
    n_hubs = int(dg["n_hubs"])
    n_carriers = int(dg["n_carriers"])
    weather_p = float(dg["weather_shock_probability"])

    hubs = _make_hubs(rng, n_hubs)
    customers = _make_customers(rng, n_customers=max(800, min(2000, n_shipments // 25)))
    carriers_profiles = _make_carriers(rng, n_carriers)
    carriers = pd.DataFrame([c.__dict__ for c in carriers_profiles])

    # Weather shock days (systemic delays)
    days = date_range_days(start_date, end_date)
    shock_days = set(days[rng.random(len(days)) < weather_p].date)
    weather_events = pd.DataFrame(
        [{"event_date": pd.Timestamp(d), "event_type": "WEATHER_SHOCK", "severity": float(rng.uniform(0.8, 1.6))}
         for d in sorted(shock_days)]
    )

    # Generate shipments
    ship_dates = days[rng.integers(0, len(days), size=n_shipments)]
    ship_dow = ship_dates.dayofweek  # 0=Mon
    service_levels = ["Standard", "Expedited"]
    service = rng.choice(service_levels, size=n_shipments, p=[0.78, 0.22])

    # Origin/destination hubs
    origin_idx = rng.integers(0, n_hubs, size=n_shipments)
    dest_idx = rng.integers(0, n_hubs, size=n_shipments)
    # avoid same hub too often
    same = origin_idx == dest_idx
    dest_idx[same] = (dest_idx[same] + rng.integers(1, n_hubs, size=same.sum())) % n_hubs

    origin = hubs.loc[origin_idx].reset_index(drop=True)
    dest = hubs.loc[dest_idx].reset_index(drop=True)

    # Distance from hub coords + noise
    dist = []
    for i in range(n_shipments):
        miles = _haversine_miles(origin.loc[i, "hub_lat"], origin.loc[i, "hub_lon"], dest.loc[i, "hub_lat"], dest.loc[i, "hub_lon"])
        miles *= rng.uniform(0.95, 1.12)
        dist.append(max(25.0, miles))
    distance_miles = np.array(dist)

    # Carrier assignment: mix with lane/service preferences
    carrier_ids = [c.carrier_id for c in carriers_profiles]
    carrier_weights = np.linspace(1.2, 0.8, num=len(carrier_ids))
    carrier_weights = carrier_weights / carrier_weights.sum()
    carrier = rng.choice(carrier_ids, size=n_shipments, p=carrier_weights)

    # Transit time baseline
    # Standard: ~ 450 miles/day, Expedited: ~ 650 miles/day
    speed = np.where(service == "Standard", rng.normal(450, 70, n_shipments), rng.normal(650, 90, n_shipments))
    speed = np.clip(speed, 250, 900)
    base_transit_days = distance_miles / speed
    base_transit_days = np.maximum(0.6, base_transit_days)

    # Hub congestion and seasonality increases delays
    congestion = origin["hub_congestion_factor"].to_numpy() * dest["hub_congestion_factor"].to_numpy()
    season_factor = np.array([_seasonality_factor(d) for d in ship_dates])
    weekday_factor = np.where(ship_dow >= 5, 1.08, 1.00)  # weekend pickup slightly worse

    # Carrier reliability affects delay probability
    carrier_rel = carriers.set_index("carrier_id").loc[carrier, "reliability"].to_numpy()

    # Weather shock multiplier
    weather_mult = np.array([1.0 + (0.30 * rng.uniform(0.8, 1.6)) if d.date() in shock_days else 1.0 for d in ship_dates])

    # Probability of being late (logit-ish)
    # Larger distance + higher congestion + peak season + lower reliability => higher late probability
    late_logit = (
        -1.4
        + 0.0009 * (distance_miles - 400)
        + 0.55 * (congestion - 1.0)
        + 0.35 * (season_factor - 1.0)
        + 0.20 * (weekday_factor - 1.0)
        + 0.65 * (1.0 - carrier_rel)
        + 0.35 * (weather_mult - 1.0)
        - 0.30 * (service == "Expedited")
    )
    late_prob = np.array([sigmoid(x) for x in late_logit])
    is_late = rng.random(n_shipments) < late_prob

    # SLA days: Standard depends on distance buckets, Expedited tighter
    sla_days = np.where(
        service == "Expedited",
        np.where(distance_miles <= 500, 2.0, np.where(distance_miles <= 1000, 3.0, 4.0)),
        np.where(distance_miles <= 250, 2.0, np.where(distance_miles <= 700, 3.0, np.where(distance_miles <= 1400, 4.0, 5.0))),
    ).astype(float)

    # Actual transit days
    delay_days = np.where(is_late, rng.gamma(shape=2.0, scale=0.9, size=n_shipments), rng.gamma(shape=1.2, scale=0.25, size=n_shipments))
    delay_days *= (0.65 + 0.55 * (congestion - 0.7))  # congestion amplifies delays
    delay_days *= weather_mult
    delay_days *= np.where(service == "Expedited", 0.78, 1.0)
    actual_transit_days = base_transit_days * season_factor * weekday_factor + delay_days
    actual_transit_days = np.clip(actual_transit_days, 0.5, 14.0)

    delivered_date = ship_dates + pd.to_timedelta(actual_transit_days, unit="D")
    promised_date = ship_dates + pd.to_timedelta(sla_days, unit="D")
    on_time = delivered_date <= promised_date

    # Weights & packages
    weight_lbs = rng.lognormal(mean=3.4, sigma=0.55, size=n_shipments)  # skewed
    weight_lbs = np.clip(weight_lbs, 5, 1800)
    packages = np.maximum(1, (weight_lbs / rng.uniform(30, 70, n_shipments)).astype(int))

    # Cost model
    base_cost = carriers.set_index("carrier_id").loc[carrier, "base_cost_per_mile"].to_numpy()
    expedited_mult = carriers.set_index("carrier_id").loc[carrier, "expedited_multiplier"].to_numpy()
    fuel_surcharge = rng.normal(0.18, 0.04, n_shipments)  # proportion
    accessorial = rng.gamma(shape=1.6, scale=12.0, size=n_shipments)  # $
    accessorial += np.where(is_late, rng.gamma(1.2, 9.0, n_shipments), 0.0)  # late tends to correlate with extra handling
    service_mult = np.where(service == "Expedited", expedited_mult, 1.0)

    linehaul = distance_miles * base_cost * service_mult
    total_cost = linehaul * (1.0 + np.clip(fuel_surcharge, 0.05, 0.35)) + accessorial
    total_cost *= np.where(customers["customer_tier"].sample(n_shipments, replace=True, random_state=seed).to_numpy() == "Enterprise", 0.98, 1.0)

    # Assemble shipments table
    shipment_ids = [f"SHP_{i:07d}" for i in range(1, n_shipments + 1)]
    customer_sample = customers.sample(n_shipments, replace=True, random_state=seed).reset_index(drop=True)

    shipments = pd.DataFrame({
        "shipment_id": shipment_ids,
        "customer_id": customer_sample["customer_id"],
        "customer_tier": customer_sample["customer_tier"],
        "ship_date": ship_dates,
        "origin_hub": origin["hub_id"],
        "dest_hub": dest["hub_id"],
        "carrier_id": carrier,
        "service_level": service,
        "distance_miles": distance_miles.round(1),
        "weight_lbs": weight_lbs.round(1),
        "packages": packages,
        "promised_date": promised_date,
        "delivered_date": delivered_date,
        "sla_days": sla_days.round(1),
        "actual_transit_days": actual_transit_days.round(2),
        "on_time": on_time.astype(int),
        "total_cost_usd": total_cost.round(2),
        "had_weather_shock": [int(d.date() in shock_days) for d in ship_dates],
        "origin_congestion_factor": origin["hub_congestion_factor"].round(3),
        "dest_congestion_factor": dest["hub_congestion_factor"].round(3),
    })

    # Add lanes table (origin->dest)
    shipments["lane_id"] = shipments["origin_hub"] + "->" + shipments["dest_hub"]

    lanes = shipments[["lane_id", "origin_hub", "dest_hub"]].drop_duplicates().reset_index(drop=True)

    # Save
    save_csv(hubs, raw_dir / "hubs.csv")
    save_csv(customers, raw_dir / "customers.csv")
    save_csv(carriers, raw_dir / "carriers.csv")
    save_csv(lanes, raw_dir / "lanes.csv")
    save_csv(shipments, raw_dir / "shipments.csv")
    save_csv(weather_events, raw_dir / "weather_events.csv")
