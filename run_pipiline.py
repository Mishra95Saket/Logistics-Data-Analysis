import argparse
from pathlib import Path

import yaml
from rich import print

from src.generate_data import generate_all_raw
from src.validate_data import run_validation
from src.etl import run_etl
from src.analysis_kpis import run_kpi_outputs
from src.analysis_business_questions import run_business_question_outputs
from src.model_delay_risk import run_delay_risk_model


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(cfg: dict) -> None:
    for p in [
        cfg["paths"]["raw_dir"],
        cfg["paths"]["processed_dir"],
        cfg["paths"]["reports_tables_dir"],
        cfg["paths"]["reports_figures_dir"],
    ]:
        Path(p).mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end logistics analytics pipeline")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_shipments", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    if args.n_shipments is not None:
        cfg["data_generation"]["n_shipments"] = args.n_shipments

    print("[bold cyan]1) Generating raw synthetic data...[/bold cyan]")
    generate_all_raw(cfg, seed=args.seed)

    print("[bold cyan]2) Validating raw data...[/bold cyan]")
    run_validation(cfg)

    print("[bold cyan]3) ETL + feature engineering...[/bold cyan]")
    run_etl(cfg)

    print("[bold cyan]4) KPI outputs + charts...[/bold cyan]")
    run_kpi_outputs(cfg)

    print("[bold cyan]5) Business question outputs...[/bold cyan]")
    run_business_question_outputs(cfg)

    print("[bold cyan]6) Delay-risk model...[/bold cyan]")
    run_delay_risk_model(cfg)

    print("[bold green]Done.[/bold green] Check reports/ for tables and figures.")


if __name__ == "__main__":
    main()
