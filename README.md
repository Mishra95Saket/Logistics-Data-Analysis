### @author - Saket Mishra

# Senior Data Analyst Project 

## Business Questions
1. **On-time performance:** What is on-time delivery rate by carrier, lane, and service level? Where are the worst pockets?
2. **Delay drivers:** What variables are most associated with delays (distance, carrier, hub congestion, seasonality, shocks)?
3. **Cost-to-serve:** Which carriers/lane/service levels show poor cost vs performance?
4. **Predictive risk:** Can we predict the probability a shipment will be late at ship time?

## What You Get
- Synthetic dataset generator (realistic logistics patterns)
- Validation checks (schema + sanity rules)
- ETL + feature engineering pipeline
- KPI tables + charts (saved to `reports/`)
- Carrier scorecard + lane ranking
- Simple interpretable delay-risk model with evaluation

---

## Quickstart

### Option A: Conda (recommended)
```bash
conda env create -f environment.yml
conda activate logistics-sr-analysis
python run_pipeline.py --seed 42

## Next Steps
Add root-cause segmentation (e.g., late due to pickup vs linehaul vs last-mile)

Add SLA breach cost and simulate customer churn risk

Add a time-series forecasting module for volume

Build a lightweight BI dashboard using reports/tables/outputs.

Add scenario analysis: “what if we shift 10% volume from Carrier C to Carrier A on lane X?