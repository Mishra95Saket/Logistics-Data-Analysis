from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression

from .utils import ensure_dir, save_csv


def run_delay_risk_model(cfg: dict) -> None:
    processed_dir = Path(cfg["paths"]["processed_dir"])
    tables_dir = Path(cfg["paths"]["reports_tables_dir"])
    figs_dir = Path(cfg["paths"]["reports_figures_dir"])
    ensure_dir(tables_dir)
    ensure_dir(figs_dir)

    df = pd.read_parquet(processed_dir / "model_features.parquet")

    y = df["late"].astype(int)
    X = df.drop(columns=["late", "shipment_id"])

    cat_cols = ["carrier_id", "service_level"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    model = LogisticRegression(max_iter=400, class_weight="balanced")

    pipe = Pipeline([("pre", pre), ("model", model)])

    test_size = float(cfg["modeling"]["test_size"])
    rs = int(cfg["modeling"]["random_state"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=rs, stratify=y)

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)

    metrics = pd.DataFrame([{
        "roc_auc": auc,
        "avg_precision": ap,
        "precision_at_0p5": p,
        "recall_at_0p5": r,
        "f1_at_0p5": f1,
        "test_size": test_size,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }])
    save_csv(metrics, tables_dir / "model_metrics.csv")

    # Feature importance proxy: logistic coefficients (after one-hot)
    ohe = pipe.named_steps["pre"].named_transformers_["cat"]
    cat_feature_names = ohe.get_feature_names_out(cat_cols).tolist()
    feature_names = cat_feature_names + num_cols

    coefs = pipe.named_steps["model"].coef_[0]
    fi = pd.DataFrame({"feature": feature_names, "coef": coefs}).sort_values("coef", ascending=False)
    save_csv(fi, tables_dir / "model_coefficients.csv")

    # Plot top +/- coefficients
    top = pd.concat([fi.head(12), fi.tail(12)], axis=0)
    plt.figure()
    plt.barh(top["feature"], top["coef"])
    plt.title("Delay Risk Model: Top Positive/Negative Coefficients")
    plt.xlabel("Logistic Coefficient")
    plt.tight_layout()
    plt.savefig(figs_dir / "feature_importance.png", dpi=160)
    plt.close()
