#!/usr/bin/env python3
"""Research metric report from a held-out predictions CSV.

Required fields: patient_key,y_true,y_score. Optional subgroup fields:
 density_group,vendor. Scores are treated as ranking scores; calibration is not
 inferred. Threshold metrics are descriptive for the supplied threshold only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def metric_block(frame: pd.DataFrame, threshold: float) -> dict:
    y = frame.y_true.astype(int).to_numpy()
    score = frame.y_score.astype(float).to_numpy()
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "n_rows": int(len(frame)),
        "n_patients": int(frame.patient_key.nunique()),
        "positive_count": int(y.sum()),
        "negative_count": int((1 - y).sum()),
        "analysis_threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "ppv": float(tp / (tp + fp)) if tp + fp else None,
        "npv": float(tn / (tn + fn)) if tn + fn else None,
        "false_positive_count": int(fp),
        "false_negative_count": int(fn),
    }
    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, score))
        result["pr_auc_average_precision"] = float(average_precision_score(y, score))
    else:
        result["roc_auc"] = None
        result["pr_auc_average_precision"] = None
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", default="validation_report.json")
    p.add_argument("--threshold", type=float, default=0.5, help="Descriptive research threshold; not a clinical cutoff.")
    p.add_argument("--split-column", default="split")
    p.add_argument("--required-split", default="test")
    args = p.parse_args()
    df = pd.read_csv(args.predictions)
    required = {"patient_key", "y_true", "y_score"}
    if not required.issubset(df.columns):
        raise SystemExit(f"Predictions CSV needs columns: {sorted(required)}")
    df["y_true"] = pd.to_numeric(df.y_true, errors="raise").astype(int)
    df["y_score"] = pd.to_numeric(df.y_score, errors="raise").astype(float)
    if not set(df.y_true.unique()).issubset({0, 1}):
        raise SystemExit("y_true must contain only 0 and 1.")
    if not np.isfinite(df.y_score).all():
        raise SystemExit("y_score contains non-finite values.")
    if args.split_column in df.columns:
        df = df[df[args.split_column].astype(str) == args.required_split].copy()
    if df.empty:
        raise SystemExit("No rows remain for the requested held-out split.")
    if df.patient_key.isna().any():
        raise SystemExit("patient_key contains null values.")

    report = {
        "use": "research evaluation only; not a clinical performance claim",
        "score_interpretation": "ranking score; calibration is not assessed by this script",
        "overall": metric_block(df, args.threshold),
        "subgroups": {},
    }
    for col in ("density_group", "vendor"):
        if col in df.columns:
            report["subgroups"][col] = {}
            for name, group in df.groupby(col, dropna=False):
                report["subgroups"][col][str(name)] = metric_block(group, args.threshold)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
