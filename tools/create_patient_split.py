#!/usr/bin/env python3
"""Create train/validation/test splits with patient-level grouping."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

VIEWS = {"LCC", "LMLO", "RCC", "RMLO"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--validation-size", type=float, default=0.15, help="Fraction of the full cohort.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not (0.05 <= args.test_size <= 0.4 and 0.05 <= args.validation_size <= 0.4 and args.test_size + args.validation_size < 0.8):
        parser.error("test-size and validation-size must each be 0.05..0.4 and sum to less than 0.8")

    df = pd.read_csv(args.manifest)
    required = {"patient_key", "case_id", "view", "image_path", "label"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Manifest missing required columns: {sorted(missing)}")
    if df[list(required)].isnull().any().any():
        raise SystemExit("Required manifest fields contain blank values.")
    df["view"] = df["view"].astype(str).str.upper()
    if not set(df["view"]).issubset(VIEWS):
        raise SystemExit(f"Invalid view labels: {sorted(set(df['view']) - VIEWS)}")
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    if not set(df["label"].unique()).issubset({0, 1}):
        raise SystemExit("label must contain only 0 or 1.")

    # Every patient must map to a single target class for stratified patient splitting.
    patient_label_counts = df.groupby("patient_key")["label"].nunique()
    if (patient_label_counts > 1).any():
        raise SystemExit("A patient_key maps to multiple labels. Resolve endpoint definition before splitting.")
    patient_df = df[["patient_key", "label"]].drop_duplicates("patient_key")
    if patient_df["label"].value_counts().min() < 3:
        raise SystemExit("Need at least 3 unique patients in each class for this stratified split.")

    test_patients, remaining = train_test_split(
        patient_df,
        test_size=1 - args.test_size,
        random_state=args.seed,
        stratify=patient_df["label"],
    )
    validation_fraction_of_remaining = args.validation_size / (1 - args.test_size)
    train_patients, val_patients = train_test_split(
        remaining,
        test_size=validation_fraction_of_remaining,
        random_state=args.seed,
        stratify=remaining["label"],
    )
    mapping = {}
    mapping.update({p: "test" for p in test_patients.patient_key})
    mapping.update({p: "validation" for p in val_patients.patient_key})
    mapping.update({p: "train" for p in train_patients.patient_key})
    df["split"] = df["patient_key"].map(mapping)

    groups = {k: set(v["patient_key"]) for k, v in df.groupby("split")}
    if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]:
        raise SystemExit("Internal error: patient overlap found between splits.")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    summary = df.groupby("split").agg(rows=("case_id", "size"), patients=("patient_key", "nunique"), cases=("case_id", "nunique"))
    print(summary.to_string())
    print(f"Saved patient-separated manifest: {out}")


if __name__ == "__main__":
    main()
