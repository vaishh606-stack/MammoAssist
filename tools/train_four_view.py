#!/usr/bin/env python3
"""Train the four-view classification head on a patient-split research manifest.

This is a baseline training scaffold, not a ready clinical training recipe. It
trains only the binary classification head. Density and lesion-localization
heads require their own labels, loss functions and protocol before use.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from mammoassist.preprocessing import VIEWS, decode_image_bytes, make_four_view_tensor
from mammoassist.models.multiview_fusion import FourViewFusionNet


class FourViewCaseDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_root: Path, size_h: int, size_w: int):
        self.data_root = data_root
        self.size_h = size_h
        self.size_w = size_w
        self.records = []
        for case_id, group in frame.groupby("case_id"):
            if group["patient_key"].nunique() != 1 or group["label"].nunique() != 1:
                raise ValueError(f"Case {case_id}: patient_key/label must be consistent within a case.")
            normalized_views = group["view"].astype(str).str.upper()
            if normalized_views.duplicated().any():
                raise ValueError(f"Case {case_id}: duplicate image rows for a view.")
            view_map = {str(row.view).upper(): row.image_path for row in group.itertuples()}
            if set(view_map) != set(VIEWS):
                continue
            self.records.append((str(case_id), str(group.patient_key.iloc[0]), int(group.label.iloc[0]), view_map))
        if not self.records:
            raise ValueError("No complete four-view cases found in the selected split.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        case_id, patient_key, label, view_map = self.records[index]
        decoded = {}
        for view in VIEWS:
            path = self.data_root / str(view_map[view])
            raw = path.read_bytes()
            arr, _, _ = decode_image_bytes(raw, path.name, view)
            decoded[view] = arr
        tensor = make_four_view_tensor(decoded, height=self.size_h, width=self.size_w)[0]
        return torch.from_numpy(tensor), torch.tensor([float(label)], dtype=torch.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, help="CSV produced by create_patient_split.py")
    p.add_argument("--data-root", default=".")
    p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    df = pd.read_csv(args.manifest)
    needed = {"patient_key", "case_id", "view", "image_path", "label", "split"}
    if not needed.issubset(df.columns):
        raise SystemExit(f"Manifest must contain columns: {sorted(needed)}")
    train_df = df[df.split == "train"].copy()
    val_df = df[df.split == "validation"].copy()
    test_df = df[df.split == "test"].copy()
    if train_df.empty or val_df.empty or test_df.empty:
        raise SystemExit("Manifest must contain non-empty train, validation and test splits.")
    split_patients = {name: set(part.patient_key.astype(str)) for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]}
    if (split_patients["train"] & split_patients["validation"] or
        split_patients["train"] & split_patients["test"] or
        split_patients["validation"] & split_patients["test"]):
        raise SystemExit("Patient overlap detected between train/validation/test partitions.")
    data_root = Path(args.data_root).resolve()
    train_ds = FourViewCaseDataset(train_df, data_root, args.height, args.width)
    val_ds = FourViewCaseDataset(val_df, data_root, args.height, args.width)
    train_patients = sorted(train_df.patient_key.astype(str).unique())
    val_patients = sorted(val_df.patient_key.astype(str).unique())
    test_patients = sorted(test_df.patient_key.astype(str).unique())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FourViewFusionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    best_val = float("inf")
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train(); train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)["malignancy_logit"]
            loss = criterion(logits, labels)
            loss.backward(); optimizer.step()
            train_loss += float(loss.item()) * len(images)
        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                val_loss += float(criterion(model(images)["malignancy_logit"], labels).item()) * len(images)
        train_loss /= len(train_ds); val_loss /= len(val_ds)
        print(f"epoch={epoch + 1}/{args.epochs} train_bce={train_loss:.5f} val_bce={val_loss:.5f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"state_dict": model.cpu().state_dict(), "input_height": args.height, "input_width": args.width}, output_dir / "four_view_best.pt")
            model.to(device)

    metadata = {
        "training_completed": True,
        "patient_level_split_verified": True,
        "train_patient_count": len(train_patients),
        "validation_patient_count": len(val_patients),
        "test_patient_count": len(test_patients),
        "test_patient_keys_sha256": __import__("hashlib").sha256("\n".join(test_patients).encode()).hexdigest(),
        "train_patient_keys_sha256": __import__("hashlib").sha256("\n".join(train_patients).encode()).hexdigest(),
        "validation_patient_keys_sha256": __import__("hashlib").sha256("\n".join(val_patients).encode()).hexdigest(),
        "best_validation_bce": best_val,
        "seed": args.seed,
        "note": "Classification-head scaffold only. No external validation, calibration, lesion localization training, or clinical validation is implied.",
    }
    (output_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved checkpoint and training metadata to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
