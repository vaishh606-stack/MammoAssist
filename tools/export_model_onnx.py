#!/usr/bin/env python3
"""Export a trained four-view checkpoint to the API's ONNX output contract."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from mammoassist.models.multiview_fusion import FourViewFusionNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/four_view_best.pt")
    p.add_argument("--training-metadata", default="artifacts/training_metadata.json")
    p.add_argument("--output", default="artifacts/four_view_research.onnx")
    p.add_argument("--manifest", default="model_manifest.json")
    args = p.parse_args()
    checkpoint_path = Path(args.checkpoint)
    metadata_path = Path(args.training_metadata)
    if not checkpoint_path.exists() or not metadata_path.exists():
        raise SystemExit("Checkpoint or training metadata missing. Run tools/train_four_view.py first.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not metadata.get("training_completed") or not metadata.get("patient_level_split_verified"):
        raise SystemExit("Training metadata does not verify completed training and patient-separated partitions.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    h, w = int(checkpoint.get("input_height", 512)), int(checkpoint.get("input_width", 256))
    model = FourViewFusionNet()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    output_path = Path(args.output); output_path.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(1, 4, 1, h, w, dtype=torch.float32)
    torch.onnx.export(
        model, sample, str(output_path),
        input_names=["images"],
        output_names=["malignancy_logit", "density_logits", "lesion_heatmaps"],
        dynamic_axes={
            "images": {0: "batch"},
            "malignancy_logit": {0: "batch"},
            "density_logits": {0: "batch"},
            "lesion_heatmaps": {0: "batch"},
        },
        opset_version=17,
    )
    manifest = {
        "model_name": "MammoAssist-FourView-Research",
        "model_version": "0.2.0-research-baseline",
        "architecture": "FourViewFusionNet",
        "input_name": "images",
        "input_shape": [1, 4, 1, h, w],
        "input_view_order": ["LCC", "LMLO", "RCC", "RMLO"],
        "input_range": [0.0, 1.0],
        "weights_file": str(output_path),
        "training_completed": True,
        "patient_level_split_verified": True,
        "external_validation_completed": False,
        "calibration_completed": False,
        "clinical_validation_completed": False,
        "training_metadata": str(metadata_path),
        "outputs": {
            "malignancy_logit": "raw uncalibrated logit; not a probability",
            "density_logits": "untrained auxiliary output unless density labels were added to the training protocol",
            "lesion_heatmaps": "untrained localization output unless bounding/segmentation labels and losses were added",
        },
        "notes": "Research-only baseline. This export does not imply external, clinical, calibration, or regulatory validation.",
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {output_path} and updated {args.manifest}")

if __name__ == "__main__":
    main()
