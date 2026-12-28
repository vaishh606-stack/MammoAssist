"""ONNX inference adapter with fail-closed checks and no clinical probability output."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .preprocessing import make_four_view_tensor


class ModelNotReady(RuntimeError):
    pass


class ResearchOnnxRuntime:
    def __init__(self, model_path: str | None = None, manifest_path: str | None = None):
        self.model_path = Path(model_path or os.getenv("MAMMO_MODEL_PATH", "")) if (model_path or os.getenv("MAMMO_MODEL_PATH")) else None
        self.manifest_path = Path(manifest_path or os.getenv("MAMMO_MODEL_MANIFEST", "model_manifest.json"))
        self.manifest: dict[str, Any] = {}
        self.session = None
        self.status_message = "No trained ONNX model configured."
        self._try_load()

    def _try_load(self) -> None:
        if not self.manifest_path.exists():
            self.status_message = f"Model manifest not found: {self.manifest_path}"
            return
        try:
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.status_message = f"Model manifest could not be read: {exc}"
            return
        if not self.manifest.get("training_completed", False):
            self.status_message = "Manifest does not certify that model training is complete."
            return
        if not self.manifest.get("patient_level_split_verified", False):
            self.status_message = "Patient-level data split has not been verified; inference is disabled."
            return
        weights_file = self.manifest.get("weights_file")
        candidate = self.model_path or (self.manifest_path.parent / weights_file if weights_file else None)
        if candidate is None or not candidate.exists():
            self.status_message = "Trained model weights are not available."
            return
        try:
            import onnxruntime as ort
        except ImportError:
            self.status_message = "ONNX Runtime is not installed. Install requirements-api.txt."
            return
        try:
            self.session = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
            expected_name = self.manifest.get("input_name", "images")
            input_names = [x.name for x in self.session.get_inputs()]
            if expected_name not in input_names:
                self.session = None
                self.status_message = f"ONNX input contract mismatch; expected {expected_name!r}, got {input_names}."
                return
            self.input_name = expected_name
            self.status_message = "Research ONNX model loaded. Output remains uncalibrated and non-clinical."
        except Exception as exc:
            self.session = None
            self.status_message = f"ONNX model could not be loaded: {exc}"

    @property
    def ready(self) -> bool:
        return self.session is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "message": self.status_message,
            "model_name": self.manifest.get("model_name"),
            "model_version": self.manifest.get("model_version"),
            "training_completed": bool(self.manifest.get("training_completed", False)),
            "patient_level_split_verified": bool(self.manifest.get("patient_level_split_verified", False)),
            "external_validation_completed": bool(self.manifest.get("external_validation_completed", False)),
            "calibration_completed": bool(self.manifest.get("calibration_completed", False)),
            "clinical_validation_completed": bool(self.manifest.get("clinical_validation_completed", False)),
            "output_notice": "Raw research model outputs only; not a diagnosis, BI-RADS assessment, or calibrated clinical risk.",
        }

    def predict(self, images: dict[str, np.ndarray]) -> dict[str, Any]:
        if not self.ready:
            raise ModelNotReady(self.status_message)
        shape = self.manifest.get("input_shape", [1, 4, 1, 1536, 768])
        if not isinstance(shape, list) or len(shape) != 5 or shape[1:3] != [4, 1]:
            raise ValueError("Manifest input_shape must follow [batch, 4, 1, height, width].")
        height, width = int(shape[3]), int(shape[4])
        tensor = make_four_view_tensor(images, height=height, width=width)
        requested = self.session.get_outputs()
        outputs = self.session.run(None, {self.input_name: tensor})
        raw = {desc.name: val for desc, val in zip(requested, outputs)}
        result: dict[str, Any] = {
            "model_name": self.manifest.get("model_name"),
            "model_version": self.manifest.get("model_version"),
            "status": "research_output_unvalidated_for_clinical_use",
            "output_notice": "These are raw model outputs. Do not interpret them as probabilities, diagnoses, or BI-RADS categories.",
        }
        if "malignancy_logit" in raw:
            result["malignancy_logit"] = np.asarray(raw["malignancy_logit"]).reshape(-1).astype(float).tolist()
        if "density_logits" in raw:
            result["density_logits"] = np.asarray(raw["density_logits"]).astype(float).tolist()
        if "lesion_heatmaps" in raw:
            heat = np.asarray(raw["lesion_heatmaps"], dtype=np.float32)
            # Keep payload compact; visualization must be labelled as a model activation map.
            result["lesion_heatmap_shape"] = list(heat.shape)
            result["lesion_heatmaps_preview"] = heat[0, :, 0, :: max(1, heat.shape[-2] // 32), :: max(1, heat.shape[-1] // 32)].round(4).tolist()
        return result
