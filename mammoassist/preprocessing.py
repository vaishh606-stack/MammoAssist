"""Research-only mammography input decoding and technical checks.

This module deliberately does not claim to perform clinical image-quality assessment,
automatic breast segmentation, or PHI de-identification. Those require separately
validated processes and should run before images enter any research workspace.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

VIEWS = ("LCC", "LMLO", "RCC", "RMLO")


@dataclass
class ViewCheck:
    assigned_view: str
    detected_laterality: str | None
    detected_view_position: str | None
    width: int
    height: int
    image_format: str
    flags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize(array: np.ndarray, photometric: str = "MONOCHROME2") -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim > 2:
        arr = arr[0]
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D image after frame selection; got shape {arr.shape}.")
    arr = arr.astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr, [1.0, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    if photometric == "MONOCHROME1":
        arr = 1.0 - arr
    return (arr * 255).astype(np.uint8)


def decode_image_bytes(raw: bytes, filename: str, assigned_view: str) -> tuple[np.ndarray, ViewCheck, Any | None]:
    """Decode a raster or DICOM file. Returns uint8 pixels, checks, and optional DICOM dataset.

    The returned dataset is only held in caller memory. Callers must avoid logging it,
    serializing its full contents, or persisting it without approved de-identification.
    """
    if assigned_view not in VIEWS:
        raise ValueError(f"assigned_view must be one of {VIEWS}")
    suffix = Path(filename).suffix.lower()
    is_dicom = suffix in {".dcm", ".dicom"} or raw[128:132] == b"DICM"
    ds = None
    laterality = None
    view_position = None
    flags: list[str] = []

    if is_dicom:
        try:
            import pydicom
        except ImportError as exc:
            raise RuntimeError("Install pydicom to decode DICOM files: pip install pydicom") from exc
        ds = pydicom.dcmread(io.BytesIO(raw), force=True)
        if not hasattr(ds, "PixelData"):
            raise ValueError("DICOM file has no PixelData element.")
        pixels = ds.pixel_array
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        pixels = pixels.astype(np.float32) * slope + intercept
        photo = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
        arr = _normalize(pixels, photo)
        laterality = str(getattr(ds, "ImageLaterality", getattr(ds, "Laterality", ""))).strip() or None
        view_position = str(getattr(ds, "ViewPosition", "")).strip().upper() or None
        expected_side = "L" if assigned_view.startswith("L") else "R"
        expected_view = "CC" if assigned_view.endswith("CC") else "MLO"
        if laterality and laterality.upper()[:1] != expected_side:
            flags.append(f"Laterality mismatch: assigned {expected_side}, DICOM says {laterality}.")
        if view_position and expected_view not in view_position:
            flags.append(f"View-position mismatch: assigned {expected_view}, DICOM says {view_position}.")
        if not laterality:
            flags.append("DICOM laterality is missing; verify assignment manually.")
        if not view_position:
            flags.append("DICOM ViewPosition is missing; verify assignment manually.")
        fmt = "DICOM"
    else:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                arr = np.asarray(im.convert("L"), dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"Cannot decode image file {filename!r}: {exc}") from exc
        fmt = suffix.lstrip(".").upper() or "RASTER"
        flags.append("Raster input has no DICOM laterality/view tags; assignment is manual.")

    height, width = arr.shape
    if min(height, width) < 512:
        flags.append("Image dimensions are below the configured research threshold (512 px).")
    if float(np.std(arr)) < 3.0:
        flags.append("Very low image contrast; verify source image and decoder settings.")
    check = ViewCheck(assigned_view, laterality, view_position, width, height, fmt, flags)
    return arr, check, ds


def make_four_view_tensor(images: dict[str, np.ndarray], height: int = 1536, width: int = 768) -> np.ndarray:
    """Resize exactly four decoded views into [1, 4, 1, H, W] float32 input.

    Resizing is only a baseline transform. It is not a substitute for a validated
    breast-cropping/segmentation pipeline or scanner-specific preprocessing.
    """
    missing = [v for v in VIEWS if v not in images]
    if missing:
        raise ValueError(f"Four-view inference requires all views; missing: {', '.join(missing)}")
    output = []
    for view in VIEWS:
        arr = np.asarray(images[view], dtype=np.uint8)
        if arr.ndim != 2:
            raise ValueError(f"{view} must be a 2-D grayscale array.")
        im = Image.fromarray(arr, mode="L")
        # PIL size is (width, height).
        im = im.resize((width, height), Image.Resampling.BILINEAR)
        output.append(np.asarray(im, dtype=np.float32) / 255.0)
    return np.stack(output, axis=0)[None, :, None, :, :].astype(np.float32)
