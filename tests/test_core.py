from io import BytesIO

import numpy as np
from PIL import Image

from mammoassist.model_runtime import ResearchOnnxRuntime
from mammoassist.preprocessing import VIEWS, decode_image_bytes, make_four_view_tensor


def test_four_view_tensor_contract():
    images = {view: np.full((512, 384), i * 30, dtype=np.uint8) for i, view in enumerate(VIEWS)}
    tensor = make_four_view_tensor(images, height=128, width=64)
    assert tensor.shape == (1, 4, 1, 128, 64)
    assert tensor.dtype == np.float32


def test_missing_view_rejected():
    images = {view: np.zeros((512, 384), dtype=np.uint8) for view in VIEWS[:-1]}
    try:
        make_four_view_tensor(images)
    except ValueError as exc:
        assert "missing" in str(exc).lower()
    else:
        raise AssertionError("Expected incomplete four-view set to be rejected")


def test_raster_decode_flags_manual_assignment():
    buffer = BytesIO()
    Image.fromarray(np.full((640, 480), 128, dtype=np.uint8)).save(buffer, format="PNG")
    array, check, ds = decode_image_bytes(buffer.getvalue(), "test.png", "LCC")
    assert array.shape == (640, 480)
    assert ds is None
    assert any("manual" in flag.lower() for flag in check.flags)


def test_model_runtime_fails_closed_for_template_manifest():
    runtime = ResearchOnnxRuntime(manifest_path="model_manifest.template.json")
    assert not runtime.ready
    assert "training" in runtime.status_message.lower()
