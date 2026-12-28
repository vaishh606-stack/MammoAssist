import pytest

torch = pytest.importorskip("torch")
from mammoassist.models.multiview_fusion import FourViewFusionNet


def test_model_output_shapes():
    model = FourViewFusionNet()
    x = torch.zeros((1, 4, 1, 128, 64), dtype=torch.float32)
    with torch.no_grad():
        outputs = model(x)
    assert outputs["malignancy_logit"].shape == (1, 1)
    assert outputs["density_logits"].shape == (1, 4)
    assert outputs["lesion_heatmaps"].shape[:3] == (1, 4, 1)
