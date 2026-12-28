import pytest
import torch

from scripts.smoke_mps_rolling import run_smoke


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_default_rolling_mean_mps_smoke():
    report = run_smoke()
    assert report["shape"] == [250, 50]
    assert report["window"] == 20
    assert report["mask_equal"] is True
    assert report["available_cells"] > 0
    assert report["max_abs_error"] <= 5e-5
