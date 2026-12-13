"""Compare the opt-in EWMA scan against the historical recurrence."""
import pytest
import torch
from torch.autograd import forward_ad

from mlquant.features.tensor_factors import _ewma_scan, ewma


def test_masked_dates_decay_state_without_using_hidden_values():
    # State 4 decays to 2 and 1 during the gap, then contributes 0.5.
    x = torch.tensor([8.0, float("nan"), -1e20, 2.0], dtype=torch.float64)[:, None]
    mask = torch.tensor([True, False, False, True])[:, None]
    state = _ewma_scan(x.masked_fill(~mask, 0), 0.5)
    assert state.flatten().tolist() == [4.0, 2.0, 1.0, 1.5]
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        result, valid = ewma(x.to(device), mask.to(device), 0.5, scan=True)
        assert result.flatten().tolist() == [4.0, 0.0, 0.0, 1.5]
        assert torch.equal(valid.cpu(), mask)


@pytest.mark.parametrize("alpha", [1e-12, 0.05, 0.999999, 1.0])
@pytest.mark.parametrize("n", [0, 1, 8, 31, 3001])
def test_scan_recurrence(n, alpha):
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(5, n, dtype=torch.float64, generator=gen).T
    mask = torch.rand(x.shape, generator=gen) > 0.3
    mask[:, 0] = False
    x[~mask] = float("nan")
    expected, _ = ewma(x, mask, alpha)
    result = _ewma_scan(x.masked_fill(~mask, 0), alpha)
    torch.testing.assert_close(result * mask, expected, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(ewma(x, mask, alpha, scan=True)[0], expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_cuda_scan(dtype):
    x = torch.arange(99, device="cuda", dtype=dtype).reshape(3, 33).T
    mask = x % 5 != 0
    x[~mask] = float("nan")
    saved = x.clone()
    expected, _ = ewma(x, mask, 0.05)
    actual, returned = ewma(x, mask, 0.05, scan=True)
    assert returned is mask
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x, saved, equal_nan=True)
    x.requires_grad_()
    fallback, _ = ewma(x, mask, 0.05, scan=True)
    torch.testing.assert_close(fallback, expected, rtol=0, atol=0)
    fallback.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_scan_falls_back_for_forward_ad():
    x = torch.tensor([[8.0], [3.0], [2.0], [6.0]], device="cuda", dtype=torch.float64)
    mask = torch.tensor([[True], [False], [True], [True]], device=x.device)
    direction = x.new_tensor([[2.0], [1.0], [-1.0], [3.0]])

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(x, direction)
        assert not dual.requires_grad
        expected, _ = ewma(dual, mask, 0.5)
        actual, returned = ewma(dual, mask, 0.5, scan=True)
        ref = forward_ad.unpack_dual(expected)
        result = forward_ad.unpack_dual(actual)
        assert returned is mask
        assert ref.tangent is not None and result.tangent is not None
        torch.testing.assert_close(result.primal, ref.primal, rtol=0, atol=0)
        torch.testing.assert_close(result.tangent, ref.tangent, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_default_preserves_sequential_order_under_cancellation():
    x = torch.tensor([1e20, 1, -2.5e19, 1], device="cuda", dtype=torch.float64)[:, None]
    result, _ = ewma(x, torch.ones_like(x, dtype=torch.bool), 0.5)
    assert result[-1, 0].item() == 0.5
