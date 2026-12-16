"""Model workers on CPU flush denormal floats to zero."""

import pytest

torch = pytest.importorskip("torch")

from gaitrec.api.backends import _device  # noqa: E402


def test_cpu_device_flushes_denormals():
    if not torch.set_flush_denormal(True):
        pytest.skip("This CPU cannot flush denormals")
    torch.set_flush_denormal(False)
    assert torch.tensor([1e-40]).item() != 0.0
    try:
        assert _device("cpu").type == "cpu"
        assert torch.tensor([1e-40]).item() == 0.0
    finally:
        torch.set_flush_denormal(False)
