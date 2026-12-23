"""Verify imports and report PyTorch device availability."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module",
    ["nibabel", "numpy", "scipy", "skimage", "yaml", "pandas", "sklearn", "src"],
)
def test_import(module):
    import_module(module)


def test_torch_environment():
    import torch

    available = torch.cuda.is_available()
    print(f"\ntorch.__version__ = {torch.__version__}")
    print(f"torch.cuda.is_available() = {available}")
    if available:
        print(f"GPU = {torch.cuda.get_device_name()}")
