"""src/data_loading.py without torchvision: a stand-in CIFAR10 records how it is called."""

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_with_fake_torchvision(monkeypatch):
    calls = []

    class FakeCIFAR10:
        def __init__(self, root, train, download):
            calls.append({"root": root, "train": train, "download": download})

    torchvision = types.ModuleType("torchvision")
    datasets = types.ModuleType("torchvision.datasets")
    datasets.CIFAR10 = FakeCIFAR10
    torchvision.datasets = datasets
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)
    monkeypatch.setitem(sys.modules, "torchvision.datasets", datasets)

    # Load under a private name so the stand-in never leaks into other tests.
    spec = importlib.util.spec_from_file_location("_data_loading_under_test", ROOT / "src" / "data_loading.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls


def test_load_cifar10_downloads_when_missing(monkeypatch, tmp_path):
    data_loading, calls = _load_with_fake_torchvision(monkeypatch)

    data_loading.load_cifar10(tmp_path)

    assert [c["train"] for c in calls] == [True, False]
    assert all(c["root"] == str(tmp_path) for c in calls)
    # A fresh clone has no data/raw/cifar10/, so the loader has to fetch it.
    assert all(c["download"] is True for c in calls)
