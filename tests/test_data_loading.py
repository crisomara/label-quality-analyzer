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


def test_load_ground_truth_on_the_tracked_files():
    from src.data_loading import load_ground_truth

    mturk_df, original_labels = load_ground_truth()
    assert len(mturk_df) == 275
    assert int(mturk_df["confirmed_error"].sum()) == 54
    assert mturk_df.index.name == "split_index" and mturk_df.index.is_monotonic_increasing
    # confirmed_error is the "fewer than 3 of 5 workers kept the given label" rule.
    assert (mturk_df["confirmed_error"] == (mturk_df["mturk_given_votes"] < 3)).all()
    assert original_labels.shape == (10_000,)


def _fake_split(targets):
    return types.SimpleNamespace(targets=list(targets))


def test_build_master_dataframe_ids_and_ground_truth_join():
    import pandas as pd

    from src.data_loading import build_master_dataframe

    mturk_df = pd.DataFrame(
        {
            "confirmed_error": [True, False, True],
            "mturk_given_votes": [1, 4, 0],
            "our_guessed_label": [5, 2, 1],
            "our_guessed_label_name": ["dog", "bird", "automobile"],
        },
        index=pd.Index([1, 2, 7], name="split_index"),  # 7 is outside this small test set
    )
    df = build_master_dataframe(_fake_split([0, 1, 2]), _fake_split([3, 4, 8]), mturk_df)

    assert df["global_id"].tolist() == [0, 1, 2, 3, 4, 5]
    assert df["split"].tolist() == ["train"] * 3 + ["test"] * 3
    assert df["split_index"].tolist() == [0, 1, 2, 0, 1, 2]
    assert df["true_label_name"].tolist() == ["airplane", "automobile", "bird", "cat", "deer", "ship"]
    # Only test rows are joined: train rows 1 and 2 share split_index values with
    # reviewed test images but must stay unreviewed.
    assert df["gt_reviewed"].tolist() == [False, False, False, False, True, True]
    assert str(df["gt_confirmed_error"].dtype) == "boolean"
    assert str(df["gt_mturk_given_votes"].dtype) == "Int64"
    assert str(df["gt_guessed_label"].dtype) == "Int64"
    assert df["gt_confirmed_error"].isna().tolist() == [True, True, True, True, False, False]
    assert df.loc[4, "gt_confirmed_error"] and not df.loc[5, "gt_confirmed_error"]
    assert df.loc[4, ["gt_mturk_given_votes", "gt_guessed_label", "gt_guessed_label_name"]].tolist() == [1, 5, "dog"]
    assert df.loc[:3, "gt_guessed_label_name"].isna().all()
