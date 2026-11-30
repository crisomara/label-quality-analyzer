"""Smoke test: the deployed Streamlit demo renders from the committed demo_assets/."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "demo_assets"


def test_demo_assets_are_consistent():
    queue = pd.read_parquet(ASSETS / "queue.parquet")
    validation = pd.read_parquet(ASSETS / "test_validation.parquet")
    summary = json.loads((ASSETS / "summary.json").read_text())
    with np.load(ASSETS / "images.npz") as npz:
        image_ids = set(npz.files)

    assert summary["n_flagged"] == len(queue)
    assert set(queue["global_id"].astype(str)) <= image_ids
    reviewed = validation.loc[validation["gt_reviewed"], "global_id"].astype(str)
    assert set(reviewed) <= image_ids


def test_app_renders_without_exceptions():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def _app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def _inspect_ids(at):
    return [int(b.key.removeprefix("inspect_")) for b in at.button if (b.key or "").startswith("inspect_")]


def _ground_truth_line(at):
    return next(m.value for m in at.markdown if m.value.startswith("**Ground truth"))


def _page_label(at):
    return next(m.value for m in at.markdown if ">Page " in m.value)


def test_inspect_panel_names_the_right_split_for_unreviewed_images():
    validation = pd.read_parquet(ASSETS / "test_validation.parquet")
    reviewed_ids = set(validation.loc[validation["gt_reviewed"], "global_id"])

    at = _app()
    _by_label(at.selectbox, "Split").set_value("test").run()
    unreviewed_test = next(g for g in _inspect_ids(at) if g not in reviewed_ids)
    at.button(key=f"inspect_{unreviewed_test}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    line = _ground_truth_line(at)
    assert "train-set" not in line
    assert "test image" in line

    _by_label(at.selectbox, "Split").set_value("train").run()
    train_id = _inspect_ids(at)[0]
    at.button(key=f"inspect_{train_id}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "train-set image" in _ground_truth_line(at)


def test_category_filter_is_hidden_when_the_queue_has_one_category():
    queue = pd.read_parquet(ASSETS / "queue.parquet")
    assert queue["review_category"].nunique() == 1  # the committed run

    at = _app()
    assert "Review category" not in [m.label for m in at.multiselect]


def test_page_resets_when_a_filter_changes():
    at = _app()
    for _ in range(3):
        _by_label(at.button, "Next →").click().run()
    assert "Page 4 of" in _page_label(at)

    _by_label(at.multiselect, "Given label").select("frog").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Page 1 of" in _page_label(at)
