"""Smoke test: the deployed Streamlit demo renders from the committed demo_assets/."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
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


@pytest.fixture
def two_category_app(tmp_path):
    """A copy of the app whose queue holds two review categories.

    The committed run has one, so the visible-filter path can only be reached on
    a modified bundle. load_data() is cached by its source, not its file path, so
    the cache is cleared on the way in and out: otherwise this copy would read
    the committed queue, or the other tests would read this one.
    """
    (tmp_path / "demo_assets").mkdir()
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    for name in ["images.npz", "test_validation.parquet", "summary.json"]:
        shutil.copy(ASSETS / name, tmp_path / "demo_assets" / name)
    queue = pd.read_parquet(ASSETS / "queue.parquet")
    queue.loc[queue["margin"] < 0.5, "review_category"] = "ambiguous"
    queue.to_parquet(tmp_path / "demo_assets" / "queue.parquet")

    st.cache_data.clear()
    yield tmp_path / "app.py", queue
    st.cache_data.clear()


def test_category_filter_narrows_the_list_and_resets_the_page(two_category_app):
    app_path, queue = two_category_app
    ambiguous_ids = set(queue.loc[queue["review_category"] == "ambiguous", "global_id"])
    # More than one page of them, but not the whole queue.
    assert 18 < len(ambiguous_ids) < len(queue)

    at = AppTest.from_file(str(app_path), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    category_filter = _by_label(at.multiselect, "Review category")
    assert list(category_filter.options) == sorted(queue["review_category"].unique())
    assert not any("there is no category filter" in c.value for c in at.caption)

    for _ in range(2):
        _by_label(at.button, "Next →").click().run()
    assert "Page 3 of" in _page_label(at)

    _by_label(at.multiselect, "Review category").select("ambiguous").run()
    assert not at.exception, [e.value for e in at.exception]
    n_pages = -(-len(ambiguous_ids) // 18)
    assert f"Page 1 of {n_pages}<" in _page_label(at)
    assert f"{len(ambiguous_ids):,} images match" in [m.value for m in at.markdown]
    shown = _inspect_ids(at)
    assert shown and set(shown) <= ambiguous_ids


def test_page_resets_when_a_filter_changes():
    at = _app()
    for _ in range(3):
        _by_label(at.button, "Next →").click().run()
    assert "Page 4 of" in _page_label(at)

    _by_label(at.multiselect, "Given label").select("frog").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Page 1 of" in _page_label(at)
