"""Smoke test: the deployed Streamlit demo renders from the committed demo_assets/."""

import json
import shutil
from contextlib import contextmanager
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
    queue = pd.read_parquet(ASSETS / "queue.parquet")
    queue.loc[queue["margin"] < 0.5, "review_category"] = "ambiguous"
    with _app_copy(tmp_path, ["images.npz", "test_validation.parquet", "summary.json"]) as app_path:
        queue.to_parquet(tmp_path / "demo_assets" / "queue.parquet")
        yield app_path, queue


@contextmanager
def _app_copy(tmp_path, asset_names):
    """app.py and the named demo_assets/ files copied into tmp_path, with the
    load_data() cache cleared on the way in and out (see two_category_app)."""
    (tmp_path / "demo_assets").mkdir()
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    for name in asset_names:
        shutil.copy(ASSETS / name, tmp_path / "demo_assets" / name)
    st.cache_resource.clear()
    try:
        yield tmp_path / "app.py"
    finally:
        st.cache_resource.clear()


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
    assert any(f"{len(ambiguous_ids):,} images match." in m.value for m in at.markdown)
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


def test_inspect_is_announced_and_opens_under_its_row():
    at = _app()
    gid = _inspect_ids(at)[8]  # second row of the grid
    at.button(key=f"inspect_{gid}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    status = next(m.value for m in at.markdown if "role='status'" in m.value and "images match" in m.value)
    assert f"Details for image {gid} are open below its row." in status
    assert f"**Image {gid}**" in [m.value for m in at.markdown]
    assert "Ground truth" in _ground_truth_line(at)

    at.button(key="close_detail").click().run()
    assert not any(m.value.startswith("**Ground truth") for m in at.markdown)


def test_inspect_buttons_have_distinct_names():
    at = _app()
    labels = [b.label for b in at.button if (b.key or "").startswith("inspect_")]
    assert len(labels) == 18
    assert len(set(labels)) == len(labels)


def test_metric_tiles_carry_no_delta_arrows():
    # A text delta draws a green "increase" arrow; the precision tile must not
    # suggest an improvement that its own caption says is not there.
    at = _app()
    assert len(at.metric) == 6
    assert all(not m.delta for m in at.metric), [(m.label, m.delta) for m in at.metric]


def test_headings_and_chart_tables():
    at = _app()
    assert [h.value for h in at.header] == [
        "How well does the model classify images?",
        "How well does the QA process catch label errors?",
        "Which classes get confused",
        "Does correcting the flagged queue actually help?",
    ]
    assert [s.value for s in at.subheader] == ["Prioritized review queue"]
    assert len(at.expander) == 3
    assert len(at.dataframe) == 3


def test_missing_bundle_file_shows_a_rebuild_message(tmp_path):
    with _app_copy(tmp_path, ["images.npz", "test_validation.parquet", "queue.parquet"]) as app_path:
        at = AppTest.from_file(str(app_path), default_timeout=120)
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "summary.json" in at.error[0].value
    assert "python scripts/build_demo_bundle.py" in at.error[0].value
