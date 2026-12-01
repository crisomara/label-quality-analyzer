"""src/demo_logic.py: the demo's numbers and text, without Streamlit."""

import math
from pathlib import Path

import pandas as pd
import pytest

from src.demo_logic import (
    SORT_BY_QUALITY,
    apply_filters,
    class_extremes,
    classifier_accuracy,
    comparison_k,
    ground_truth_text,
    page_count,
    pool_stats,
    precision_recall,
    safe_ratio,
)

ASSETS = Path(__file__).resolve().parent.parent / "demo_assets"


@pytest.fixture(scope="module")
def val():
    return pd.read_parquet(ASSETS / "test_validation.parquet")


@pytest.fixture(scope="module")
def queue():
    return pd.read_parquet(ASSETS / "queue.parquet")


def test_precision_recall_and_pool_stats_on_the_bundle(val):
    pr = precision_recall(val)
    assert (pr["n_hits"], pr["n_flagged_in_pool"], pr["n_confirmed"]) == (23, 114, 54)
    assert round(100 * pr["precision"], 1) == 20.2
    assert round(100 * pr["recall"], 1) == 42.6
    pool = pool_stats(val)
    assert (pool["n_reviewed"], pool["n_confirmed"], pool["n_flagged"]) == (275, 54, 1_119)
    assert round(100 * pool["base_rate"], 1) == 19.6
    assert round(pool["expected_if_random"]) == 6


def test_empty_pool_gives_nan_not_an_error():
    empty = pd.DataFrame({"gt_reviewed": [False], "gt_confirmed_error": [None], "cl_flagged": [True]})
    assert math.isnan(safe_ratio(1, 0))
    assert math.isnan(precision_recall(empty)["precision"])
    assert math.isnan(pool_stats(empty)["base_rate"])


def test_unreviewed_rows_never_count_as_confirmed():
    df = pd.DataFrame({"gt_reviewed": [False, True], "gt_confirmed_error": [True, True], "cl_flagged": [True, True]})
    assert precision_recall(df)["n_confirmed"] == 1


def test_classifier_accuracy_and_class_extremes(val):
    acc = classifier_accuracy(val)
    assert (acc["n_correct"], acc["n_total"]) == (8_234, 10_000)
    hardest, easiest = class_extremes(acc["per_class"])
    assert [(c, round(100 * a, 1)) for c, a in hardest] == [("cat", 69.5), ("dog", 75.7)]
    assert [(c, round(100 * a, 1)) for c, a in easiest] == [("automobile", 89.5), ("ship", 88.2)]


def test_comparison_k():
    assert comparison_k([0, 50, 100, 250, 500, 1000, 5320]) == 1000
    assert comparison_k([0, 50, 120]) == 50  # a rebuild with a short queue
    assert comparison_k([0, 300]) is None


def test_apply_filters(queue):
    out = apply_filters(queue, classes=("cat", "dog"), split="test")
    assert len(out) and set(out["true_label_name"]) == {"cat", "dog"} and set(out["split"]) == {"test"}
    assert out["margin"].is_monotonic_decreasing
    worst_first = apply_filters(queue, sort_by=SORT_BY_QUALITY)
    assert len(worst_first) == len(queue) and worst_first["cl_quality_score"].is_monotonic_increasing
    assert apply_filters(queue, categories=("no such category",)).empty


def test_page_count():
    assert [page_count(n, 18) for n in (0, 1, 18, 19, 6_439)] == [1, 1, 1, 2, 358]


def test_ground_truth_text_covers_all_three_cases(val, queue):
    reviewed = val[val["gt_reviewed"]]
    confirmed_id = int(reviewed.loc[reviewed["gt_confirmed_error"].astype(bool), "global_id"].iloc[0])
    rejected_id = int(reviewed.loc[~reviewed["gt_confirmed_error"].astype(bool), "global_id"].iloc[0])

    def row(gid, split="test"):
        return pd.Series({"global_id": gid, "split": split})

    assert ground_truth_text(row(confirmed_id), val).endswith("Confirmed label error")
    assert ground_truth_text(row(rejected_id), val).endswith("Not a confirmed error")
    unreviewed_test = int(val.loc[~val["gt_reviewed"], "global_id"].iloc[0])
    assert "not among the 275 test images" in ground_truth_text(row(unreviewed_test), val)
    train_id = int(queue.loc[queue["split"] == "train", "global_id"].iloc[0])
    assert "train-set image" in ground_truth_text(row(train_id, "train"), val)
