"""The validation numbers quoted in README.md, reports/case_study.md, docs/index.html
and the demo, recomputed from the committed demo_assets/. If the bundle is rebuilt
and a number moves, this fails and the prose has to be updated with it."""

import json
from pathlib import Path

import pandas as pd
import pytest
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "demo_assets"


@pytest.fixture(scope="module")
def val():
    df = pd.read_parquet(ASSETS / "test_validation.parquet")
    df["reviewed"] = df["gt_reviewed"].astype(bool)
    df["confirmed"] = df["gt_confirmed_error"].fillna(False).astype(bool) & df["reviewed"]
    df["flagged"] = df["cl_flagged"].astype(bool)
    return df


def test_precision_equals_the_base_rate_of_the_reviewed_pool(val):
    pool = val[val["reviewed"]]
    assert (len(val), len(pool), int(pool["confirmed"].sum())) == (10_000, 275, 54)
    flagged = pool[pool["flagged"]]
    tp = int(flagged["confirmed"].sum())
    assert (len(flagged), tp) == (114, 23)
    assert round(100 * tp / len(flagged), 1) == 20.2  # precision
    assert round(100 * 54 / 275, 1) == 19.6  # base rate

    # The flag marks errors and rejected candidates at nearly the same rate.
    errors, others = pool[pool["confirmed"]], pool[~pool["confirmed"]]
    assert (int(errors["flagged"].sum()), len(errors)) == (23, 54)
    assert (int(others["flagged"].sum()), len(others)) == (91, 221)

    # Picking 114 of the 275 at random gives 23 or more errors about half the time.
    assert round(hypergeom.sf(22, 275, 54, 114), 2) == 0.48


def test_recall_lift_comes_from_overlap_with_the_2021_pool(val):
    n_flagged = int(val["flagged"].sum())
    assert n_flagged == 1_119
    assert round(100 * n_flagged / len(val), 1) == 11.2
    expected_if_random = n_flagged * 54 / len(val)
    assert round(expected_if_random) == 6
    assert round(23 / expected_if_random, 1) == 3.8

    pool, rest = val[val["reviewed"]], val[~val["reviewed"]]
    assert (int(pool["flagged"].sum()), len(pool)) == (114, 275)  # 41.5%
    assert (int(rest["flagged"].sum()), len(rest)) == (1_005, 9_725)  # 10.3%
    assert round(100 * 23 / n_flagged, 1) == 2.1  # lower bound over all test flags


def test_precision_by_queue_rank_inside_the_pool(val):
    flagged = val[val["reviewed"] & val["flagged"]].sort_values("margin", ascending=False, kind="stable")
    hits = flagged["confirmed"].cumsum().to_numpy()
    assert (hits[9], hits[49], hits[113]) == (4, 15, 23)
    # 15 or more in the top 50 if the 114 were in random order: about 2%.
    assert round(hypergeom.sf(14, 114, 23, 50), 2) == 0.02

    pool = val[val["reviewed"]]
    assert round(roc_auc_score(pool["confirmed"], pool["margin"]), 2) == 0.53
    assert round(roc_auc_score(flagged["confirmed"], flagged["margin"]), 2) == 0.65


def test_confusion_pairs_and_mturk_backing(val):
    errors = val[val["confirmed"]]
    pairs = errors.apply(lambda r: frozenset([r["true_label_name"], r["gt_guessed_label_name"]]), axis=1)
    counts = pairs.value_counts()
    assert counts[frozenset(["cat", "dog"])] == 9
    assert counts[frozenset(["automobile", "truck"])] == 6
    assert counts[frozenset(["airplane", "ship"])] == 5
    assert counts[frozenset(["cat", "deer"])] == 5
    hypothesized = [frozenset(p) for p in (["cat", "dog"], ["automobile", "truck"], ["deer", "horse"], ["airplane", "bird"])]
    assert int(pairs.isin(hypothesized).sum()) == 18

    # The replacement label is cleanlab's 2021 guess; an MTurk majority backs it for 18 of 54.
    records = json.loads((ROOT / "data/raw/label_errors_ground_truth/cifar10_mturk.json").read_text())
    confirmed = [r for r in records if r["mturk"]["given"] < 3]
    assert len(confirmed) == 54
    assert sum(r["mturk"]["guessed"] >= 3 for r in confirmed) == 18
    # The other 36: no answer has a majority (32), or a majority says neither (4).
    assert sum(max(r["mturk"].values()) < 3 for r in confirmed) == 32
    assert sum(r["mturk"]["neither"] >= 3 for r in confirmed) == 4
    # Counting "both" votes as support for the suggested label.
    assert sum(r["mturk"]["guessed"] + r["mturk"]["both"] >= 3 for r in confirmed) == 33


def test_review_queue_has_one_category():
    queue = pd.read_parquet(ASSETS / "queue.parquet")
    assert queue["review_category"].unique().tolist() == ["likely_mislabel"]
    assert round(float(queue["margin"].min()), 2) == 0.32


def test_before_after_table(val):
    summary = json.loads((ASSETS / "summary.json").read_text())
    impact = pd.DataFrame(summary["before_after_impact"]).set_index("k_corrected")
    n_clean = int((val["reviewed"] & ~val["confirmed"]).sum())
    assert n_clean == 221
    clean = (impact["acc_on_clean_eval_subset"] * n_clean).round().astype(int)
    assert (clean[0], clean[1000], clean[5320]) == (102, 99, 124)
    full = impact["acc_on_corrected_full_test"]
    assert (full[0], full[1000], full[5320]) == (0.8234, 0.8326, 0.8683)


def test_withdrawn_wording_is_gone():
    withdrawn = [
        "real negative result",  # the near-duplicate check is same-label only
        "needle in a",  # precision is measured in a pool with a 19.6% base rate
        "MTurk-guessed",  # the replacement label is cleanlab's 2021 guess
        "confirmed-clean",  # the 221 images are reviewed images whose label was kept
        "well-calibrated",  # calibration was never measured
        "Confidence Trap",  # framed the withdrawn "better classifier catches fewer" reading
        "dominate even more sharply",
    ]
    files = ["README.md", "app.py", "reports/case_study.md", "docs/index.html", *sorted(
        str(p.relative_to(ROOT)) for p in (ROOT / "notebooks").glob("*.ipynb"))]
    found = [(f, w) for f in files for w in withdrawn if w in (ROOT / f).read_text(encoding="utf-8")]
    assert not found, found


def test_demo_shows_the_base_rate_next_to_the_precision():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Precision (reviewed pool)"] == "20.2%"
    assert metrics["Base rate (reviewed pool)"] == "19.6%"
    captions = " ".join(c.value for c in at.caption)
    assert "didn't move accuracy" not in captions
    assert "no control arm" in captions
    assert "86.8% on the full test set and 56.1% on the 221-image subset" in captions
    # The info box explains precision with the pool's base rate, not the 0.5%
    # whole-test-set error rate (precision is never measured outside the pool).
    info = " ".join(i.value for i in at.info)
    assert "needle" not in info and "0.5%" not in info
    assert "275 reviewed images, where 19.6% are confirmed errors" in info
    chart_specs = "".join(c.proto.spec for c in at.get("plotly_chart"))
    assert "suggested by cleanlab" in chart_specs
    assert "MTurk-guessed" not in chart_specs


def test_summary_holds_only_computed_values():
    summary = json.loads((ASSETS / "summary.json").read_text())
    # README.md, docs/index.html and the demo quote the 5-fold CV baseline as 82.9%.
    assert summary["baseline_accuracy_pct"] == 82.9
    assert (summary["n_flagged"], summary["n_total"]) == (6_439, 60_000)
    assert set(summary) == {"baseline_accuracy_pct", "n_flagged", "n_total", "before_after_impact"}


def test_per_class_accuracy_ranking(val):
    # The demo's classifier caption calls this the animal-vs-vehicle split.
    correct = val["true_label_name"] == val["predicted_label_name"]
    acc = (100 * correct.groupby(val["true_label_name"]).mean()).round(1).sort_values()
    assert list(acc.index[:2]) == ["cat", "dog"]
    assert list(acc.index[-2:]) == ["ship", "automobile"]
    assert (acc["cat"], acc["dog"], acc["automobile"], acc["ship"]) == (69.5, 75.7, 89.5, 88.2)


def test_demo_and_pages_copy_has_no_em_dashes():
    files = ["app.py", "src/demo_logic.py", "docs/index.html"]
    found = [(f, w) for f in files for w in ("—", "&mdash;") if w in (ROOT / f).read_text(encoding="utf-8")]
    assert not found, found
