"""The pandas side of the Streamlit demo (app.py), kept free of Streamlit so it can
be unit-tested on its own.

Every function here reads the bundled demo frames (demo_assets/queue.parquet and
demo_assets/test_validation.parquet) and returns plain numbers, frames or text.
"""
import pandas as pd

SORT_BY_MARGIN = "Confidence gap (margin)"
SORT_BY_QUALITY = "Quality score (worst first)"
SORT_OPTIONS = [SORT_BY_MARGIN, SORT_BY_QUALITY]
SPLIT_OPTIONS = ["all", "train", "test"]


def safe_ratio(numerator, denominator) -> float:
    """numerator / denominator as a float, or NaN when the denominator is zero."""
    return float(numerator) / float(denominator) if denominator else float("nan")


def ground_truth_masks(df: pd.DataFrame):
    """Return (reviewed, confirmed, flagged) boolean Series for a validation frame.

    reviewed: the image is in the 2021 MTurk-reviewed pool.
    confirmed: reviewed and an MTurk majority rejected the given label. Missing
        values (never reviewed) count as not confirmed.
    flagged: this pipeline's confident-learning flag.
    """
    reviewed = df["gt_reviewed"].astype(bool)
    confirmed = df["gt_confirmed_error"].fillna(False).astype(bool) & reviewed
    flagged = df["cl_flagged"].astype(bool)
    return reviewed, confirmed, flagged


def precision_recall(df: pd.DataFrame) -> dict:
    """Precision inside the reviewed pool and recall over the confirmed errors.

    Keys: precision, recall (floats, NaN when undefined), n_flagged_in_pool
    (flagged reviewed images), n_hits (flagged confirmed errors) and n_confirmed.
    """
    reviewed, confirmed, flagged = ground_truth_masks(df)
    n_flagged_in_pool = int((reviewed & flagged).sum())
    n_hits = int((confirmed & flagged).sum())
    n_confirmed = int(confirmed.sum())
    return {
        "precision": safe_ratio(n_hits, n_flagged_in_pool),
        "recall": safe_ratio(n_hits, n_confirmed),
        "n_flagged_in_pool": n_flagged_in_pool,
        "n_hits": n_hits,
        "n_confirmed": n_confirmed,
    }


def pool_stats(df: pd.DataFrame) -> dict:
    """What the precision has to be compared with: the reviewed pool's base rate,
    the flag rate among rejected candidates, and how much more often the pipeline
    flags pool images than other test images."""
    reviewed, confirmed, flagged = ground_truth_masks(df)
    rejected = reviewed & ~confirmed
    n_reviewed = int(reviewed.sum())
    n_confirmed = int(confirmed.sum())
    flag_rate_test = safe_ratio(flagged.sum(), len(df))
    return {
        "n_reviewed": n_reviewed,
        "n_confirmed": n_confirmed,
        "base_rate": safe_ratio(n_confirmed, n_reviewed),
        "flag_rate_rejected": safe_ratio((flagged & rejected).sum(), rejected.sum()),
        "n_flagged": int(flagged.sum()),
        "flag_rate_test": flag_rate_test,
        "expected_if_random": flag_rate_test * n_confirmed,
        "flag_rate_pool": safe_ratio((flagged & reviewed).sum(), n_reviewed),
        "flag_rate_outside_pool": safe_ratio((flagged & ~reviewed).sum(), (~reviewed).sum()),
    }


def classifier_accuracy(df: pd.DataFrame) -> dict:
    """The baseline classifier's accuracy on the bundled test slice.

    Keys: overall (float), n_correct, n_total and per_class, a frame with columns
    true_label_name and accuracy sorted from the hardest class to the easiest.
    """
    correct = df["true_label_name"] == df["predicted_label_name"]
    per_class = (
        pd.DataFrame({"true_label_name": df["true_label_name"], "correct": correct})
        .groupby("true_label_name")["correct"].mean()
        .sort_values(kind="stable")
        .reset_index()
        .rename(columns={"correct": "accuracy"})
    )
    return {
        "overall": safe_ratio(correct.sum(), len(df)),
        "n_correct": int(correct.sum()),
        "n_total": len(df),
        "per_class": per_class,
    }


def class_extremes(per_class: pd.DataFrame, n: int = 2):
    """Return (hardest, easiest): lists of (class name, accuracy) pairs, the n
    lowest in ascending order and the n highest in descending order."""
    ranked = per_class.sort_values("accuracy", kind="stable")
    hardest = list(ranked.head(n).itertuples(index=False, name=None))
    easiest = list(ranked.tail(n).iloc[::-1].itertuples(index=False, name=None))
    return hardest, easiest


def comparison_k(ks):
    """The largest K above zero and below the full queue, which the retraining
    caption compares with K = 0, or None when the table has no such K."""
    ks = sorted(int(k) for k in ks)
    inner = [k for k in ks[:-1] if k > 0]
    return inner[-1] if inner else None


def apply_filters(queue_df: pd.DataFrame, classes=(), categories=(), split="all",
                  sort_by=SORT_BY_MARGIN) -> pd.DataFrame:
    """The review queue narrowed to the chosen given labels, review categories and
    split (empty selections and "all" keep everything), sorted by confidence gap
    (largest first) or by quality score (worst first)."""
    filtered = queue_df
    if classes:
        filtered = filtered[filtered["true_label_name"].isin(classes)]
    if categories:
        filtered = filtered[filtered["review_category"].isin(categories)]
    if split != "all":
        filtered = filtered[filtered["split"] == split]
    if sort_by == SORT_BY_MARGIN:
        return filtered.sort_values("margin", ascending=False)
    return filtered.sort_values("cl_quality_score", ascending=True)


def page_count(n_rows: int, page_size: int) -> int:
    """Number of pages needed for n_rows, never less than one."""
    return max(1, -(-n_rows // page_size))


def ground_truth_text(row, val_df: pd.DataFrame) -> str:
    """The detail panel's one-line ground-truth verdict for a review-queue row:
    the MTurk verdict for a reviewed image, otherwise why there is none."""
    gt_row = val_df[val_df["global_id"] == row["global_id"]]
    if len(gt_row) and bool(gt_row.iloc[0]["gt_reviewed"]):
        if bool(gt_row.iloc[0]["gt_confirmed_error"]):
            return "**Ground truth (MTurk-verified):** Confirmed label error"
        return "**Ground truth (MTurk-verified):** Not a confirmed error"
    if row["split"] == "test":
        n_reviewed = int(val_df["gt_reviewed"].sum())
        return (
            "**Ground truth:** none. This test image is not among the "
            f"{n_reviewed:,} test images that MTurk workers reviewed."
        )
    return "**Ground truth:** none. Only test images were reviewed (train-set image)."
