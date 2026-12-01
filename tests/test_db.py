import sqlite3

import pandas as pd
import pytest

from src.db import get_connection, load_all


def _images_df():
    return pd.DataFrame(
        {
            "global_id": [0, 1],
            "split": ["train", "test"],
            "split_index": [0, 0],
            "true_label": [3, 5],
            "true_label_name": ["cat", "dog"],
            "predicted_label": [3, 3],
            "predicted_label_name": ["cat", "cat"],
            "pred_prob_true_label": [0.9, 0.1],
            "pred_prob_max": [0.9, 0.8],
            "margin": [0.0, 0.7],
            "cl_flagged": [False, True],
            "cl_quality_score": [0.9, 0.1],
            "gt_reviewed": [False, True],
            "gt_confirmed_error": [pd.NA, True],
            "gt_mturk_given_votes": [pd.NA, 1],
            "gt_guessed_label": [pd.NA, 3],
            "gt_guessed_label_name": [pd.NA, "cat"],
        }
    )


def _queue_df(global_ids=(1,)):
    return pd.DataFrame({
        "review_priority": range(1, len(global_ids) + 1),
        "global_id": list(global_ids),
        "review_category": ["likely_mislabel"] * len(global_ids),
        "margin": [0.7] * len(global_ids),
    })


def _no_duplicates():
    return pd.DataFrame(columns=["global_id_a", "global_id_b", "class_label", "cosine_similarity"])


def _one_duplicate():
    return pd.DataFrame({"global_id_a": [0], "global_id_b": [1], "class_label": [3], "cosine_similarity": [0.999]})


def test_round_trip_and_idempotent_reload(tmp_path):
    conn = get_connection(tmp_path / "lq.db")
    load_all(conn, _images_df(), _queue_df(), _one_duplicate())
    # A second load replaces every table, never duplicates, even with child rows present.
    load_all(conn, _images_df(), _queue_df(), _one_duplicate())

    rows = conn.execute(
        "SELECT global_id, cl_flagged, gt_reviewed, gt_confirmed_error, gt_mturk_given_votes "
        "FROM images ORDER BY global_id"
    ).fetchall()
    assert rows == [(0, 0, 0, None, None), (1, 1, 1, 1, 1)]
    assert conn.execute("SELECT COUNT(*) FROM review_queue").fetchone() == (1,)
    assert conn.execute("SELECT COUNT(*) FROM near_duplicates").fetchone() == (1,)


def test_nullable_dtypes_round_trip(tmp_path):
    images = _images_df().astype(
        {"gt_confirmed_error": "boolean", "gt_mturk_given_votes": "Int64", "gt_guessed_label": "Int64"}
    )
    conn = get_connection(tmp_path / "lq.db")
    load_all(conn, images, _queue_df(), _no_duplicates())
    rows = conn.execute(
        "SELECT gt_confirmed_error, gt_mturk_given_votes, gt_guessed_label FROM images ORDER BY global_id"
    ).fetchall()
    assert rows == [(None, None, None), (1, 1, 3)]


def test_review_queue_joins_images(tmp_path):
    conn = get_connection(tmp_path / "lq.db")
    load_all(conn, _images_df(), _queue_df(), _no_duplicates())

    joined = conn.execute(
        "SELECT q.review_priority, i.true_label_name FROM review_queue q JOIN images i USING (global_id)"
    ).fetchall()
    assert joined == [(1, "dog")]
    assert conn.execute("SELECT COUNT(*) FROM near_duplicates").fetchone() == (0,)


def test_foreign_keys_are_enforced_and_a_bad_load_rolls_back(tmp_path):
    conn = get_connection(tmp_path / "lq.db")
    assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)
    load_all(conn, _images_df(), _queue_df(), _one_duplicate())

    with pytest.raises(sqlite3.IntegrityError):
        load_all(conn, _images_df(), _queue_df(global_ids=(1, 99)), _no_duplicates())

    # The failed load changed nothing.
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone() == (2,)
    assert conn.execute("SELECT global_id FROM review_queue").fetchall() == [(1,)]
    assert conn.execute("SELECT COUNT(*) FROM near_duplicates").fetchone() == (1,)
