"""SQLite recordkeeping for the label-quality audit.

Schema
------
images            one row per CIFAR-10 image (60,000 rows): true label, model
                   prediction, confidence metrics, confident-learning flag, and
                   (for the 10,000 test-set images) the published ground-truth
                   review status from cleanlab/label-errors.
review_queue       the prioritized subset of `images` flagged by confident
                   learning, ranked by confidence gap, with a review category.
near_duplicates    pairs of images whose frozen embeddings are near-identical
                   (candidate duplicate images within the same class).
"""
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    global_id             INTEGER PRIMARY KEY,
    split                 TEXT NOT NULL,
    split_index           INTEGER NOT NULL,
    true_label            INTEGER NOT NULL,
    true_label_name       TEXT NOT NULL,
    predicted_label       INTEGER NOT NULL,
    predicted_label_name  TEXT NOT NULL,
    pred_prob_true_label  REAL NOT NULL,
    pred_prob_max         REAL NOT NULL,
    margin                REAL NOT NULL,
    cl_flagged            INTEGER NOT NULL,
    cl_quality_score       REAL NOT NULL,
    gt_reviewed           INTEGER NOT NULL,
    gt_confirmed_error    INTEGER,
    gt_mturk_given_votes  INTEGER,
    gt_guessed_label      INTEGER,
    gt_guessed_label_name TEXT
);

CREATE TABLE IF NOT EXISTS review_queue (
    review_priority   INTEGER PRIMARY KEY,
    global_id         INTEGER NOT NULL REFERENCES images(global_id),
    review_category   TEXT NOT NULL,
    margin            REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS near_duplicates (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    global_id_a         INTEGER NOT NULL REFERENCES images(global_id),
    global_id_b         INTEGER NOT NULL REFERENCES images(global_id),
    class_label         INTEGER NOT NULL,
    cosine_similarity   REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_images_flagged ON images(cl_flagged);
CREATE INDEX IF NOT EXISTS idx_images_split ON images(split);
CREATE INDEX IF NOT EXISTS idx_images_true_label ON images(true_label);
"""


IMAGE_COLS = [
    "global_id", "split", "split_index", "true_label", "true_label_name",
    "predicted_label", "predicted_label_name", "pred_prob_true_label",
    "pred_prob_max", "margin", "cl_flagged", "cl_quality_score",
    "gt_reviewed", "gt_confirmed_error", "gt_mturk_given_votes",
    "gt_guessed_label", "gt_guessed_label_name",
]
QUEUE_COLS = ["review_priority", "global_id", "review_category", "margin"]
DUPLICATE_COLS = ["global_id_a", "global_id_b", "class_label", "cosine_similarity"]


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open (creating it if needed) the SQLite file at db_path with foreign keys
    enforced, and create any missing tables and indexes."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def _rows(df: pd.DataFrame, cols: list) -> list:
    """df[cols] as tuples of plain Python values that sqlite3 can bind: numpy
    scalars unwrapped, every missing value (NaN, None, pd.NA) as None. Booleans
    are stored as 0/1."""
    return [
        tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row)
        for row in df[cols].itertuples(index=False, name=None)
    ]


def _insert(conn: sqlite3.Connection, table: str, cols: list, df: pd.DataFrame) -> None:
    placeholders = ", ".join("?" for _ in cols)
    conn.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})", _rows(df, cols))


def load_all(conn: sqlite3.Connection, images_df: pd.DataFrame, queue_df: pd.DataFrame,
             dup_df: pd.DataFrame) -> None:
    """Replace the contents of all three tables in a single transaction.

    Deletes every existing row (children first, so the foreign keys hold at each
    step), then inserts the images before the queue and duplicate rows that
    reference them. Any error, including a queue or duplicate row whose global_id
    is not in images_df (sqlite3.IntegrityError), rolls the whole load back and
    leaves the previous contents in place.
    """
    with conn:
        conn.execute("DELETE FROM near_duplicates")
        conn.execute("DELETE FROM review_queue")
        conn.execute("DELETE FROM images")
        _insert(conn, "images", IMAGE_COLS, images_df)
        _insert(conn, "review_queue", QUEUE_COLS, queue_df)
        if len(dup_df):
            _insert(conn, "near_duplicates", DUPLICATE_COLS, dup_df)
