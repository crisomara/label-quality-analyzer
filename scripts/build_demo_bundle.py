"""One-time, dev-machine-only export: bundles a small, self-contained slice of the
notebook pipeline's cached artifacts into demo_assets/ so the Streamlit demo can run
without CIFAR-10, torch, or cleanlab installed at deploy time.

Run once from a fresh checkout that still has data/cache/ and data/raw/cifar10/
populated (i.e. after running notebooks 01-04 locally). Not part of the deployed
app's runtime path.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loading import load_cifar10, get_image_array  # noqa: E402

OUT_DIR = PROJECT_ROOT / "demo_assets"
QUEUE_COLS = [
    "global_id", "split", "true_label_name", "predicted_label_name",
    "margin", "cl_quality_score", "review_category", "review_priority",
]
VALIDATION_COLS = [
    "global_id", "true_label_name", "predicted_label_name", "margin",
    "cl_flagged", "gt_reviewed", "gt_confirmed_error", "gt_guessed_label_name",
]
# Every pipeline output this script reads, and the notebook that writes it.
INPUTS = {
    "data/cache/queue_df.parquet": "notebooks/03_confident_learning_qa.ipynb",
    "data/cache/qa_df.parquet": "notebooks/03_confident_learning_qa.ipynb",
    "reports/figures/04_impact_table.csv": "notebooks/04_validation_and_impact.ipynb",
}


def check_inputs(root: Path = PROJECT_ROOT) -> None:
    """Raise SystemExit naming each missing input and the notebook that writes it."""
    missing = [f"{path} (written by {notebook})" for path, notebook in INPUTS.items()
               if not (root / path).exists()]
    if missing:
        raise SystemExit(
            "Missing pipeline outputs. Run the notebooks in order first:\n  " + "\n  ".join(missing)
        )


def export_frames(queue_df: pd.DataFrame, qa_df: pd.DataFrame):
    """Return (queue_out, validation_out): the review queue and the test-set rows,
    cut down to the columns the demo reads."""
    test_df = qa_df[qa_df["split"] == "test"]
    return queue_df[QUEUE_COLS].copy(), test_df[VALIDATION_COLS].copy()


def needed_image_ids(queue_df: pd.DataFrame, qa_df: pd.DataFrame) -> list:
    """Sorted global ids of every image the demo can show: the whole review queue
    plus the reviewed test images."""
    reviewed_test = qa_df[(qa_df["split"] == "test") & qa_df["gt_reviewed"].astype(bool)]
    return sorted(set(queue_df["global_id"]) | set(reviewed_test["global_id"]))


def build_summary(queue_df: pd.DataFrame, qa_df: pd.DataFrame, impact_df: pd.DataFrame) -> dict:
    """The contents of summary.json, all computed from the pipeline outputs.

    baseline_accuracy_pct is the 5-fold out-of-fold accuracy over all images
    (predicted_label is the argmax of the out-of-fold probabilities)."""
    baseline = (qa_df["true_label"] == qa_df["predicted_label"]).mean()
    return {
        "baseline_accuracy_pct": round(100 * float(baseline), 1),
        "n_flagged": int(len(queue_df)),
        "n_total": int(len(qa_df)),
        "before_after_impact": impact_df.to_dict(orient="records"),
    }


def main():
    """Rebuild the four demo_assets/ files, overwriting them. Downloads CIFAR-10
    into data/raw/cifar10/ first if it is not there (see load_cifar10)."""
    check_inputs()
    OUT_DIR.mkdir(exist_ok=True)

    queue_df = pd.read_parquet(PROJECT_ROOT / "data/cache/queue_df.parquet")
    qa_df = pd.read_parquet(PROJECT_ROOT / "data/cache/qa_df.parquet")

    queue_out, validation_out = export_frames(queue_df, qa_df)
    queue_out.to_parquet(OUT_DIR / "queue.parquet", index=False)
    validation_out.to_parquet(OUT_DIR / "test_validation.parquet", index=False)

    needed_ids = needed_image_ids(queue_df, qa_df)
    print(f"Exporting {len(needed_ids)} images...")

    train_ds, test_ds = load_cifar10()
    id_to_ds = {}
    for gid in needed_ids:
        row = qa_df.loc[qa_df["global_id"] == gid].iloc[0]
        ds = train_ds if row["split"] == "train" else test_ds
        id_to_ds[gid] = get_image_array(ds, int(row["split_index"]))

    np.savez_compressed(OUT_DIR / "images.npz", **{str(gid): arr for gid, arr in id_to_ds.items()})

    impact_df = pd.read_csv(PROJECT_ROOT / "reports/figures/04_impact_table.csv")
    summary = build_summary(queue_df, qa_df, impact_df)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    images_size_mb = (OUT_DIR / "images.npz").stat().st_size / 1e6
    print(f"Wrote demo_assets/: images.npz ({images_size_mb:.1f} MB), "
          f"queue.parquet ({len(queue_out)} rows), "
          f"test_validation.parquet ({len(validation_out)} rows), summary.json")


if __name__ == "__main__":
    main()
