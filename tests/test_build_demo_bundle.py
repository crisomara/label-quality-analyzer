"""scripts/build_demo_bundle.py's pure parts, on a tiny stand-in for qa_df."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def bundle():
    spec = importlib.util.spec_from_file_location("_build_demo_bundle", ROOT / "scripts" / "build_demo_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _qa_df():
    return pd.DataFrame({
        "global_id": [0, 1, 2, 3],
        "split": ["train", "train", "test", "test"],
        "split_index": [0, 1, 0, 1],
        "true_label": [3, 5, 1, 8],
        "predicted_label": [3, 3, 1, 9],
        "true_label_name": ["cat", "dog", "automobile", "ship"],
        "predicted_label_name": ["cat", "cat", "automobile", "truck"],
        "margin": [0.0, 0.6, 0.0, 0.4],
        "cl_quality_score": [0.9, 0.1, 0.8, 0.3],
        "cl_flagged": [False, True, False, True],
        "gt_reviewed": [False, False, True, False],
        "gt_confirmed_error": [pd.NA, pd.NA, False, pd.NA],
        "gt_guessed_label_name": [pd.NA, pd.NA, "truck", pd.NA],
    })


def _queue_df():
    qa = _qa_df()
    return qa[qa["cl_flagged"]].assign(review_category="likely_mislabel", review_priority=[1, 2])


def test_build_summary_computes_every_value(bundle):
    impact = pd.DataFrame({"k_corrected": [0, 1], "acc_on_clean_eval_subset": [0.5, 0.6],
                           "acc_on_corrected_full_test": [0.8, 0.9]})
    summary = bundle.build_summary(_queue_df(), _qa_df(), impact)
    assert summary == {
        "baseline_accuracy_pct": 50.0,  # 2 of 4 predictions match the given label
        "n_flagged": 2,
        "n_total": 4,
        "before_after_impact": impact.to_dict(orient="records"),
    }


def test_export_frames_and_image_ids(bundle):
    queue_out, validation_out = bundle.export_frames(_queue_df(), _qa_df())
    assert list(queue_out.columns) == bundle.QUEUE_COLS
    assert list(validation_out.columns) == bundle.VALIDATION_COLS
    assert validation_out["global_id"].tolist() == [2, 3]
    # The whole queue (1, 3) plus the reviewed test image (2).
    assert bundle.needed_image_ids(_queue_df(), _qa_df()) == [1, 2, 3]


def test_missing_inputs_name_the_notebook_to_run(bundle, tmp_path):
    with pytest.raises(SystemExit) as exc:
        bundle.check_inputs(tmp_path)
    message = str(exc.value)
    assert "data/cache/qa_df.parquet (written by notebooks/03_confident_learning_qa.ipynb)" in message
    assert "notebooks/04_validation_and_impact.ipynb" in message

    for path in bundle.INPUTS:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    bundle.check_inputs(tmp_path)  # nothing missing, no exit
