# Label Quality Analyzer

[![CI](https://github.com/crisomara/label-quality-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/crisomara/label-quality-analyzer/actions/workflows/ci.yml)
[![Security](https://github.com/crisomara/label-quality-analyzer/actions/workflows/security.yml/badge.svg)](https://github.com/crisomara/label-quality-analyzer/actions/workflows/security.yml)

A confident-learning QA pipeline that flags likely mislabeled CIFAR-10 images and
scores its own output against a published, human-verified answer key — a case study
in whether an automated data-quality process can actually be trusted, not just
whether it *looks* like it works.

**The question:** how do you know if your training data's labels are actually
correct, and can you trust an automated QA process to catch the bad ones?

📄 **[Read the case study](reports/case_study.md)**: full methodology and results, including the parts that didn't go as expected
🖥️ **[Live demo](https://label-quality-analyzer.streamlit.app/)**: browse the flagged review queue image by image and see precision, recall and the base rate computed live against the published ground truth

## Results

Ground truth exists only for the 275 test images that the original 2021 cleanlab run
flagged and sent to five Mechanical Turk workers each; 54 of them are confirmed errors.

| Metric | Value | Definition |
|---|---|---|
| **Recall** (of all known errors) | **42.6%** (23/54) | of the 54 published, human-confirmed label errors, how many this pipeline also flagged |
| Test images flagged | 11.2% (1,119/10,000) | flagging that many test images at random would catch about 6 of the 54 |
| **Precision** (within the reviewed pool) | **20.2%** (23/114) | of the flagged test images that have ground truth, how many are confirmed errors |
| **Base rate** (reviewed pool) | **19.6%** (54/275) | share of confirmed errors among all 275 reviewed images: the precision a random pick from the pool would get |
| Baseline classifier accuracy | 82.9% | 5-fold cross-validated logistic regression on frozen MobileNetV2 embeddings |
| Images flagged | 6,439 / 60,000 (10.7%) | `cleanlab` confident learning, full CIFAR-10 (train + test) |

The validation numbers are recomputed from `demo_assets/test_validation.parquet` and
`demo_assets/summary.json` by `tests/test_claims.py`, which fails if any of them stops
matching.

**Headline findings:**
- **Inside the reviewed pool, the flag does no better than chance.** The precision
  of 20.2% is the same as the pool's base rate of 19.6%. The pipeline flags 42.6% of
  the confirmed errors (23/54) and 41.2% of the candidates that MTurk workers rejected
  (91/221), so it does not tell the two apart. Picking 114 of the 275 images at random
  gives 23 or more errors about half the time (P = 0.48, hypergeometric). The queue
  ranking does a little better among the flagged pool images (4 of the top 10 and 15
  of the top 50 are errors), but on counts this small that is a lead, not a result.
- **Across the whole test set, the flags do find known errors, mostly by agreeing
  with the 2021 run.** The pipeline flags 11.2% of test images and catches 42.6% of
  the known errors, about 3.8 times what random flagging would catch. That lift comes
  from overlap with the 2021 candidate pool: the pipeline flags 41.5% of those 275
  images (114) but 10.3% of the other test images (1,005 of 9,725). More than half of
  the known errors (31 of 54) are still missed.
- **The precision of the 1,005 flags outside the pool is unknown.** Nobody reviewed
  those images. The only firm bound over all 1,119 test flags is 2.1% (23/1,119); the
  true figure could be much higher, since some of those flags may be errors the 2021
  run missed.
- **The correction experiment is self-training without a control.** It overwrites
  the top-K flagged training labels with the model's own predictions and refits once.
  Up to K = 1,000, accuracy on 221 reviewed test images whose label MTurk workers kept
  stays within its noise (46.2% at K = 0, 44.8% at K = 1,000, standard error about 3.4
  points), while accuracy on the full test set rises from 82.3% to 83.3%. Relabelling
  all 5,320 flagged training images gives 56.1% on the 221-image subset and 86.8% on
  the full test set. With one run and no control arm (dropping the flagged rows, or
  relabelling random rows), this cannot show whether the gain comes from fixing real
  label errors or from making the labels agree with the model.
- **An earlier, less accurate run flagged more and so caught more.** A 32x32 run
  (58.5% baseline accuracy; its outputs are not in this repo) flagged 29.4% of the
  dataset and caught 34 of the 54 known errors. Inside the reviewed pool its precision
  (34/163, 20.9%) was also at the base rate, so neither run separates real errors from
  rejected candidates; the 32x32 run simply flagged more of the pool (163 of 275,
  against 114).
- **Confusable classes account for a third of the confirmed errors.** Cat/dog (9 of
  54, both directions) and automobile/truck (6) are the two largest pairs, and the
  four pairs hypothesized up front (cat/dog, automobile/truck, deer/horse,
  airplane/bird) cover 18 of the 54. An unhypothesized pair ties for third with
  cat/deer: airplane/ship (5), possibly because both classes are photographed
  against open sky or water. These pairs use the replacement label that cleanlab's
  2021 run suggested, which an MTurk majority picked in only some of the 54 cases.

## Architecture

```mermaid
flowchart LR
    A[CIFAR-10\ntorchvision, 60k images] --> C[Frozen MobileNetV2\n128x128 resize, 1280-d embeddings]
    B[cleanlab/label-errors\nMTurk ground truth] --> D[01_data_audit\nindex-alignment check]
    A --> D
    C --> E[5-fold CV logistic regression\nout-of-fold pred_probs]
    E --> F[cleanlab confident learning\nflag likely mislabels]
    F --> G[(label_quality.db\nSQLite)]
    D --> G
    G --> H[SQL validation\nprecision/recall vs. ground truth]
    G --> I[Review queue\nranked by confidence gap]
    G --> J[Before/after impact\nsimulated correction]
```

The analysis pipeline itself is entirely notebook-driven (`notebooks/01` through
`04`) — this is a QA/analysis case study, not a deployed prediction service.
`src/` holds the reusable loading, embedding-extraction, confident-learning, and
database code every notebook imports, so the same logic isn't copy-pasted across
notebooks. `app.py` is a separate, lightweight Streamlit demo that lets a visitor
browse the pipeline's output (the review queue and validation results) without
running any of the above themselves — see [Live demo](#live-demo) below.

## Data

- **CIFAR-10** (60,000 32x32 images, 10 classes): `torchvision.datasets.CIFAR10`,
  ~170MB, gitignored (`data/raw/cifar10/`). The loader in `src/data_loading.py` downloads
  it into that folder the first time notebook 01 runs and reuses the files after that.
- **[`cleanlab/label-errors`](https://github.com/cleanlab/label-errors)**: the
  published, human-verified ground truth for CIFAR-10's test set — 275
  MTurk-reviewed candidate errors, 54 confirmed. Small (~110KB total) and
  committed directly at `data/raw/label_errors_ground_truth/` since it's the
  project's answer key, not bulk data.
- **Why CIFAR-10 over a more original dataset:** it's one of the only datasets with
  an independent, peer-reviewed, human-verified label-error answer key already
  published. Verifiability was chosen over novelty — see the case study's "the
  data" section for the full reasoning.

## Structure
```
notebooks/
  01_data_audit.ipynb              # load CIFAR-10 + ground truth, index-alignment check, class distributions
  02_embeddings_and_baseline.ipynb # frozen MobileNetV2 embeddings, resize diagnostic, cross-validated baseline
  03_confident_learning_qa.ipynb   # cleanlab flagging, near-duplicate + low-confidence checks, review queue, SQLite load
  04_validation_and_impact.ipynb   # SQL precision/recall vs. ground truth, confusion analysis, before/after impact
src/
  data_loading.py    # CIFAR-10 + ground truth loading, index alignment
  embeddings.py       # frozen MobileNetV2 embedding extraction
  qa.py               # cross-validated classifier, cleanlab wrapper, near-duplicates, review queue
  db.py                # SQLite schema + load helpers
data/
  raw/cifar10/                     # CIFAR-10, downloaded on the first run (see Data), gitignored
  raw/label_errors_ground_truth/   # published corrected labels, committed
  label_quality.db                 # SQLite, gitignored (regenerated by notebooks 03-04)
  cache/                           # intermediate parquet/npy artifacts between notebooks, gitignored
reports/
  case_study.md      # full technical writeup
  figures/           # every chart, exported from the notebooks
requirements.txt
```

## The database

`data/label_quality.db` (SQLite, regenerated by notebook 03, gitignored) has three
tables:

- **`images`** — one row per CIFAR-10 image (60,000 rows): true label, model
  prediction, confidence metrics, the confident-learning flag, and (for the 10,000
  test images) the published ground-truth review status.
- **`review_queue`** — the prioritized subset flagged by confident learning
  (6,439 rows), ranked by confidence gap, with a review category
  (`likely_mislabel` / `ambiguous` / `duplicate`) — the actual deliverable a QA
  analyst would hand to a labeling team. In this run all 6,439 rows are
  `likely_mislabel`: no flagged image has a confidence gap below the 0.15
  `ambiguous` cut-off (the smallest is 0.32), and the duplicate check found no pairs.
- **`near_duplicates`** — candidate duplicate image pairs from embedding cosine
  similarity. It is empty: the check compares only images that share a label, at a
  single threshold (0.995), so it would miss a copy filed under a different label. Treat
  the empty table as a limited check, not as evidence that CIFAR-10 has no duplicates.

Notebook 04's precision/recall and confusion-pair analysis runs as real SQL queries
against this database (`pd.read_sql_query` with `GROUP BY`/`CASE WHEN` aggregation),
not pandas groupbys — see `notebooks/04_validation_and_impact.ipynb`.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

CPU-only by design — `requirements.txt` installs `torch`/`torchvision` from the
CPU wheel index. No GPU, no CUDA required. Before committing to the embeddings
approach, a bare CPU-only torch install was verified end-to-end (import, tensor
ops, a full forward pass through pretrained MobileNetV2) in a fresh venv, to avoid
repeating an out-of-memory crash hit during an earlier project's end-to-end CNN
training.

Run the notebooks in order (`01` through `04`) to reproduce everything from
scratch; each depends on cached artifacts (`data/cache/`) or the SQLite database
from the ones before it. Notebook 02 is the slow one — extracting frozen
embeddings for 60,000 images and cross-validating a classifier takes roughly
20 minutes on CPU; the rest run in a few minutes each.

## Live demo

`app.py` is a Streamlit app for browsing the pipeline's output interactively:
filter the 6,439-image review queue by class or split, inspect any flagged image
against the model's prediction and the published ground truth, and see the
validation numbers and the confusion-pair chart, computed in the app from a bundled
slice of the pipeline's real output. The before/after-correction chart is read from
the notebook 04 results stored in `demo_assets/summary.json`. (The review-category
filter only appears when the queue holds more than one category; in this run it holds
one.)

It does **not** need CIFAR-10, torch, or cleanlab at runtime. It reads a small
(~20MB) precomputed bundle at `demo_assets/` (images, the review queue, and the
ground-truth join needed for validation), built once from the notebook pipeline's
cached artifacts by `scripts/build_demo_bundle.py` and committed to the repo.

Run it locally:

```
streamlit run app.py
```

To regenerate `demo_assets/` after re-running the notebooks (e.g. new embeddings
or a different classifier):

```
python scripts/build_demo_bundle.py
```

(requires `data/cache/` and `data/raw/cifar10/` populated — i.e. notebooks 01-03
already run.)

**Deployed at [label-quality-analyzer.streamlit.app](https://label-quality-analyzer.streamlit.app/)** via Streamlit Community Cloud, pointed at this repo's `master` branch with main file `app.py`. `demo_assets/` is already committed so no extra setup was needed on the hosting side.

## CI

GitHub Actions runs on every push and pull request. The notebooks are never executed in CI (they download CIFAR-10 and extract 60,000 CNN embeddings).

- **CI** (`ci.yml`): ruff over the code and notebooks (`ruff.toml`); nbformat schema validation of every notebook with sizes in the job summary; pytest with coverage for `src/qa.py` and `src/db.py`, a consistency check of `demo_assets/`, and a Streamlit `AppTest` smoke test that renders `app.py`; an offline lychee check of internal links and images on the GitHub Pages landing page, this README and the case study.
- **Security** (`security.yml`, also weekly): gitleaks over the full history, pip-audit on `requirements.txt` and `requirements-ci.txt`, CodeQL (Python), dependency review on pull requests, and actionlint.
- Dependabot opens grouped weekly updates for pip and GitHub Actions.

CI installs the light `requirements-ci.txt` (no torch/torchvision). Locally:

```bash
pip install -r requirements-ci.txt
ruff check .
pytest
```

## License

MIT — see [LICENSE](LICENSE).
