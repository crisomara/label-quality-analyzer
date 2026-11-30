# Can an Automated Process Actually Catch Bad Labels?

*A confident-learning case study: flagging likely mislabeled CIFAR-10 images with
`cleanlab`, then checking the flags against a published, human-verified answer key.*

## The question

Every ML model is downstream of its training labels, and that part of the pipeline
is easy to take on faith. This project starts from a simple curiosity: how would you
actually know if your training data's labels are wrong, and can an automated QA
process be trusted to catch it? Confident learning (the technique behind `cleanlab`)
promises exactly that — flag likely label errors using nothing but a model's own
predicted probabilities. This case study builds that pipeline end to end and then
does the thing that's easy to skip: score its output against a real, independently
human-verified answer key, and report what actually happened, including the parts
that didn't go as expected.

## The data

- **CIFAR-10**: 60,000 32x32 images across 10 classes (50,000 train / 10,000 test),
  loaded via `torchvision.datasets.CIFAR10`.
- **[`cleanlab/label-errors`](https://github.com/cleanlab/label-errors)** (GitHub):
  the published, human-verified ground truth for CIFAR-10's test set, from the
  peer-reviewed paper *"Pervasive Label Errors in Test Sets Destabilize ML
  Benchmarks"* (Northcutt et al., 2021). The original 2021 cleanlab v1.0 run flagged
  **275** CIFAR-10 test images as candidate label errors; each was independently
  reviewed by 5 Amazon Mechanical Turk workers who voted on whether the dataset's
  given label was correct, the algorithm's guessed label was correct, neither, or
  both. **54** of the 275 were confirmed as real errors (majority of workers
  disagreed with the given label) — a number that matches what's publicly reported
  for this dataset, which was itself a first useful integrity check on this project's
  data loading (`notebooks/01_data_audit.ipynb`).

**Why CIFAR-10 instead of a more original dataset?** It's a well-worn benchmark, but
that's exactly the point: it's one of the only datasets where an independent,
peer-reviewed, human-verified answer key for label errors already exists.
A more original dataset would look more novel but this project would have no way to
check whether its own QA pipeline actually works — only to assert that it does.
Verifiability was chosen over novelty.

**Index alignment was verified directly, not assumed** (`notebooks/01_data_audit.ipynb`):
the `cleanlab/label-errors` `id` field is supposed to line up with torchvision's
native CIFAR-10 test-set order. Checked two ways — torchvision's own labels against
the repo's independent `original_test_labels` array, and every MTurk-reviewed
item's `given_original_label` against torchvision's label at that same index — both
came back with **0 mismatches out of 10,000 / 275**. If this had failed, every
downstream precision/recall number would have been comparing the wrong images.

## Building the QA pipeline

**Compute approach, CPU-only by design.** A full end-to-end CNN training loop
caused an out-of-memory crash on this same Windows machine during an earlier
project. To avoid repeating that, this pipeline never trains a CNN: it takes a
small ImageNet-pretrained model (MobileNetV2, 3,504,872 parameters), freezes it
completely, and does a single forward pass per image to get a 1280-dimensional
embedding. A cheap classifier (logistic regression) is then cross-validated on top
of those frozen embeddings to get the out-of-fold predicted probabilities confident
learning needs. Before writing any of this, a bare CPU-only `torch`/`torchvision`
install was verified end-to-end in a fresh venv — import, tensor ops, and a full
forward pass through pretrained MobileNetV2 — confirming no CUDA dependency and no
OOM, which is what justified committing to the approach at all.

**A real mid-project correction: native 32x32 input doesn't work well.**
MobileNetV2's global average pool technically accepts any input size, so feeding
CIFAR-10's native 32x32 images straight in is a valid forward pass. It's also a bad
one: a first full run at native resolution produced a baseline classifier accuracy
of only **58.5%**, and confident learning subsequently flagged **29.4%** of the
entire dataset — an implausibly high rate that signaled the underlying predicted
probabilities were too noisy to trust. A targeted diagnostic (`src/embeddings.py`,
also reproduced live in `notebooks/02_embeddings_and_baseline.ipynb`) confirmed why:
MobileNetV2's BatchNorm statistics were computed at 224x224, and 32x32 inputs sit
far enough outside that distribution to badly degrade the features.

| resize | accuracy (subsample, cross-validated) | extraction time (60k images, CPU) |
|---|---|---|
| 32x32 (native, no resize) | 48.9-50.2% | ~1 min |
| 96x96 | 75.1% | ~7 min |
| 128x128 | 77.1-79.1% | ~12 min |
| 224x224 (full ImageNet size) | 82.8% | ~39 min |

**128x128 was chosen** as the resize target for the full pipeline: it recovers most
of 224x224's accuracy gain at roughly a third of the compute cost. This is still a
fully frozen, CPU-only forward pass — resizing the input is a preprocessing step,
not fine-tuning, and the same discipline used to validate the CPU-only torch
install was applied again here before committing to a design choice.

**Final baseline, full 60,000-image dataset:** 5-fold cross-validated logistic
regression on the 128x128-resized MobileNetV2 embeddings reaches **82.86%**
out-of-fold accuracy (`notebooks/02_embeddings_and_baseline.ipynb`). A CNN trained
end-to-end on CIFAR-10 typically reaches 90-95%+; the gap is the honest cost of a
CPU-only, no-fine-tuning approach. **Cat (71.6%) and dog (77.3%) are the hardest
classes for this baseline classifier**; automobile (89.7%), ship (88.6%), and truck
(87.7%) are the easiest — a pattern that turns out to matter directly for where
confident learning ends up flagging images (see below).

**Confident learning, rule-based checks, and the review queue**
(`notebooks/03_confident_learning_qa.ipynb`): `cleanlab.filter.find_label_issues`
flagged **6,439 of 60,000 images (10.73%)** as likely mislabeled. Two supporting
rule-based checks ran alongside it: near-duplicate detection (cosine similarity
&ge;0.995 between same-class frozen embeddings) found **zero** near-duplicate pairs.
That is a limited check, not evidence that CIFAR-10 has no duplicates: it compares
only images that share a label, at a single threshold, so a copy filed under a
different label (the case a label audit cares most about) cannot be found. The
second check was a low-confidence outlier check (predicted probability on the
model's own top class below 0.3), run as an independent cross-check against the CL
flag. All 6,439 flagged images, their
predictions, confidence metrics, and (for the 10,000 test images) the published
ground-truth review status were loaded into `data/label_quality.db`, a SQLite
database with three tables (`images`, `review_queue`, `near_duplicates`) — the
recordkeeping layer the rest of this analysis runs SQL against. The review queue
itself — the actual deliverable — ranks all 6,439 flagged images by **margin**
(the gap between the model's top predicted probability and the probability it
assigns the image's *given* label): a large gap means the model is confident the
image is something else entirely; a small gap (&lt;0.15) is downgraded to an
`ambiguous` review category rather than `likely_mislabel`. In this run no flagged
image has a gap that small (the smallest is 0.32), so all 6,439 are `likely_mislabel`.

## Does it actually work?

This is the project's central result. Precision and recall come from
`notebooks/04_validation_and_impact.ipynb`, computed with SQL queries against
`data/label_quality.db`. The base-rate comparison was added afterwards; it and every
other figure in this section are recomputed from the committed
`demo_assets/test_validation.parquet` by `tests/test_claims.py`.

| Metric | Value | Definition |
|---|---|---|
| **Precision** (within the reviewed pool) | **20.2%** (23/114) | of flagged test images with known ground truth, how many are real confirmed errors |
| **Base rate** (reviewed pool) | **19.6%** (54/275) | share of confirmed errors among all 275 reviewed images |
| **Recall** (of all known errors) | **42.6%** (23/54) | of the 54 published confirmed errors, how many our pipeline also flagged |
| Test flag rate | 11.2% (1,119/10,000) | share of test images the pipeline flagged |

Of the 10,000 test images, this pipeline flagged **1,119**. Ground truth only
exists for the 275 images the *original 2021* cleanlab v1.0 run flagged and sent to
MTurk. This project's pipeline is an independent re-implementation (different
embedding model, different classifier, different cleanlab version), so it flags a
different, only partially overlapping set of images. Of the 1,119 flags, 114 fall
inside that reviewed-275 pool, and 23 of those are confirmed real errors. Precision
is therefore reported *within the reviewed pool*, the only place ground truth
exists.

**The precision has to be read against the base rate, and it matches it.** 54 of
the 275 pool images are confirmed errors (19.6%), so picking pool images at random
gives about the same precision as the pipeline's flags (20.2%). Inside the pool the
pipeline flags 42.6% of the confirmed errors (23/54) and 41.2% of the candidates the
workers rejected (91/221): it does not tell the two apart. Drawing 114 of the 275
images at random gives 23 or more errors about half the time (P = 0.48,
hypergeometric).

**The queue ranking carries some signal, but only among the flagged images.**
Across all 275 reviewed images, the confidence gap that ranks the queue barely
separates errors from rejected candidates (AUC 0.53). Among the 114 flagged pool
images it does better (AUC 0.65): 4 of the top 10 are errors, and 15 of the top 50
(30%, against 20.2% for all 114). If those 114 were in random order, 15 or more
errors in the top 50 would happen about 2% of the time. That is one cut-off among
several that could have been picked, on small counts, so it is a lead worth testing
on a larger answer key rather than a settled result.

**Reading the recall number honestly:** the pipeline flags 11.2% of the test set and
catches 42.6% of the known errors (23 of 54). Random flagging at the same rate would
catch about 6, so that is about 3.8 times chance. The lift is real, but it mostly
reflects agreement with the 2021 run about which images look suspicious: the
pipeline flags 41.5% of that run's 275 candidates (114) and 10.3% of the other test
images (1,005 of 9,725). It also means more than half of the known, human-confirmed
errors (31 of 54) were *not* caught.

**The precision of the flags outside the pool is unknown.** The 1,005 flags outside
the pool have no review on record. Counting all of them as false alarms gives a
floor of 2.1% (23/1,119) for precision over all test flags; the true figure is
somewhere above that and cannot be measured with this answer key. The ~20% figure
should not be read as the precision of the flag set as a whole.

### The 1,005 test-set flags with no ground-truth review

1,005 of the 1,119 test-set flags fall outside the reviewed-275 pool entirely —
there is no independent human judgment on record for them. A manual spot-check of
the top 10 (ranked by confidence gap, all with margin &ge;0.9999,
`reports/figures/04_unreviewed_flags_spotcheck.png`) shows a consistent pattern:
**automobile/truck boundary cases** (a vintage car shaped like a small truck, a
green pickup labeled "automobile," a red hot-rod truck guessed as "automobile") and
**context-driven confusions** where the background rather than the object seems to
be driving the model's guess (a truck against a plain sky/water background guessed
as "ship," a bird in flight silhouetted like small aircraft guessed as "airplane").
None of the 10 look like a blatant, obviously-wrong false alarm (e.g. an actual boat
labeled "bird") — they read as defensible disagreements about a fuzzy
category boundary or genuinely hard, ambiguous images. This is ten images judged by
eye, by the author, so it describes what the top of the queue looks like; it is not
a precision estimate.

## Where the errors live

**The confusable-classes hypothesis holds, unevenly.** The hypothesis going in:
visually-confusable class pairs (cat/dog, automobile/truck, deer/horse,
airplane/bird) should show disproportionately higher error/flag rates.

- Among the **54 published, confirmed** label errors, cat&harr;dog is the single
  largest confusion pair (9 of 54: 7 cat&rarr;dog, 2 dog&rarr;cat), and
  automobile&harr;truck is second (6 of 54). **33.3%** (18) of the 54 confirmed
  errors fall into one of the four hypothesized pairs, so two thirds do not. These
  pairs use the label cleanlab's 2021 run suggested as the replacement; an MTurk
  majority picked that label for 18 of the 54 errors.
- Among **our own 6,439 CL-flagged images**, the pattern is even sharper:
  dog&rarr;cat (560) and cat&rarr;dog (457) dominate, with truck&rarr;automobile
  (283) and automobile&rarr;truck (264) close behind. **54.6%** of our top-15
  confusion pairs by count fall into one of the four hypothesized pairs.
- **A pair nobody hypothesized shows up in both**: airplane&harr;ship (5 of the 54
  confirmed errors in either direction, tied third with cat&harr;deer, and
  5th/7th-largest in our own flags, ship&rarr;airplane 246 and airplane&rarr;ship
  221). One possible reason: both classes are commonly photographed against open sky
  or water, and at 32x32 resolution a frozen ImageNet-pretrained CNN may be picking
  up on that shared background as much as on the object. This was not tested.

**But raw flag rate by class is misleading on its own, and it's important to say
so.** Cat (18.0% of all cat images flagged) and dog (15.55%) are by far the two
most-flagged classes — but cat and dog are also, coincidentally, the two *hardest*
classes for the baseline classifier itself (71.6% and 77.3% accuracy, vs. 87-90%
for automobile/ship/truck). Some of that elevated flag rate is very likely the
baseline classifier being weaker on cat/dog specifically (a harder visual category)
rather than purely reflecting a higher true rate of genuine label errors. The
ground truth partially corroborates a real signal regardless (cat&harr;dog is
still the largest *confirmed*-error pair), but the magnitude of the raw
flag-rate gap between classes should not be read as a direct, unbiased estimate of
where labeling actually went wrong most often — it's entangled with which classes
this particular CPU-only baseline classifier finds hardest.

**Confidence gap by class tells a related but distinct story**
(`reports/figures/04_margin_by_class.png`): among *flagged* images specifically,
automobile, truck, and ship average the largest confidence gaps (~0.89-0.92) —
when the model flags one of these, it's usually very sure. Cat and dog, despite
being flagged most *often*, have the smallest average confidence gap among their
flagged images (~0.75-0.79) — even when flagged, these calls tend to be more
borderline. So automobile/truck/ship get flagged less often, but with more
conviction; cat/dog get flagged constantly, but more equivocally.

## What surprised us

**A less accurate classifier flagged more images, and so caught more known errors.**
Before settling on the 128x128 resize, this pipeline was run once at native 32x32
resolution. The outputs of that run were not kept, so the figures in this paragraph
come from the notes made at the time and cannot be reproduced from the repo. The
58.5%-accuracy baseline flagged 29.4% of the dataset and caught 34 of the 54
confirmed errors (63.0%). After the resize fix, baseline accuracy rose to 82.9%, the
flag rate fell to 10.7%, and recall fell to 42.6% (23/54).

The tempting reading is that a better classifier is a worse error-finder. The
reviewed pool says something simpler. Inside it, the 32x32 run flagged 163 of the
275 images and the 128x128 run flagged 114; their precision was 20.9% (34/163) and
20.2% (23/114), both at the pool's 19.6% base rate. In both runs the share of
confirmed errors caught roughly tracks the share of the pool flagged (63.0% of
errors at 59.3% of the pool; 42.6% at 41.5%). So neither run told real errors apart
from rejected candidates; the noisier run simply flagged more of the pool. Recall
here is mostly a function of how much gets flagged, which is worth knowing before
comparing pipelines on recall alone.

**The correction experiment is self-training, and it has no control.** The
starting hypothesis was that correcting even a modest top-K slice of the review
queue would give a disproportionate accuracy gain. The before/after simulation
retrains a fresh logistic regression on the training embeddings after overwriting
the labels of the queue's top-K training images with the model's own prediction,
once per K, and evaluates on two test-set slices:

- the 221 reviewed test images whose given label the MTurk majority kept (a hard
  set: another confident-learning model had already disputed every one of them, and
  the baseline gets 46.2% of them right);
- the full 10,000-image test set, with the 54 confirmed errors relabelled to the
  label cleanlab's 2021 run suggested. An MTurk majority picked that suggested label
  for only 18 of the 54. For the other 36, no answer got a majority of the five
  votes (32) or a majority said neither label fits (4). Counting the "both" votes
  (a worker who accepted either label) as support, a majority backs the suggested
  label for 33 of the 54.

| items corrected (of 5,320 flagged train images) | accuracy, 221-image reviewed clean subset | accuracy, full corrected test set |
|---|---|---|
| 0 (baseline) | 46.2% | 82.3% |
| 50 | 46.2% | 82.5% |
| 100 | 43.4% | 82.4% |
| 250 | 44.8% | 82.5% |
| 500 | 43.9% | 82.9% |
| 1,000 | 44.8% | 83.3% |
| 5,320 (all flagged train images) | **56.1%** | **86.8%** |

What the numbers show:

- **Up to K = 1,000, the 221-image subset does not move beyond its noise.** It goes
  from 46.2% (102 images) to between 43.4% and 46.2%; the standard error at n = 221
  is about 3.4 points.
- **The full test set rises slowly.** From 82.3% to 83.3% at K = 1,000 (+0.9
  points), with a dip at K = 100, so the rise is not steady.
- **Relabelling all 5,320 flagged training images** (10.6% of the training set)
  gives 56.1% on the subset (124 images, 22 more than the baseline) and 86.8% on the
  full test set (+4.5 points).

What the numbers cannot show is why. Each K was run once, and there is no control
arm: nothing drops the flagged rows instead of relabelling them, and nothing
relabels the same number of random rows to the model's prediction. Without those,
a gain could come from fixing real label errors or simply from making the training
labels agree with the model's own decision boundary. There is also a mild leak: the
replacement labels come from 5-fold cross-validation over all 60,000 images, so the
test labels helped produce them. The experiment also never tests human review, so
it cannot say whether reviewing each flag before correcting it would do better.

The controls above, several seeds with intervals, out-of-fold predictions fitted on
the training split only, and relabelling only the 18 test errors that an MTurk
majority backs are the next steps before reading this as an effect of correcting
labels.

## Limitations & next steps

- **Single dataset, single domain.** Everything here is CIFAR-10 test/train
  images; the pipeline hasn't been checked against a second image dataset, let
  alone a non-image modality.
- **The correction simulation involves no human.** Every "corrected" label is the
  model's own top guess, accepted without review, and the experiment has no control
  arm and one run per K (see above). It does not measure what a labeling team
  reviewing each flag would achieve.
- **Ground truth only exists for 275 of 60,000 images** (the ones the *original*
  2021 run happened to flag). Precision is necessarily measured within that pool
  only, where it equals the pool's base rate; the 1,005 unreviewed test-set flags
  (and every flagged train-set image) can only be spot-checked qualitatively, not
  scored.
- **No inter-annotator agreement tracking or SLA monitoring over time** — this is
  a static, one-shot dataset with no real labeling team or time dimension, so a
  production labeling-QA pipeline's ongoing-monitoring half (are labelers agreeing
  with each other over time? is queue turnaround meeting an SLA?) simply isn't
  something this project can demonstrate. That's the natural next piece: a live
  labeling pipeline with a real annotator pool, not a fixed benchmark.
- **The baseline classifier is a single linear model on frozen features** — no
  hyperparameter search on `C`, no comparison against a different frozen backbone
  (e.g. ResNet18), no ensembling. The 32x32-vs-128x128 comparison above shows the
  flag volume, and with it recall, changing a lot with the classifier while
  precision stays at the base rate; a systematic sweep over
  backbone/resolution/classifier choices, scored against the base rate, would be the
  natural next step before trusting any single precision/recall number.
- **The probabilities are not shown to be calibrated.** Confident learning assumes
  reasonably calibrated `pred_probs`, but calibration was never measured here, and
  many flagged images get a probability very close to zero for their given label.
