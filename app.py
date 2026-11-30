"""Live demo for the Label Quality Analyzer case study.

Loads only the bundled slice of the pipeline's output in demo_assets/ (built once,
offline, by scripts/build_demo_bundle.py) — no CIFAR-10 download, no torch, no
cleanlab at runtime. Precision/recall are computed live from the bundled ground-truth
join, not hardcoded, so the headline numbers are reproducible from what's on screen.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "demo_assets"

# Palette pulled from mode.com's live site (deep forest green + cream + lime
# accent) as a design reference — see reports/case_study.md's own copper/teal
# system for the rest of the project; this app intentionally uses a different,
# bolder palette scoped to just the interactive demo.
BG = "#EEF2E3"
CARD = "#FFFFFF"
INK = "#0B2B20"
DARK = "#043F2E"
LIME = "#C8F169"
LIME_MID = "#78C51C"
GREEN_MID = "#2A6F2B"
WARN = "#DB4049"

st.set_page_config(
    page_title="Label Quality Analyzer",
    page_icon="\U0001F50D",
    layout="wide",
)

_CSS = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background-color: {BG}; }}
h1, h2, h3 {{
font-family: 'Fraunces', serif !important;
color: {DARK} !important;
font-weight: 700 !important;
letter-spacing: -0.01em;
}}
h1 {{ font-size: 2.6rem !important; }}

[data-testid="stMetric"] {{
background-color: {CARD};
border-radius: 16px;
padding: 1rem 1.2rem;
box-shadow: 0 1px 3px rgba(4, 63, 46, 0.08);
border: 1px solid rgba(4, 63, 46, 0.08);
}}
[data-testid="stMetricValue"] {{ color: {DARK}; font-weight: 700; }}
[data-testid="stMetricLabel"] {{ color: {INK}; opacity: 0.75; }}

.stButton > button {{
background-color: {LIME};
color: {DARK};
border: none;
border-radius: 999px;
font-weight: 600;
padding: 0.4rem 1.2rem;
transition: background-color 0.15s ease;
}}
.stButton > button:hover {{
background-color: {LIME_MID};
color: {CARD};
}}
.stButton > button:disabled {{
background-color: rgba(4, 63, 46, 0.08);
color: rgba(11, 43, 32, 0.35);
}}

[data-testid="stTabs"] button[data-baseweb="tab"] {{
font-weight: 600;
color: {INK};
opacity: 0.6;
}}
[data-testid="stTabs"] button[aria-selected="true"] {{
opacity: 1;
color: {DARK};
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
background-color: {LIME_MID} !important;
height: 3px;
}}

[data-testid="stAlert"] {{
background-color: {CARD};
border-radius: 16px;
border-left: 4px solid {LIME_MID};
}}

[data-testid="stImage"] img {{
border-radius: 10px;
}}

div[data-testid="stVerticalBlockBorderWrapper"] {{
border-radius: 16px !important;
}}
</style>
"""
st.html(_CSS)

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=dict(family="Inter, sans-serif", color=INK),
)


@st.cache_data
def load_data():
    queue = pd.read_parquet(ASSETS / "queue.parquet")
    validation = pd.read_parquet(ASSETS / "test_validation.parquet")
    summary = json.loads((ASSETS / "summary.json").read_text())
    with np.load(ASSETS / "images.npz") as npz:
        images = {k: npz[k] for k in npz.files}
    return queue, validation, summary, images


queue_df, val_df, summary, images = load_data()


def get_image(global_id: int) -> Image.Image:
    arr = images[str(global_id)]
    return Image.fromarray(arr).resize((96, 96), Image.NEAREST)


def live_precision_recall(df: pd.DataFrame):
    reviewed_flagged = df[df["gt_reviewed"] & df["cl_flagged"]]
    confirmed = df[df["gt_confirmed_error"] == True]  # noqa: E712
    precision = reviewed_flagged["gt_confirmed_error"].sum() / len(reviewed_flagged)
    recall = confirmed["cl_flagged"].sum() / len(confirmed)
    return precision, recall, len(reviewed_flagged), int(reviewed_flagged["gt_confirmed_error"].sum()), \
        len(confirmed), int(confirmed["cl_flagged"].sum())


def live_pool_stats(df: pd.DataFrame) -> dict:
    """What the precision has to be compared with: the reviewed pool's base rate,
    the flag rate among confirmed errors and among rejected candidates, and how
    much more often the pipeline flags pool images than other test images."""
    reviewed = df["gt_reviewed"].astype(bool)
    confirmed = df["gt_confirmed_error"].fillna(False).astype(bool) & reviewed
    flagged = df["cl_flagged"].astype(bool)
    rejected = reviewed & ~confirmed
    return {
        "n_reviewed": int(reviewed.sum()),
        "n_confirmed": int(confirmed.sum()),
        "base_rate": confirmed.sum() / reviewed.sum(),
        "flag_rate_rejected": (flagged & rejected).sum() / rejected.sum(),
        "n_flagged": int(flagged.sum()),
        "flag_rate_test": flagged.mean(),
        "expected_if_random": flagged.mean() * confirmed.sum(),
        "flag_rate_pool": (flagged & reviewed).sum() / reviewed.sum(),
        "flag_rate_outside_pool": (flagged & ~reviewed).sum() / (~reviewed).sum(),
    }


def live_classifier_accuracy(df: pd.DataFrame):
    correct = df["true_label_name"] == df["predicted_label_name"]
    overall = correct.mean()
    per_class = (
        pd.DataFrame({"true_label_name": df["true_label_name"], "correct": correct})
        .groupby("true_label_name")["correct"].mean()
        .sort_values()
        .reset_index()
        .rename(columns={"correct": "accuracy"})
    )
    return overall, per_class


st.title("Label Quality Analyzer")
st.caption(
    "A confident-learning QA pipeline that flags likely mislabeled CIFAR-10 images "
    "and scores its own output against a published, human-verified answer key. "
    "[Full case study](https://github.com/crisomara/label-quality-analyzer/blob/master/reports/case_study.md) · "
    "[Source](https://github.com/crisomara/label-quality-analyzer)"
)

with st.container(border=True):
    st.markdown(
        "**What this is** — a live, interactive companion to the case study. It "
        "reads the same review queue and validation results the notebooks "
        "produced (bundled in `demo_assets/`), so you can explore them here "
        "without running any code yourself."
    )
    st.markdown(
        "**How to use it**\n"
        "- **Classifier performance** — the model's actual image-classification "
        "accuracy, overall and per class.\n"
        "- **Review queue explorer** — filter the 6,439 flagged images by class "
        "or split; page through them; click **Inspect** on any "
        "thumbnail for a full-size view against the model's prediction and the "
        "published ground truth.\n"
        "- **Where the errors live** — which classes get confused with which, "
        "and whether correcting the flagged images actually improves the model."
    )

_pool_overview = live_pool_stats(val_df)
st.info(
    "This project asks two separate questions, and it's easy to conflate them: "
    "**(1) how well does the model classify images?** (see the *Classifier "
    "performance* tab) and **(2) how well does an automated QA process catch "
    "mislabeled images in an already-clean dataset?** (see *Review queue explorer* "
    "and *Where the errors live*). A low QA precision or recall doesn't mean the "
    "classifier itself is bad. Precision is measured only inside the "
    f"{_pool_overview['n_reviewed']} reviewed images, where "
    f"{_pool_overview['base_rate']:.1%} are confirmed errors, and the flags do no better than "
    "that base rate; see the *Review queue explorer* tab.",
    icon="ℹ️",
)

tab_classifier, tab_queue, tab_findings = st.tabs(
    ["Classifier performance", "Review queue explorer", "Where the errors live"]
)

with tab_classifier:
    st.subheader("How well does the model classify images?")
    overall_test_acc, per_class_acc = live_classifier_accuracy(val_df)
    c1, c2 = st.columns(2)
    c1.metric(
        "Baseline accuracy (case study, full 60k, 5-fold CV)",
        f"{summary['baseline_accuracy_pct']}%",
        "frozen MobileNetV2 embeddings + logistic regression",
    )
    c2.metric(
        "Accuracy, live on this demo's test-set slice",
        f"{overall_test_acc:.1%}",
        f"{int((val_df['true_label_name'] == val_df['predicted_label_name']).sum()):,} / {len(val_df):,} correct",
    )
    fig_acc = px.bar(
        per_class_acc, x="accuracy", y="true_label_name", orientation="h",
        title="Per-class accuracy (test-set slice, computed live)",
        color_discrete_sequence=[LIME_MID],
    )
    fig_acc.update_layout(
        xaxis_tickformat=".0%", yaxis_title="", xaxis_title="Accuracy",
        height=380, **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_acc, width="stretch")
    st.caption(
        "CPU-only, frozen embeddings, no fine-tuning — a fully fine-tuned CNN "
        "typically reaches 90-95%+ on CIFAR-10, so this is the honest cost of that "
        "trade-off, not a state-of-the-art result. **Cat and dog are the hardest "
        "classes** (69.5% / 75.7% here), **automobile and ship the easiest** "
        "(89.5% / 88.2%) — the classic animal-vs-vehicle split for CIFAR-10. This "
        "per-class weakness is also why cat/dog dominate the flagged review queue: "
        "see the *Where the errors live* tab."
    )

with tab_queue:
    st.subheader("How well does the QA process catch label errors?")
    precision, recall, n_reviewed_flagged, n_confirmed_in_reviewed, n_confirmed, n_confirmed_caught = \
        live_precision_recall(val_df)
    pool = live_pool_stats(val_df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Precision (reviewed pool)", f"{precision:.1%}", f"{n_confirmed_in_reviewed}/{n_reviewed_flagged}")
    k2.metric(
        "Base rate (reviewed pool)", f"{pool['base_rate']:.1%}",
        f"{pool['n_confirmed']}/{pool['n_reviewed']}", delta_color="off",
    )
    k3.metric("Recall (known errors)", f"{recall:.1%}", f"{n_confirmed_caught}/{n_confirmed}")
    k4.metric("Images flagged", f"{summary['n_flagged']:,}", f"of {summary['n_total']:,} total")
    st.caption(
        f"Computed live, in this app, from the published `cleanlab/label-errors` ground "
        f"truth bundled in `demo_assets/`. Ground truth exists only for the "
        f"{pool['n_reviewed']} test images that the 2021 cleanlab run sent for review, "
        f"and {pool['base_rate']:.1%} of them are confirmed errors, so a random pick from "
        f"that pool would get about the same precision as the pipeline. Inside the pool "
        f"the pipeline flags {recall:.1%} of the confirmed errors and "
        f"{pool['flag_rate_rejected']:.1%} of the rejected candidates: it does not tell "
        f"them apart. Across the test set it does find known errors, {n_confirmed_caught} "
        f"while flagging {pool['flag_rate_test']:.1%} of the images, where random "
        f"flagging would catch about {pool['expected_if_random']:.0f}. That comes from "
        f"agreeing with the 2021 run: it flags {pool['flag_rate_pool']:.1%} of the pool "
        f"and {pool['flag_rate_outside_pool']:.1%} of the other test images."
    )

    st.subheader("Prioritized review queue")
    st.caption(
        "The pipeline's actual deliverable: every flagged image, ranked by confidence "
        "gap, with a review category — the triage list a QA analyst would hand to a "
        "labeling team."
    )

    classes = sorted(queue_df["true_label_name"].unique())
    categories = sorted(queue_df["review_category"].unique())

    # A filter with a single option cannot change anything, so only offer the
    # category filter when the queue actually holds more than one category.
    if len(categories) > 1:
        fc1, fc2, fc3, fc4 = st.columns([1, 1, 1, 1])
        category_filter = fc2.multiselect("Review category", categories)
    else:
        fc1, fc3, fc4 = st.columns([1, 1, 1])
        category_filter = []
    class_filter = fc1.multiselect("Given label", classes)
    split_filter = fc3.selectbox("Split", ["all", "train", "test"])
    sort_by = fc4.selectbox("Sort by", ["Confidence gap (margin)", "Quality score (worst first)"])
    if len(categories) == 1:
        st.caption(
            f"Every flagged image in this run has the review category `{categories[0]}`, "
            "so there is no category filter."
        )

    filtered = queue_df.copy()
    if class_filter:
        filtered = filtered[filtered["true_label_name"].isin(class_filter)]
    if category_filter:
        filtered = filtered[filtered["review_category"].isin(category_filter)]
    if split_filter != "all":
        filtered = filtered[filtered["split"] == split_filter]
    if sort_by == "Confidence gap (margin)":
        filtered = filtered.sort_values("margin", ascending=False)
    else:
        filtered = filtered.sort_values("cl_quality_score", ascending=True)

    st.write(f"{len(filtered):,} images match")

    if "page" not in st.session_state:
        st.session_state.page = 0
    if "selected_id" not in st.session_state:
        st.session_state.selected_id = None
    # Go back to the first page whenever the filters or the sort order change,
    # so the top-ranked images of the new selection are the ones shown.
    selection = (tuple(class_filter), tuple(category_filter), split_filter, sort_by)
    if st.session_state.get("selection") != selection:
        st.session_state.selection = selection
        st.session_state.page = 0

    page_size = 18
    n_pages = max(1, (len(filtered) - 1) // page_size + 1)
    st.session_state.page = min(st.session_state.page, n_pages - 1)
    nav1, nav2, nav3 = st.columns([1, 2, 1])
    prev_clicked = nav1.button("← Previous", disabled=st.session_state.page == 0)
    next_clicked = nav3.button("Next →", disabled=st.session_state.page >= n_pages - 1)
    # Rerun immediately on click rather than falling through: st.button() only
    # returns True for the single rerun right after the click, so the label and
    # the other button's disabled state below would otherwise render with the
    # pre-click page number, one step behind the page_df computed further down.
    if prev_clicked:
        st.session_state.page -= 1
        st.rerun()
    if next_clicked:
        st.session_state.page += 1
        st.rerun()
    nav2.markdown(
        f"<div style='text-align:center'>Page {st.session_state.page + 1} of {n_pages}</div>",
        unsafe_allow_html=True,
    )

    page_df = filtered.iloc[
        st.session_state.page * page_size: (st.session_state.page + 1) * page_size
    ]

    if st.session_state.selected_id is not None:
        sel = queue_df[queue_df["global_id"] == st.session_state.selected_id]
        if len(sel):
            row = sel.iloc[0]
            with st.container(border=True):
                d1, d2 = st.columns([1, 3])
                d1.image(get_image(row["global_id"]), width=140)
                d2.markdown(f"**Given label:** {row['true_label_name']}")
                d2.markdown(f"**Model prediction:** {row['predicted_label_name']}")
                d2.markdown(f"**Confidence gap (margin):** {row['margin']:.3f}")
                d2.markdown(f"**Review category:** `{row['review_category']}`")
                gt_row = val_df[val_df["global_id"] == row["global_id"]]
                if len(gt_row) and bool(gt_row.iloc[0]["gt_reviewed"]):
                    confirmed = bool(gt_row.iloc[0]["gt_confirmed_error"])
                    d2.markdown(
                        f"**Ground truth (MTurk-verified):** "
                        f"{'✅ confirmed label error' if confirmed else '❌ not a confirmed error'}"
                    )
                elif row["split"] == "test":
                    n_reviewed = int(val_df["gt_reviewed"].sum())
                    d2.markdown(
                        "**Ground truth:** none. This test image is not among the "
                        f"{n_reviewed:,} test images that MTurk workers reviewed."
                    )
                else:
                    d2.markdown(
                        "**Ground truth:** none. Only test images were reviewed (train-set image)."
                    )
                if st.button("Close", key="close_detail"):
                    st.session_state.selected_id = None
                    st.rerun()

    cols = st.columns(6)
    for i, (_, row) in enumerate(page_df.iterrows()):
        with cols[i % 6]:
            st.image(get_image(row["global_id"]))
            st.caption(f"{row['true_label_name']} → {row['predicted_label_name']}")
            if st.button("Inspect", key=f"inspect_{row['global_id']}", width="stretch"):
                st.session_state.selected_id = int(row["global_id"])
                st.rerun()

with tab_findings:
    st.subheader("Which classes get confused")
    confirmed_only = val_df[val_df["gt_confirmed_error"] == True]  # noqa: E712
    pair_counts = (
        confirmed_only.groupby(["true_label_name", "gt_guessed_label_name"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(10)
    )
    pair_counts["pair"] = pair_counts["true_label_name"] + " → " + pair_counts["gt_guessed_label_name"]
    fig = px.bar(
        pair_counts, x="count", y="pair", orientation="h",
        title="Top confirmed-error label pairs (given → label suggested by cleanlab's 2021 run)",
        color_discrete_sequence=[WARN],
    )
    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}, height=400, **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "cat→dog and automobile→truck were the hypothesized confusions going in. "
        "airplane↔ship shows up too, possibly because both classes are often "
        "photographed against open sky or water. The replacement label is the one "
        "cleanlab's 2021 run suggested; an MTurk majority picked it for only some of "
        "the confirmed errors."
    )

    st.subheader("Does correcting the flagged queue actually help?")
    impact = pd.DataFrame(summary["before_after_impact"]).set_index("k_corrected")
    pool = live_pool_stats(val_df)
    n_clean = pool["n_reviewed"] - pool["n_confirmed"]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=impact.index, y=impact["acc_on_corrected_full_test"],
        mode="lines+markers", line_color=DARK,
        marker=dict(color=LIME_MID, size=8),
        name=f"Full test set ({len(val_df):,} images, confirmed errors relabelled)",
    ))
    fig2.add_trace(go.Scatter(
        x=impact.index, y=impact["acc_on_clean_eval_subset"],
        mode="lines+markers", line_color=WARN,
        marker=dict(color=WARN, size=8),
        name=f"Reviewed images whose label was kept ({n_clean})",
    ))
    fig2.update_layout(
        title="Retraining after replacing the top-K flagged training labels with the model's guess",
        xaxis_title="Training labels replaced (K)", yaxis_title="Accuracy",
        yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.25),
        height=420, **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig2, width="stretch")
    full, clean = impact["acc_on_corrected_full_test"], impact["acc_on_clean_eval_subset"]
    k_all = int(impact.index.max())
    se_clean = np.sqrt(clean[0] * (1 - clean[0]) / n_clean)
    st.caption(
        f"Up to K = 1,000 the full test set rises from {full[0]:.1%} to {full[1000]:.1%} "
        f"and the {n_clean}-image subset stays within its noise ({clean[0]:.1%} at K = 0, "
        f"{clean[1000]:.1%} at K = 1,000; the standard error is about {100 * se_clean:.1f} "
        "points). "
        f"Replacing all {k_all:,} flagged training labels gives {full[k_all]:.1%} on the "
        f"full test set and {clean[k_all]:.1%} on the {n_clean}-image subset. This is "
        "self-training: each K was run once, with no control "
        "arm (dropping the flagged rows, or relabelling random rows), so it cannot show "
        "whether the gain comes from fixing real errors or from making the labels agree "
        "with the model. No human review was tested."
    )
