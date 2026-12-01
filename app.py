"""Live demo for the Label Quality Analyzer case study.

Loads only the bundled slice of the pipeline's output in demo_assets/ (built once,
offline, by scripts/build_demo_bundle.py): no CIFAR-10 download, no torch, no
cleanlab at runtime. Precision/recall are computed live from the bundled ground-truth
join, not hardcoded, so the headline numbers are reproducible from what's on screen.
The pandas logic lives in src/demo_logic.py so it can be tested without Streamlit.
"""
import base64
import html
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.demo_logic import (
    SORT_OPTIONS,
    SPLIT_OPTIONS,
    apply_filters,
    class_extremes,
    classifier_accuracy,
    comparison_k,
    ground_truth_masks,
    ground_truth_text,
    page_count,
    pool_stats,
    precision_recall,
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "demo_assets"

# Palette pulled from mode.com's live site (deep forest green + cream + lime
# accent) as a design reference. reports/case_study.md keeps its own copper/teal
# system for the rest of the project; this app intentionally uses a different,
# bolder palette scoped to just the interactive demo. Text colours are chosen to
# pass WCAG AA on BG: INK 13.4:1, CAPTION_INK 6.3:1, GREEN_MID 5.4:1, DARK 10.5:1.
BG = "#EEF2E3"
CARD = "#FFFFFF"
INK = "#0B2B20"
CAPTION_INK = "#445D51"  # INK at 75% over BG
DARK = "#043F2E"
LIME = "#C8F169"
LIME_MID = "#78C51C"
GREEN_MID = "#2A6F2B"
FIELD_BORDER = "#6B7F73"  # 3.8:1 against BG, so the white filter fields have an edge
WARN = "#DB4049"

PAGE_SIZE = 18
GRID_COLUMNS = 6

st.set_page_config(
    page_title="Label Quality Analyzer",
    page_icon=":material/search:",
    layout="wide",
)

_CSS = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
/* The background is forced light, so the text colours are pinned as well: a
   viewer who switches Streamlit to its Dark theme still gets dark text. */
.stApp {{ background-color: {BG}; color: {INK}; }}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p,
[data-testid="stAlert"] p, [data-testid="stAlert"] li {{
color: {INK} !important;
}}
/* Streamlit draws captions at 60% of the text colour (3.99:1 on BG). */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
color: {CAPTION_INK} !important;
}}
[data-testid="stCaptionContainer"] a {{ color: {DARK} !important; text-decoration: underline; }}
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
color: {DARK};
}}
/* Streamlit recolours a focused button's label to primaryColor; keep it dark
   and draw a 3px outline that shows on both the page and the lime fill. */
.stButton > button:focus:not(:active) {{ color: {DARK}; }}
.stButton > button:focus-visible {{
outline: 3px solid {DARK};
outline-offset: 2px;
}}
.stButton > button:disabled {{
background-color: rgba(4, 63, 46, 0.08);
color: rgba(11, 43, 32, 0.35);
}}

[data-testid="stTabs"] button[data-baseweb="tab"] {{
font-weight: 600;
color: {INK};
opacity: 0.75;
}}
[data-testid="stTabs"] button[aria-selected="true"] {{
opacity: 1;
color: {DARK};
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
background-color: {GREEN_MID} !important;
height: 3px;
}}

/* The filter fields are white on cream; give them a visible edge that turns
   GREEN_MID while the field has focus. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {{
border: 1px solid {FIELD_BORDER};
}}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div:focus-within {{
border-color: {GREEN_MID};
}}

[data-testid="stAlert"] {{
background-color: {CARD};
border-radius: 16px;
border-left: 4px solid {LIME_MID};
}}

.lqa-image {{
border-radius: 10px;
image-rendering: pixelated;
max-width: 100%;
height: auto;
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


@st.cache_resource
def load_data():
    """Read the four demo_assets/ files once per server process.

    Returns (queue, validation, summary, images): the review queue and the
    test-set validation slice as DataFrames, summary.json as a dict, and a dict
    from str(global_id) to a 32x32x3 uint8 array. Every rerun gets the same
    objects, so nothing may modify them.
    """
    queue = pd.read_parquet(ASSETS / "queue.parquet")
    validation = pd.read_parquet(ASSETS / "test_validation.parquet")
    summary = json.loads((ASSETS / "summary.json").read_text())
    with np.load(ASSETS / "images.npz") as npz:
        images = {k: npz[k] for k in npz.files}
    return queue, validation, summary, images


def load_data_or_stop():
    """load_data(), or a visible error naming the fix when the bundle is broken."""
    try:
        return load_data()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        st.error(
            f"The demo bundle in `demo_assets/` could not be read ({type(exc).__name__}: {exc}). "
            "Rebuild it with `python scripts/build_demo_bundle.py`."
        )
        st.stop()


def image_html(global_id: int, alt: str, size: int) -> str:
    """An <img> tag (inline PNG, upscaled to size x size) with real alt text for
    one bundled image, or a short text placeholder if the bundle lacks it."""
    arr = images.get(str(global_id))
    if arr is None:
        return f"<p>Image {global_id} is not in the demo bundle.</p>"
    buf = io.BytesIO()
    Image.fromarray(arr).resize((size, size), Image.NEAREST).save(buf, format="PNG")
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        f'<img class="lqa-image" src="data:image/png;base64,{data}" '
        f'alt="{html.escape(alt)}" width="{size}" height="{size}">'
    )


def chart_data(label: str, table: pd.DataFrame) -> None:
    """The numbers behind a chart, as a table in a collapsed expander."""
    with st.expander(label):
        st.dataframe(table, hide_index=True)


def render_intro(val_df: pd.DataFrame, summary: dict) -> None:
    """Title, the what-and-how box and the two-questions info box."""
    st.title("Label Quality Analyzer")
    st.caption(
        "A confident-learning QA pipeline that flags likely mislabeled CIFAR-10 images "
        "and scores its own output against a published, human-verified answer key. "
        "[Full case study](https://github.com/crisomara/label-quality-analyzer/blob/master/reports/case_study.md) · "
        "[Source](https://github.com/crisomara/label-quality-analyzer)"
    )
    with st.container(border=True):
        st.markdown(
            "**What this is:** a live, interactive companion to the case study. It "
            "reads the same review queue and validation results the notebooks "
            "produced (bundled in `demo_assets/`), so you can explore them here "
            "without running any code yourself."
        )
        st.markdown(
            "**How to use it**\n"
            "- **Classifier performance:** the model's actual image-classification "
            "accuracy, overall and per class.\n"
            f"- **Review queue explorer:** filter the {summary['n_flagged']:,} flagged "
            "images by class or split, page through them, and click **Inspect** under "
            "any thumbnail to see it enlarged next to the model's prediction and the "
            "published ground truth.\n"
            "- **Where the errors live:** which classes get confused with which, "
            "and whether correcting the flagged images actually improves the model."
        )
    pool = pool_stats(val_df)
    st.info(
        "This project asks two separate questions, and it's easy to conflate them: "
        "**(1) how well does the model classify images?** (see the *Classifier "
        "performance* tab) and **(2) how well does an automated QA process catch "
        "mislabeled images in an already-clean dataset?** (see *Review queue explorer* "
        "and *Where the errors live*). A low QA precision or recall doesn't mean the "
        "classifier itself is bad. Precision is measured only inside the "
        f"{pool['n_reviewed']} reviewed images, where "
        f"{pool['base_rate']:.1%} are confirmed errors, and the flags do no better than "
        "that base rate; see the *Review queue explorer* tab.",
        icon=":material/info:",
    )


def render_classifier_tab(val_df: pd.DataFrame, summary: dict) -> None:
    """Baseline accuracy, live test-slice accuracy and the per-class chart."""
    st.header("How well does the model classify images?")
    acc = classifier_accuracy(val_df)
    per_class = acc["per_class"]
    c1, c2 = st.columns(2)
    c1.metric("Baseline accuracy (5-fold CV)", f"{summary['baseline_accuracy_pct']}%")
    c2.metric("Accuracy on this test slice", f"{acc['overall']:.1%}")
    st.caption(
        "Baseline: frozen MobileNetV2 embeddings and logistic regression, 5-fold "
        "cross-validated over all 60,000 images (case study figure). Test slice: "
        f"computed live, {acc['n_correct']:,} of {acc['n_total']:,} test images correct."
    )
    fig_acc = px.bar(
        per_class, x="accuracy", y="true_label_name", orientation="h",
        title="Per-class accuracy (test-set slice, computed live)",
        color_discrete_sequence=[GREEN_MID],
    )
    fig_acc.update_layout(
        xaxis_tickformat=".0%", yaxis_title="", xaxis_title="Accuracy",
        height=380, **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_acc, width="stretch")
    chart_data(
        "Per-class accuracy as a table",
        pd.DataFrame({
            "Class": per_class["true_label_name"],
            "Accuracy (%)": (100 * per_class["accuracy"]).round(1),
        }),
    )
    hardest, easiest = class_extremes(per_class)
    (h1, h1_acc), (h2, h2_acc) = hardest
    (e1, e1_acc), (e2, e2_acc) = easiest
    st.caption(
        f"**{h1.capitalize()} and {h2} are the hardest classes** ({h1_acc:.1%} / "
        f"{h2_acc:.1%} here), **{e1} and {e2} the easiest** ({e1_acc:.1%} / "
        f"{e2_acc:.1%}): the classic animal-vs-vehicle split for CIFAR-10. This is "
        "CPU-only, with frozen embeddings and no fine-tuning. A fully fine-tuned CNN "
        "typically reaches 90-95%+ on CIFAR-10, so this is the honest cost of that "
        "trade-off, not a state-of-the-art result. The per-class weakness is also why "
        "cat/dog dominate the flagged review queue: see the *Where the errors live* tab."
    )


def render_queue_metrics(val_df: pd.DataFrame, summary: dict) -> None:
    """The four KPI tiles and the captions that say what they can and cannot show."""
    pr = precision_recall(val_df)
    pool = pool_stats(val_df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Precision (reviewed pool)", f"{pr['precision']:.1%}")
    k2.metric("Base rate (reviewed pool)", f"{pool['base_rate']:.1%}")
    k3.metric("Recall (known errors)", f"{pr['recall']:.1%}")
    k4.metric("Images flagged", f"{summary['n_flagged']:,}")
    st.caption(
        f"Precision: {pr['n_hits']} of the {pr['n_flagged_in_pool']} flagged pool images "
        f"are confirmed errors. Base rate: {pool['n_confirmed']} of all {pool['n_reviewed']} "
        f"pool images are. Recall: {pr['n_hits']} of the {pr['n_confirmed']} confirmed "
        f"errors are flagged. Images flagged: {summary['n_flagged']:,} of "
        f"{summary['n_total']:,} (train and test)."
    )
    st.caption(
        f"Computed live, in this app, from the published `cleanlab/label-errors` ground "
        f"truth bundled in `demo_assets/`. Ground truth exists only for the "
        f"{pool['n_reviewed']} test images that the 2021 cleanlab run sent for review, "
        f"and {pool['base_rate']:.1%} of them are confirmed errors, so a random pick from "
        f"that pool would get about the same precision as the pipeline. Inside the pool "
        f"the pipeline flags {pr['recall']:.1%} of the confirmed errors and "
        f"{pool['flag_rate_rejected']:.1%} of the rejected candidates: it does not tell "
        f"them apart. Across the test set it does find known errors, {pr['n_hits']} "
        f"while flagging {pool['flag_rate_test']:.1%} of the images, where random "
        f"flagging would catch about {pool['expected_if_random']:.0f}. That comes from "
        f"agreeing with the 2021 run: it flags {pool['flag_rate_pool']:.1%} of the pool "
        f"and {pool['flag_rate_outside_pool']:.1%} of the other test images."
    )


def render_filters(queue_df: pd.DataFrame) -> tuple:
    """The filter and sort widgets; returns (classes, categories, split, sort_by)."""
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
    split_filter = fc3.selectbox("Split", SPLIT_OPTIONS)
    sort_by = fc4.selectbox("Sort by", SORT_OPTIONS)
    if len(categories) == 1:
        st.caption(
            f"Every flagged image in this run has the review category `{categories[0]}`, "
            "so there is no category filter."
        )
    return tuple(class_filter), tuple(category_filter), split_filter, sort_by


def reset_paging_on_new_selection(selection: tuple) -> None:
    """Go back to the first page, and close the detail panel, whenever the filters
    or the sort order change, so the top-ranked images of the new selection show."""
    st.session_state.setdefault("page", 0)
    st.session_state.setdefault("selected_id", None)
    if st.session_state.get("selection") != selection:
        st.session_state.selection = selection
        st.session_state.page = 0
        st.session_state.selected_id = None


def render_status(n_match: int, page_df: pd.DataFrame) -> None:
    """The match count, in a live region so screen readers announce changes, plus
    where the detail panel is when one is open on this page."""
    text = f"{n_match:,} images match."
    selected = st.session_state.selected_id
    if selected is not None and selected in set(page_df["global_id"]):
        text += f" Details for image {selected} are open below its row."
    st.markdown(f"<div role='status' aria-live='polite'>{text}</div>", unsafe_allow_html=True)


def render_pager(n_pages: int) -> None:
    """Previous/Next buttons and a 'Page X of Y' live region."""
    nav1, nav2, nav3 = st.columns([1, 2, 1])
    prev_clicked = nav1.button("← Previous", disabled=st.session_state.page == 0)
    next_clicked = nav3.button("Next →", disabled=st.session_state.page >= n_pages - 1)
    # Rerun immediately on click rather than falling through: st.button() only
    # returns True for the single rerun right after the click, so the label and
    # the other button's disabled state below would otherwise render with the
    # pre-click page number, one step behind the page shown further down.
    if prev_clicked or next_clicked:
        st.session_state.page += 1 if next_clicked else -1
        st.rerun()
    nav2.markdown(
        f"<div style='text-align:center' role='status' aria-live='polite'>"
        f"Page {st.session_state.page + 1} of {n_pages}</div>",
        unsafe_allow_html=True,
    )


def render_detail_panel(row, val_df: pd.DataFrame) -> None:
    """The enlarged image, its labels and the ground-truth verdict, with Close."""
    gid = int(row["global_id"])
    given, pred = row["true_label_name"], row["predicted_label_name"]
    with st.container(border=True):
        d1, d2 = st.columns([1, 3])
        d1.html(image_html(gid, f"CIFAR-10 image {gid}, given label {given}, model predicts {pred}", 140))
        d2.markdown(f"**Image {gid}**")
        d2.markdown(f"**Given label:** {given}")
        d2.markdown(f"**Model prediction:** {pred}")
        d2.markdown(f"**Confidence gap (margin):** {row['margin']:.3f}")
        d2.markdown(f"**Review category:** `{row['review_category']}`")
        d2.markdown(ground_truth_text(row, val_df))
        if st.button("Close", key="close_detail"):
            st.session_state.selected_id = None
            st.rerun()


def render_thumbnail(row) -> None:
    """One grid cell: the image, its labels in words, and an Inspect button."""
    gid = int(row["global_id"])
    st.html(image_html(gid, f"CIFAR-10 image {gid}", 96))
    st.caption(f"given {row['true_label_name']}, predicted {row['predicted_label_name']}")
    if st.button(f"Inspect #{gid}", key=f"inspect_{gid}", width="stretch"):
        st.session_state.selected_id = gid
        st.rerun()


def render_grid(page_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    """The page's thumbnails, a row at a time, so the reading order runs along
    each row; an open detail panel sits directly under its image's row."""
    selected = st.session_state.selected_id
    for start in range(0, len(page_df), GRID_COLUMNS):
        chunk = page_df.iloc[start:start + GRID_COLUMNS]
        for col, (_, row) in zip(st.columns(GRID_COLUMNS), chunk.iterrows()):
            with col:
                render_thumbnail(row)
        if selected is not None and selected in set(chunk["global_id"]):
            render_detail_panel(chunk[chunk["global_id"] == selected].iloc[0], val_df)


def render_queue_tab(queue_df: pd.DataFrame, val_df: pd.DataFrame, summary: dict) -> None:
    """KPIs, then the filterable, paged review queue."""
    st.header("How well does the QA process catch label errors?")
    render_queue_metrics(val_df, summary)

    st.subheader("Prioritized review queue")
    st.caption(
        "The pipeline's actual deliverable: every flagged image, ranked by confidence "
        "gap, with a review category. It is the triage list a QA analyst would hand "
        "to a labeling team."
    )
    selection = render_filters(queue_df)
    filtered = apply_filters(queue_df, *selection)
    reset_paging_on_new_selection(selection)
    n_pages = page_count(len(filtered), PAGE_SIZE)
    st.session_state.page = min(st.session_state.page, n_pages - 1)
    start = st.session_state.page * PAGE_SIZE
    page_df = filtered.iloc[start:start + PAGE_SIZE]
    render_status(len(filtered), page_df)
    render_pager(n_pages)
    render_grid(page_df, val_df)


def render_confusion_pairs(val_df: pd.DataFrame) -> None:
    """The top confirmed-error label pairs, as a chart and as a table."""
    st.header("Which classes get confused")
    _, confirmed, _ = ground_truth_masks(val_df)
    confirmed_only = val_df[confirmed]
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
    chart_data(
        "Confirmed-error pairs as a table",
        pd.DataFrame({
            "Given label": pair_counts["true_label_name"],
            "Label suggested in 2021": pair_counts["gt_guessed_label_name"],
            "Confirmed errors": pair_counts["count"],
        }),
    )
    top = pair_counts.iloc[0]
    st.caption(
        f"The largest pair is {top['true_label_name']} given, {top['gt_guessed_label_name']} "
        f"suggested ({top['count']} of the {len(confirmed_only)} confirmed errors). "
        "cat→dog and automobile→truck were the hypothesized confusions going in. "
        "airplane↔ship shows up too, possibly because both classes are often "
        "photographed against open sky or water. The replacement label is the one "
        "cleanlab's 2021 run suggested; an MTurk majority picked it for only some of "
        "the confirmed errors."
    )


def render_retraining(val_df: pd.DataFrame, summary: dict) -> None:
    """The before/after retraining chart from notebook 04, with its table."""
    st.header("Does correcting the flagged queue actually help?")
    impact = pd.DataFrame(summary["before_after_impact"]).set_index("k_corrected")
    pool = pool_stats(val_df)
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
    chart_data(
        "Retraining results as a table",
        pd.DataFrame({
            "Training labels replaced (K)": impact.index,
            "Full test set accuracy (%)": (100 * full).round(1).to_numpy(),
            f"Accuracy on the {n_clean} kept-label images (%)": (100 * clean).round(1).to_numpy(),
        }),
    )
    k_all = int(impact.index.max())
    k_cmp = comparison_k(impact.index)
    se_clean = np.sqrt(clean[0] * (1 - clean[0]) / n_clean)
    up_to = (
        f"Up to K = {k_cmp:,} the full test set rises from {full[0]:.1%} to "
        f"{full[k_cmp]:.1%} and the {n_clean}-image subset stays within its noise "
        f"({clean[0]:.1%} at K = 0, {clean[k_cmp]:.1%} at K = {k_cmp:,}; the standard "
        f"error is about {100 * se_clean:.1f} points). "
        if k_cmp is not None else ""
    )
    st.caption(
        up_to
        + f"Replacing all {k_all:,} flagged training labels gives {full[k_all]:.1%} on the "
        f"full test set and {clean[k_all]:.1%} on the {n_clean}-image subset. This is "
        "self-training: each K was run once, with no control "
        "arm (dropping the flagged rows, or relabelling random rows), so it cannot show "
        "whether the gain comes from fixing real errors or from making the labels agree "
        "with the model. No human review was tested."
    )


queue_df, val_df, summary, images = load_data_or_stop()
render_intro(val_df, summary)

tab_classifier, tab_queue, tab_findings = st.tabs(
    ["Classifier performance", "Review queue explorer", "Where the errors live"]
)
with tab_classifier:
    render_classifier_tab(val_df, summary)
with tab_queue:
    render_queue_tab(queue_df, val_df, summary)
with tab_findings:
    render_confusion_pairs(val_df)
    render_retraining(val_df, summary)
