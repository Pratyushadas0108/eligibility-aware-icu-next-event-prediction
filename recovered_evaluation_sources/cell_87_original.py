# CELL 87 — EXPANDED PUBLICATION FIGURES AND TABLES
# CPU | 100 GB ACCOUNT
# NO TRAINING | NO INFERENCE | NO BOOTSTRAP RECOMPUTATION
# ============================================================

from pathlib import Path
import json
import time
import hashlib
import shutil

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)

START = time.time()

ROOT = Path("/content/drive/MyDrive")

OUT = ROOT / "paper2_complete_test_extension"

UNIFIED = (
    OUT / "final_matched_comparison"
    / "unified_nine_model_evaluation"
)

STATS = OUT / "expanded_statistical_analysis"

PUB = OUT / "expanded_publication_evidence"

FIG = PUB / "figures"
TAB = PUB / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

print("=" * 75, flush=True)
print("CELL 87 — PUBLICATION EVIDENCE", flush=True)
print("=" * 75, flush=True)


# ------------------------------------------------------------
# 1. Utilities
# ------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2)
    )


def verify_hash(path, expected):
    assert sha256_file(path) == expected, str(path)


# ------------------------------------------------------------
# 2. Verify all source evidence
# ------------------------------------------------------------

R85 = UNIFIED / "cell85B_report.json"
R86 = STATS / "cell86_report.json"

r85 = read_json(R85)
r86 = read_json(R86)

assert r85["status"] == (
    "NINE_MODEL_MATCHED_COMPARISON_PASS"
)

assert r86["status"] == (
    "EXPANDED_NINE_MODEL_STATISTICS_PASS"
)

assert r86["unified_report_sha256"] == (
    sha256_file(R85)
)

assert r86["models_compared"] == 9

assert r86["test_population"] == 2735

assert r86["stratified_bootstrap_draws"] == 5000

assert r86["unstratified_bootstrap_draws"] == 5000

for filename, digest in r85["output_sha256"].items():
    verify_hash(UNIFIED / filename, digest)

for filename, digest in r86["output_sha256"].items():
    verify_hash(STATS / filename, digest)

PRED_PATH = Path(r85["prediction_file"])

verify_hash(PRED_PATH, r85["prediction_sha256"])

assert r85["prediction_sha256"] == (
    r86["prediction_sha256"]
)

print("All statistical and prediction source hashes: PASS",
      flush=True)


# ------------------------------------------------------------
# 3. Load aggregate results
# ------------------------------------------------------------

metrics = pd.read_csv(
    UNIFIED / "nine_model_test_metrics.csv"
)

per_class = pd.read_csv(
    UNIFIED / "nine_model_per_class_metrics.csv"
)

confusions = pd.read_csv(
    UNIFIED / "nine_model_confusion_matrices.csv"
)

seed_metrics = pd.read_csv(
    UNIFIED / "all_seed_test_metrics.csv"
)

contrasts = pd.read_csv(
    STATS / "v4_paired_macro_ap_comparisons.csv"
)

intervals = pd.read_csv(
    STATS / "nine_model_confidence_intervals.csv"
)

class_intervals = pd.read_csv(
    STATS / "per_class_confidence_intervals.csv"
)

pretraining = pd.read_csv(
    STATS / "moment_pretraining_contrasts.csv"
)

secondary = pd.read_csv(
    STATS / "v4_secondary_metric_comparisons.csv"
)

class_contrasts = pd.read_csv(
    STATS / "v4_paired_class_comparisons.csv"
)

sensitivity = pd.read_csv(
    STATS / "unstratified_bootstrap_sensitivity.csv"
)

metrics = metrics.sort_values(
    "macro_ap",
    ascending=False
).reset_index(drop=True)

assert len(metrics) == 9
assert len(per_class) == 36
assert len(contrasts) == 8
assert len(intervals) == 63
assert len(seed_metrics) == 24
assert len(class_intervals) == 72
assert len(secondary) == 48
assert len(class_contrasts) == 64

ORDER = metrics["model_id"].tolist()

assert ORDER[0] == "V4"

LABELS = {
    "V4": "Proposed V4 Transformer",
    "ORIGINAL": "Original Transformer",
    "XGB": "XGBoost",
    "B03": "STraTS",
    "STANDARD": "Standard Transformer",
    "B02-B": "Fine-tuned MOMENT",
    "LOGISTIC": "Logistic regression",
    "B02-C": "Random-init MOMENT",
    "B02-A": "Frozen MOMENT"
}

CLASS_SHORT = [
    "No event",
    "AKI",
    "Ventilation",
    "Vasopressor"
]

METRIC_COLUMNS = [
    "macro_ap",
    "macro_auroc",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "multiclass_brier_sum",
    "log_loss"
]

METRIC_LABELS = [
    "Macro-AP",
    "Macro-AUROC",
    "Accuracy",
    "Balanced\naccuracy",
    "Macro-F1",
    "Brier score",
    "Log loss"
]

print("Aggregate tables: VERIFIED", flush=True)


# ------------------------------------------------------------
# 4. Consistent publication style
# ------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

COLORS = {
    "V4": "#17675B",
    "ORIGINAL": "#4477AA",
    "XGB": "#CC8844",
    "B03": "#8055A5",
    "STANDARD": "#6D9AC4",
    "B02-B": "#B64D63",
    "LOGISTIC": "#808080",
    "B02-C": "#D294A4",
    "B02-A": "#BFB3B7"
}

FIGURE_REGISTRY = []

def save_figure(fig, name, description):

    pdf = FIG / f"{name}.pdf"
    png = FIG / f"{name}.png"

    fig.savefig(
        pdf,
        bbox_inches="tight",
        pad_inches=0.12
    )

    fig.savefig(
        png,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.12
    )

    plt.close(fig)

    assert pdf.stat().st_size > 0
    assert png.stat().st_size > 0

    FIGURE_REGISTRY.append({
        "figure_id": name,
        "description": description,
        "pdf": pdf.name,
        "png": png.name,
        "pdf_sha256": sha256_file(pdf),
        "png_sha256": sha256_file(png),
        "png_dpi": 600
    })

    print(
        name,
        "| PDF + 600 DPI PNG: SAVED",
        flush=True
    )


# ============================================================
# P01 — NINE-MODEL MACRO-AP CONFIDENCE INTERVALS
# ============================================================

ap_ci = intervals.loc[
    intervals["metric"].eq("macro_ap")
].set_index("model_id").loc[ORDER]

fig, ax = plt.subplots(figsize=(8.6, 5.3))

y = np.arange(len(ORDER))

for i, model_id in enumerate(ORDER):

    row = ap_ci.loc[model_id]

    estimate = row["estimate"]

    ax.hlines(
        i,
        row["lower_95"],
        row["upper_95"],
        color=COLORS[model_id],
        linewidth=2
    )

    ax.plot(
        estimate,
        i,
        "o",
        color=COLORS[model_id],
        markersize=7
    )

    ax.text(
        row["upper_95"] + 0.003,
        i,
        f"{estimate:.3f}",
        va="center",
        fontsize=9
    )

ax.set_yticks(
    y,
    [LABELS[m] for m in ORDER]
)

ax.invert_yaxis()

ax.set_xlim(
    ap_ci["lower_95"].min() - 0.015,
    ap_ci["upper_95"].max() + 0.04
)

ax.set_xlabel("Macro-average precision")

ax.set_title(
    "Matched TEST discrimination across nine models",
    loc="left",
    pad=14
)

ax.grid(
    axis="x",
    alpha=0.2
)

fig.text(
    0.5, 0.015,
    "2,735 patients; 5,000 class-stratified bootstrap replicates; "
    "95% percentile intervals",
    ha="center",
    fontsize=8
)

fig.tight_layout(rect=[0, 0.055, 1, 1])

save_figure(
    fig,
    "P01_expanded_test_macro_ap",
    "Nine-model Macro-AP with 95% confidence intervals"
)


# ============================================================
# P02 — PAIRED V4 COMPARISONS
# ============================================================

contrasts = contrasts.sort_values(
    "comparator_macro_ap",
    ascending=False
).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(8.9, 5.0))

for i, row in contrasts.iterrows():

    ax.hlines(
        i,
        row["lower_95"],
        row["upper_95"],
        color=COLORS["V4"],
        linewidth=2
    )

    ax.plot(
        row["absolute_improvement"],
        i,
        "o",
        color=COLORS["V4"],
        markersize=7
    )

    ax.text(
        row["upper_95"] + 0.003,
        i,
        f'{row["absolute_improvement"]:+.3f}',
        va="center",
        fontsize=9
    )

ax.axvline(
    0,
    color="#444444",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(
    np.arange(len(contrasts)),
    [
        LABELS[m]
        for m in contrasts["comparator_id"]
    ]
)

ax.invert_yaxis()

ax.set_xlim(
    -0.01,
    contrasts["upper_95"].max() + 0.035
)

ax.set_xlabel(
    "Macro-AP difference (V4 minus comparator)"
)

ax.set_title(
    "Paired performance improvements of the proposed Transformer",
    loc="left",
    pad=14
)

ax.grid(axis="x", alpha=0.2)

fig.text(
    0.5, 0.02,
    "Marginal 95% paired bootstrap intervals; "
    "Holm correction across eight approximate tests.",
    ha="center",
    fontsize=8
)

fig.tight_layout(rect=[0, 0.06, 1, 1])

save_figure(
    fig,
    "P02_expanded_paired_comparisons",
    "Eight paired V4 Macro-AP differences"
)


# ============================================================
# P03 — FOUR OUTCOME PRECISION-RECALL CURVES
# ============================================================

# Only aggregate curves are exported.
# Patient IDs and individual predictions remain restricted.

with np.load(PRED_PATH, allow_pickle=False) as a:

    Y = a["labels"].astype(np.int64)

    P = a["probabilities"].astype(np.float64)

    MODEL_IDS = a["model_ids"].tolist()

assert P.shape == (9, 2735, 4)

assert np.array_equal(
    np.bincount(Y, minlength=4),
    [480, 1993, 148, 114]
)

fig, axes = plt.subplots(
    2, 2,
    figsize=(11.5, 8.6),
    sharex=True,
    sharey=True
)

for c, ax in enumerate(axes.flat):

    binary = (Y == c).astype(int)

    for model_id in ORDER:

        m = MODEL_IDS.index(model_id)

        precision, recall, _ = (
            precision_recall_curve(
                binary,
                P[m, :, c]
            )
        )

        ap = average_precision_score(
            binary,
            P[m, :, c]
        )

        stored_ap = per_class.loc[
            per_class["model_id"].eq(model_id)
            & per_class["class_index"].eq(c),
            "average_precision"
        ].iloc[0]

        assert abs(ap - stored_ap) < 1e-10

        ax.step(
            recall,
            precision,
            where="post",
            color=COLORS[model_id],
            linewidth=2.3 if model_id == "V4" else 1.0,
            alpha=1.0 if model_id == "V4" else 0.78,
            label=f"{LABELS[model_id]} ({ap:.3f})",
            zorder=10 if model_id == "V4" else 2
        )

    ax.axhline(
        binary.mean(),
        color="#333333",
        linestyle=":",
        linewidth=1,
        label="Class prevalence"
    )

    ax.set_title(
        f"{chr(65+c)}  {CLASS_SHORT[c]} "
        f"(n={binary.sum():,})",
        loc="left"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.025)

    ax.grid(alpha=0.12)

    ax.legend(
        loc="upper right",
        fontsize=6.8,
        frameon=True,
        framealpha=0.92
    )

for ax in axes[-1]:
    ax.set_xlabel("Recall")

for ax in axes[:, 0]:
    ax.set_ylabel("Precision")

fig.tight_layout()

save_figure(
    fig,
    "P03_expanded_precision_recall",
    "Four class-specific precision-recall panels"
)


# ============================================================
# P04 — SEVEN-METRIC PERFORMANCE HEATMAP
# ============================================================

# Colors represent rank within a metric, not the raw scale.
# The actual values are printed in each cell.

matrix = (
    metrics
    .set_index("model_id")
    .loc[ORDER, METRIC_COLUMNS]
)

ranks = pd.DataFrame(
    index=ORDER,
    columns=METRIC_COLUMNS,
    dtype=float
)

for col in METRIC_COLUMNS:

    lower_is_better = col in {
        "multiclass_brier_sum",
        "log_loss"
    }

    ranks[col] = matrix[col].rank(
        ascending=lower_is_better,
        method="min"
    )

cmap = LinearSegmentedColormap.from_list(
    "clinical_rank",
    ["#D3EDE4", "#F5F5F5", "#E5DCD7"]
)

fig, ax = plt.subplots(
    figsize=(11.8, 5.8)
)

ax.imshow(
    ranks.to_numpy(dtype=float),
    cmap=cmap,
    vmin=1,
    vmax=9,
    aspect="auto"
)

for i, model_id in enumerate(ORDER):

    for j, col in enumerate(METRIC_COLUMNS):

        ax.text(
            j, i,
            f"{matrix.loc[model_id, col]:.3f}",
            ha="center",
            va="center",
            fontsize=10,
            fontweight=(
                "bold"
                if ranks.loc[model_id, col] == 1
                else "normal"
            )
        )

ax.set_xticks(
    np.arange(len(METRIC_COLUMNS)),
    [
        "Macro-AP ↑",
        "AUROC ↑",
        "Accuracy ↑",
        "Balanced\naccuracy ↑",
        "Macro-F1 ↑",
        "Brier ↓",
        "Log loss ↓"
    ]
)

ax.set_yticks(
    np.arange(len(ORDER)),
    [LABELS[m] for m in ORDER]
)

ax.tick_params(length=0)

ax.set_xticks(
    np.arange(-0.5, len(METRIC_COLUMNS), 1),
    minor=True
)

ax.set_yticks(
    np.arange(-0.5, len(ORDER), 1),
    minor=True
)

ax.grid(
    which="minor",
    color="white",
    linewidth=2
)

ax.tick_params(
    which="minor",
    bottom=False,
    left=False
)

ax.set_title(
    "Aggregate performance across seven evaluation metrics",
    loc="left",
    pad=16
)

fig.text(
    0.5, 0.018,
    "Bold values indicate the best observed value in each column. "
    "Colors encode within-metric rank.",
    ha="center",
    fontsize=8
)

fig.tight_layout(rect=[0, 0.055, 1, 1])

save_figure(
    fig,
    "P04_expanded_metric_heatmap",
    "Seven-metric rank heatmap with exact point estimates"
)


# ============================================================
# P05 — PER-CLASS AVERAGE PRECISION
# ============================================================

class_ap = (
    per_class
    .pivot(
        index="model_id",
        columns="class_index",
        values="average_precision"
    )
    .loc[ORDER, [0, 1, 2, 3]]
)

fig, axes = plt.subplots(
    1, 4,
    figsize=(13.2, 5.8),
    sharey=True
)

for c, ax in enumerate(axes):

    vals = class_ap[c].to_numpy()

    ax.barh(
        np.arange(len(ORDER)),
        vals,
        color=[COLORS[m] for m in ORDER],
        height=0.62
    )

    prevalence = float((Y == c).mean())

    ax.axvline(
        prevalence,
        color="#555555",
        linestyle=":",
        linewidth=1.2
    )

    for i, v in enumerate(vals):

        ax.text(
            v + 0.012,
            i,
            f"{v:.3f}",
            va="center",
            fontsize=8
        )

    ax.set_title(
        CLASS_SHORT[c],
        pad=12
    )

    ax.set_xlim(
        0,
        max(vals.max() + 0.15, prevalence + 0.15)
    )

    ax.set_xlabel("Average precision")
    ax.grid(axis="x", alpha=0.15)

axes[0].set_yticks(
    np.arange(len(ORDER)),
    [LABELS[m] for m in ORDER]
)

axes[0].invert_yaxis()

fig.suptitle(
    "Outcome-specific average precision",
    fontsize=13,
    fontweight="semibold"
)

fig.text(
    0.5, 0.015,
    "Dotted lines denote class prevalence. "
    "Each panel uses an outcome-specific horizontal scale.",
    ha="center",
    fontsize=8
)

fig.tight_layout(rect=[0, 0.055, 1, 0.94])

save_figure(
    fig,
    "P05_expanded_per_class_ap",
    "Outcome-specific average precision across nine models"
)


# ============================================================
# P06 — MOMENT PRETRAINING AND FINE-TUNING
# ============================================================

moment_ids = [
    "B02-A",
    "B02-C",
    "B02-B",
    "V4"
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(11.4, 4.7),
    gridspec_kw={"width_ratios": [1, 1.25]}
)

ax = axes[0]

moment_labels = [
    "Frozen\nMOMENT",
    "Random-init\nMOMENT",
    "Fine-tuned\nMOMENT",
    "Proposed\nV4"
]

vals = [
    float(ap_ci.loc[m, "estimate"])
    for m in moment_ids
]

lower = [
    ap_ci.loc[m, "estimate"]
    - ap_ci.loc[m, "lower_95"]
    for m in moment_ids
]

upper = [
    ap_ci.loc[m, "upper_95"]
    - ap_ci.loc[m, "estimate"]
    for m in moment_ids
]

ax.bar(
    np.arange(4),
    vals,
    color=[COLORS[m] for m in moment_ids],
    width=0.65,
    yerr=np.array([lower, upper]),
    capsize=3
)

for i, v in enumerate(vals):

    ax.text(
        i,
        v + upper[i] + 0.008,
        f"{v:.3f}",
        ha="center",
        fontsize=9
    )

ax.set_xticks(
    np.arange(4),
    moment_labels,
    fontsize=8
)

ax.set_ylim(0, 0.55)
ax.set_ylabel("Macro-AP")

ax.set_title(
    "A  Matched TEST performance",
    loc="left"
)

ax = axes[1]

contrast_labels = [
    "Fine-tuned vs random",
    "Fine-tuned vs frozen"
]

for i, row in pretraining.reset_index(drop=True).iterrows():

    ax.hlines(
        i,
        row["lower_95"],
        row["upper_95"],
        color=COLORS["B02-B"],
        linewidth=2.5
    )

    ax.plot(
        row["absolute_difference"],
        i,
        "o",
        color=COLORS["B02-B"],
        markersize=7
    )

    ax.text(
        row["upper_95"] + 0.002,
        i,
        f'{row["absolute_difference"]:+.3f}',
        va="center",
        fontsize=9
    )

ax.axvline(
    0,
    color="#555555",
    linestyle="--"
)

ax.set_yticks(
    [0, 1],
    contrast_labels
)

ax.set_ylim(-0.65, 1.65)
ax.invert_yaxis()

ax.set_xlim(
    -0.005,
    pretraining["upper_95"].max() + 0.023
)

ax.set_xlabel("Paired Macro-AP difference")

ax.set_title(
    "B  MOMENT adaptation contrasts",
    loc="left"
)

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

save_figure(
    fig,
    "P06_moment_pretraining_effect",
    "MOMENT adaptation strategies and paired differences"
)


# ============================================================
# P07 — THREE-SEED MODEL STABILITY
# ============================================================

seed_order = [
    model_id for model_id in ORDER
    if model_id != "LOGISTIC"
]

fig, ax = plt.subplots(figsize=(8.9, 5.5))

markers = {
    2026: "o",
    2027: "s",
    2028: "^"
}

offsets = {
    2026: -0.12,
    2027: 0,
    2028: 0.12
}

for i, model_id in enumerate(seed_order):

    rows = seed_metrics.loc[
        seed_metrics["model_id"].eq(model_id)
    ].sort_values("seed")

    assert len(rows) == 3

    assert rows["seed"].tolist() == [
        2026, 2027, 2028
    ]

    low = rows["macro_ap"].min()
    high = rows["macro_ap"].max()

    ax.hlines(
        i,
        low,
        high,
        color=COLORS[model_id],
        linewidth=1.8,
        alpha=0.6
    )

    for row in rows.itertuples():

        ax.scatter(
            row.macro_ap,
            i + offsets[row.seed],
            marker=markers[row.seed],
            color=COLORS[model_id],
            s=35,
            label=(
                f"Seed {row.seed}"
                if i == 0 else None
            )
        )

    ensemble = float(
        metrics.loc[
            metrics["model_id"].eq(model_id),
            "macro_ap"
        ].iloc[0]
    )

    ax.scatter(
        ensemble,
        i,
        marker="D",
        s=65,
        facecolors="white",
        edgecolors="#222222",
        linewidth=1.3,
        label="Ensemble" if i == 0 else None,
        zorder=10
    )

ax.set_yticks(
    np.arange(len(seed_order)),
    [LABELS[m] for m in seed_order]
)

ax.invert_yaxis()

ax.set_xlabel("TEST Macro-AP")

ax.set_title(
    "Seed-level performance and probability ensembles",
    loc="left",
    pad=12
)

ax.grid(axis="x", alpha=0.2)

ax.legend(
    loc="lower right",
    frameon=False
)

fig.tight_layout()

save_figure(
    fig,
    "P07_expanded_seed_stability",
    "Individual seed and ensemble Macro-AP results"
)


# ============================================================
# P08 — V4 CLINICAL OUTCOME CONFUSION MATRIX
# ============================================================

class_names = [
    "No selected event",
    "AKI",
    "Invasive ventilation",
    "Vasopressor"
]

v4_cm = (
    confusions.loc[
        confusions["model_id"].eq("V4")
    ]
    .pivot(
        index="actual_class",
        columns="predicted_class",
        values="count"
    )
    .loc[class_names, class_names]
    .to_numpy(dtype=np.int64)
)

assert v4_cm.sum() == 2735

assert np.array_equal(
    v4_cm.sum(axis=1),
    [480, 1993, 148, 114]
)

normalized_cm = (
    v4_cm / v4_cm.sum(
        axis=1, keepdims=True
    )
)

fig, ax = plt.subplots(figsize=(7.4, 6.0))

im = ax.imshow(
    normalized_cm,
    cmap="Blues",
    vmin=0,
    vmax=1
)

for i in range(4):
    for j in range(4):

        ax.text(
            j, i,
            f"{v4_cm[i,j]:,}\n"
            f"({normalized_cm[i,j]*100:.1f}%)",
            ha="center",
            va="center",
            color=(
                "white"
                if normalized_cm[i,j] > 0.55
                else "#202020"
            ),
            fontsize=11
        )

ax.set_xticks(
    range(4),
    CLASS_SHORT,
    rotation=25,
    ha="right"
)

ax.set_yticks(
    range(4),
    CLASS_SHORT
)

ax.set_xlabel("Predicted outcome")
ax.set_ylabel("Observed outcome")

ax.set_title(
    "Proposed V4 Transformer: clinical outcome predictions",
    loc="left",
    pad=15
)

cbar = fig.colorbar(
    im,
    ax=ax,
    fraction=0.046,
    pad=0.04
)

cbar.set_label("Row-normalized proportion")

fig.tight_layout()

save_figure(
    fig,
    "P08_v4_confusion_matrix",
    "V4 counts and within-outcome confusion percentages"
)


# ------------------------------------------------------------
# 5. Copy verified aggregate evidence tables
# ------------------------------------------------------------

TABLE_REGISTRY = []

SOURCE_TABLES = [
    (
        UNIFIED,
        "nine_model_test_metrics.csv"
    ),
    (
        UNIFIED,
        "nine_model_per_class_metrics.csv"
    ),
    (
        UNIFIED,
        "nine_model_confusion_matrices.csv"
    ),
    (
        UNIFIED,
        "all_seed_test_metrics.csv"
    ),
    (
        UNIFIED,
        "v4_observed_performance_differences.csv"
    ),
    (
        STATS,
        "nine_model_confidence_intervals.csv"
    ),
    (
        STATS,
        "v4_paired_macro_ap_comparisons.csv"
    ),
    (
        STATS,
        "per_class_confidence_intervals.csv"
    ),
    (
        STATS,
        "v4_paired_class_comparisons.csv"
    ),
    (
        STATS,
        "v4_secondary_metric_comparisons.csv"
    ),
    (
        STATS,
        "moment_pretraining_contrasts.csv"
    ),
    (
        STATS,
        "unstratified_bootstrap_sensitivity.csv"
    ),
    (
        STATS,
        "original_statistical_consistency.csv"
    )
]

for directory, filename in SOURCE_TABLES:

    src = directory / filename
    dest = TAB / filename

    shutil.copy2(src, dest)

    assert sha256_file(src) == sha256_file(dest)

    TABLE_REGISTRY.append({
        "filename": filename,
        "rows": len(pd.read_csv(dest)),
        "sha256": sha256_file(dest)
    })

print("\nAggregate source tables copied:", len(TABLE_REGISTRY),
      flush=True)


# ------------------------------------------------------------
# 6. Create manuscript-ready summary tables
# ------------------------------------------------------------

main_table = metrics.copy()

main_table = main_table.merge(
    ap_ci.reset_index()[[
        "model_id",
        "lower_95",
        "upper_95"
    ]],
    on="model_id",
    validate="one_to_one"
)

main_table["display_model"] = (
    main_table["model_id"].map(LABELS)
)

main_table["macro_ap_95_ci"] = [
    f"{a:.3f} [{lo:.3f}, {hi:.3f}]"
    for a, lo, hi in zip(
        main_table["macro_ap"],
        main_table["lower_95"],
        main_table["upper_95"]
    )
]

main_table = main_table[[
    "rank",
    "model_id",
    "display_model",
    "macro_ap_95_ci",
    "macro_auroc",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "multiclass_brier_sum",
    "log_loss"
]]

main_path = (
    TAB / "MANUSCRIPT_main_performance_table.csv"
)

main_table.to_csv(
    main_path,
    index=False
)

TABLE_REGISTRY.append({
    "filename": main_path.name,
    "rows": len(main_table),
    "sha256": sha256_file(main_path)
})

paired_table = contrasts[[
    "comparator",
    "absolute_improvement",
    "relative_improvement_percent",
    "lower_95",
    "upper_95",
    "holm_adjusted_p",
    "nominal_holm_reject"
]].copy()

paired_path = (
    TAB / "MANUSCRIPT_paired_comparison_table.csv"
)

paired_table.to_csv(
    paired_path,
    index=False
)

TABLE_REGISTRY.append({
    "filename": paired_path.name,
    "rows": len(paired_table),
    "sha256": sha256_file(paired_path)
})

class_table = (
    per_class.pivot(
        index="model_id",
        columns="class_index",
        values="average_precision"
    )
    .loc[ORDER, [0, 1, 2, 3]]
)

class_table.columns = class_names

class_table.insert(
    0,
    "Model",
    [LABELS[m] for m in ORDER]
)

class_path = (
    TAB / "MANUSCRIPT_per_class_ap_table.csv"
)

class_table.to_csv(
    class_path,
    index=False
)

TABLE_REGISTRY.append({
    "filename": class_path.name,
    "rows": len(class_table),
    "sha256": sha256_file(class_path)
})

print("Manuscript summary tables: SAVED", flush=True)


# ------------------------------------------------------------
# 7. Aggregate evidence for manuscript narrative
# ------------------------------------------------------------

v4 = metrics.loc[
    metrics["model_id"].eq("V4")
].iloc[0]

metric_winners = {}

for col in METRIC_COLUMNS:

    lower_is_better = col in {
        "multiclass_brier_sum",
        "log_loss"
    }

    idx = (
        metrics[col].idxmin()
        if lower_is_better
        else metrics[col].idxmax()
    )

    metric_winners[col] = str(
        metrics.loc[idx, "model_id"]
    )

assert all(
    winner == "V4"
    for winner in metric_winners.values()
)

class_winners = {}

for c in range(4):

    rows = per_class.loc[
        per_class["class_index"].eq(c)
    ]

    best = rows.loc[
        rows["average_precision"].idxmax()
    ]

    class_winners[class_names[c]] = {
        "model_id": str(best["model_id"]),
        "average_precision": float(
            best["average_precision"]
        )
    }

secondary_positive = int(
    (secondary["lower_95"] > 0).sum()
)

class_ap_comparisons = class_contrasts.loc[
    class_contrasts["metric"].eq(
        "average_precision"
    )
]

class_ap_positive = int(
    (class_ap_comparisons["lower_95"] > 0).sum()
)

class_ap_negative = int(
    (class_ap_comparisons["upper_95"] < 0).sum()
)

unstratified_positive = int(
    (contrasts["unstratified_lower_95"] > 0).sum()
)

numerical_evidence = {
    "primary_model": "V4_CONFIRM_C",
    "prediction_variant":
        "Unmasked uncalibrated three-seed ensemble",

    "observation_hours": 12,
    "prediction_horizon_hours": 24,
    "test_population": 2735,
    "unique_test_patients": 2735,
    "class_counts": [480, 1993, 148, 114],

    "models_compared": 9,
    "v4_metric_winners": metric_winners,
    "per_class_ap_winners": class_winners,

    "v4_metrics": {
        k: float(v4[k])
        for k in METRIC_COLUMNS
    },

    "v4_macro_ap_lower_95": float(
        ap_ci.loc["V4", "lower_95"]
    ),

    "v4_macro_ap_upper_95": float(
        ap_ci.loc["V4", "upper_95"]
    ),

    "primary_paired_contrasts":
        json.loads(
            contrasts.to_json(orient="records")
        ),

    "nominal_holm_significant_contrasts":
        int(contrasts["nominal_holm_reject"].sum()),

    "unstratified_positive_ci_contrasts":
        unstratified_positive,

    "secondary_favorable_ci_count":
        secondary_positive,

    "secondary_contrasts_total":
        len(secondary),

    "exploratory_class_ap_positive_ci_count":
        class_ap_positive,

    "exploratory_class_ap_negative_ci_count":
        class_ap_negative,

    "exploratory_class_ap_contrasts_total":
        len(class_ap_comparisons),

    "moment_pretraining_contrasts":
        json.loads(
            pretraining.to_json(orient="records")
        ),

    "test_previously_exposed": True,
    "independent_confirmation": False,
    "external_validation_performed": False,
    "uncertainty_accounts_for_model_selection": False
}

NUMERICAL_PATH = (
    PUB / "expanded_manuscript_numerical_evidence.json"
)

save_json(
    NUMERICAL_PATH,
    numerical_evidence
)

print("\nPer-class AP winners:")

print(
    json.dumps(class_winners, indent=2),
    flush=True
)

print(
    "Unstratified positive paired intervals:",
    unstratified_positive, "/ 8",
    flush=True
)

print(
    "Secondary favorable intervals:",
    secondary_positive, "/ 48",
    flush=True
)


# ------------------------------------------------------------
# 8. Save manuscript reporting rules
# ------------------------------------------------------------

reporting_rules = {
    "primary_claim":
        "V4 achieved the highest observed aggregate performance "
        "across seven metrics on the nine-model matched TEST cohort.",

    "statistical_claim":
        "All eight V4 macro-AP contrasts had positive marginal "
        "95% paired bootstrap intervals and nominal Holm-adjusted "
        "approximate p-values below 0.05.",

    "statistical_scope":
        "Exploratory corrective evaluation on previously examined "
        "TEST patients; not independent confirmation.",

    "confidence_intervals":
        "Marginal percentile intervals, not simultaneous "
        "multiplicity-adjusted confidence intervals.",

    "p_values":
        "Approximate centered-bootstrap tests with finite "
        "Monte Carlo resolution and Holm adjustment.",

    "secondary_metrics":
        "Highest observed estimates do not establish significance "
        "for every secondary metric.",

    "class_specific_claims":
        "Use actual outcome-specific estimates and unadjusted "
        "exploratory intervals; do not claim universal superiority.",

    "moment_pretraining":
        "The evaluated fine-tuned pretrained MOMENT configuration "
        "outperformed the trained random and frozen variants.",

    "strats":
        "Random-initialized supervised four-class STraTS adaptation; "
        "not a pretrained STraTS checkpoint.",

    "input_comparability":
        "Same matched patients, landmarks and outcome definitions; "
        "architecture-specific input representations.",

    "history_masking":
        "Keep retrospective eligibility masking separate from "
        "the unmasked nine-model primary comparison.",

    "historical_experiments":
        "Preserve earlier 12/24/36/48-hour and shifted 72-hour "
        "experiments as distinct evaluation regimes. Do not assign "
        "the new V4 benchmark results to those regimes.",

    "interpretability":
        "Attribution evidence is not proof of causal relationships.",

    "privacy":
        "Only aggregate outputs may enter the manuscript package, "
        "subject to formal disclosure review."
}

RULES_PATH = PUB / "expanded_reporting_rules.json"

save_json(
    RULES_PATH,
    reporting_rules
)


# ------------------------------------------------------------
# 9. Figure and table inventories
# ------------------------------------------------------------

fig_manifest = PUB / "figure_manifest.csv"

table_manifest = PUB / "table_manifest.csv"

pd.DataFrame(FIGURE_REGISTRY).to_csv(
    fig_manifest,
    index=False
)

pd.DataFrame(TABLE_REGISTRY).to_csv(
    table_manifest,
    index=False
)

assert len(FIGURE_REGISTRY) == 8

assert len(TABLE_REGISTRY) == 16

for record in FIGURE_REGISTRY:

    verify_hash(
        FIG / record["pdf"],
        record["pdf_sha256"]
    )

    verify_hash(
        FIG / record["png"],
        record["png_sha256"]
    )

for record in TABLE_REGISTRY:

    verify_hash(
        TAB / record["filename"],
        record["sha256"]
    )

print("\nAll publication artifact hashes: PASS",
      flush=True)


# ------------------------------------------------------------
# 10. Final publication evidence report
# ------------------------------------------------------------

verify_hash(
    PRED_PATH,
    r85["prediction_sha256"]
)

for filename, digest in r86["output_sha256"].items():
    verify_hash(STATS / filename, digest)

report = {
    "status": "EXPANDED_PUBLICATION_EVIDENCE_PASS",

    "candidate_figures": len(FIGURE_REGISTRY),

    "vector_pdf_figures": 8,

    "high_resolution_png_figures": 8,

    "png_dpi": 600,

    "aggregate_tables": len(TABLE_REGISTRY),

    "models_compared": 9,

    "test_patients": 2735,

    "statistical_analysis_recomputed": False,

    "v4_best_observed_metrics": 7,

    "nominal_holm_significant_primary_contrasts":
        int(contrasts["nominal_holm_reject"].sum()),

    "unstratified_positive_ci_contrasts":
        unstratified_positive,

    "figure_manifest_sha256":
        sha256_file(fig_manifest),

    "table_manifest_sha256":
        sha256_file(table_manifest),

    "numerical_evidence_sha256":
        sha256_file(NUMERICAL_PATH),

    "reporting_rules_sha256":
        sha256_file(RULES_PATH),

    "unified_report_sha256":
        sha256_file(R85),

    "statistical_report_sha256":
        sha256_file(R86),

    "patient_level_files_exported": False,

    "original_evidence_modified": False,

    "training_executed": False,

    "inference_executed": False,

    "figure_visual_review_pending": True,

    "formal_disclosure_review_pending": True,

    "elapsed_seconds":
        time.time() - START
}

save_json(
    PUB / "cell87_report.json",
    report
)

print("\n" + "=" * 75)
print("CELL 87 — FINAL REPORT")
print("=" * 75)

print(
    json.dumps(report, indent=2),
    flush=True
)

print("\nPublication evidence: FULL PASS")
print("Figures:", FIG)
print("Tables:", TAB)
print("Training executed: NO")
print("Inference executed: NO")

# =================================================================
