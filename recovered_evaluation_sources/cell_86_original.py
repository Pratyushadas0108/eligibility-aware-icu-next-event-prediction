# CELL 86 — EXPANDED NINE-MODEL STATISTICAL ANALYSIS
# 5000 PAIRED BOOTSTRAP REPLICATES
# CPU | 100 GB ACCOUNT
# NO TRAINING | NO INFERENCE | NO DRIVE SEARCH
# ============================================================

from pathlib import Path
import json
import time
import hashlib

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

START = time.time()

ROOT = Path("/content/drive/MyDrive")
OUT = ROOT / "paper2_complete_test_extension"

UNIFIED = (
    OUT / "final_matched_comparison"
    / "unified_nine_model_evaluation"
)

STATS = OUT / "expanded_statistical_analysis"
STATS.mkdir(parents=True, exist_ok=True)

B = 5000
SEED = 2026
ALPHA = 0.05

print("=" * 75, flush=True)
print("CELL 86 — EXPANDED STATISTICAL ANALYSIS", flush=True)
print("=" * 75, flush=True)


# ------------------------------------------------------------
# 1. Utilities
# ------------------------------------------------------------

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))


def verify_hash(path, expected):

    assert sha256_file(path) == expected, str(path)


# ------------------------------------------------------------
# 2. Verify complete unified evidence
# ------------------------------------------------------------

REPORT_PATH = UNIFIED / "cell85B_report.json"

previous = read_json(REPORT_PATH)

assert previous["status"] == (
    "NINE_MODEL_MATCHED_COMPARISON_PASS"
)

assert previous["models_compared"] == 9

assert previous["unique_test_patients"] == 2735

assert previous["one_stay_per_patient"]

assert previous["all_prediction_hashes_verified"]

assert previous["all_model_memberships_exact_match"]

assert previous["all_model_labels_exact_match"]

for name, digest in previous["output_sha256"].items():

    verify_hash(UNIFIED / name, digest)

PRED_PATH = Path(previous["prediction_file"])

EXPECTED_PRED_HASH = (
    "9ee09a30258bf565a7c3d48166d38f215"
    "74441c9edf9e7c119a35a3c30d29a47"
)

verify_hash(PRED_PATH, EXPECTED_PRED_HASH)

assert previous["prediction_sha256"] == EXPECTED_PRED_HASH

with np.load(PRED_PATH, allow_pickle=False) as a:

    IDS = a["stay_ids"].copy()

    SUBJECTS = a["subject_ids"].copy()

    Y = a["labels"].astype(np.int64)

    MODEL_IDS = a["model_ids"].tolist()

    MODEL_NAMES = a["model_names"].tolist()

    CLASS_NAMES = a["class_names"].tolist()

    P = a["probabilities"].astype(np.float64)

N = len(Y)
M = len(MODEL_IDS)
C = len(CLASS_NAMES)

assert (N, M, C) == (2735, 9, 4)

assert len(np.unique(IDS)) == N

assert len(np.unique(SUBJECTS)) == N

assert P.shape == (9, 2735, 4)

assert np.isfinite(P).all()

assert (P >= 0).all()

assert np.abs(
    P.sum(axis=2) - 1
).max() <= 1e-6

assert np.array_equal(
    np.bincount(Y, minlength=4),
    [480, 1993, 148, 114]
)

V4_IDX = MODEL_IDS.index("V4")

FT_IDX = MODEL_IDS.index("B02-B")

RANDOM_IDX = MODEL_IDS.index("B02-C")

FROZEN_IDX = MODEL_IDS.index("B02-A")

print("\nUnified prediction archive: HASH PASS", flush=True)

print("Models:", M, flush=True)
print("Unique patients:", N, flush=True)
print("Class counts:", np.bincount(Y), flush=True)


# ------------------------------------------------------------
# 3. Recover original statistical protocol
# ------------------------------------------------------------

ORIGINAL_PROTOCOL_PATH = (
    UNIFIED / "original_statistical_protocol.json"
)

verify_hash(
    ORIGINAL_PROTOCOL_PATH,
    previous["original_bootstrap_protocol_sha256"]
)

old_protocol = read_json(ORIGINAL_PROTOCOL_PATH)

assert old_protocol["bootstrap_draws"] == B

assert old_protocol["bootstrap_seed"] == SEED

assert old_protocol["paired_resampling"]

assert old_protocol["class_stratified"]

assert old_protocol["one_stay_per_subject"]

print("Original statistical protocol: HASH PASS", flush=True)


# ------------------------------------------------------------
# 4. Freeze expanded statistical analysis specification
# ------------------------------------------------------------

COMPARATOR_INDICES = [

    i for i in range(M)
    if i != V4_IDX
]

protocol = {

    "status":
        "EXPANDED_EXPLORATORY_PROTOCOL_SPECIFIED",

    "models": MODEL_NAMES,

    "model_ids": MODEL_IDS,

    "population": N,

    "primary_metric":
        "Four-class macro average precision",

    "bootstrap_draws": B,

    "bootstrap_seed": SEED,

    "resampling_unit": "individual_patient",

    "one_stay_per_subject": True,

    "paired_resampling": True,

    "primary_resampling": "class_stratified",

    "sensitivity_resampling": "unstratified",

    "confidence_interval": "95% percentile",

    "primary_contrasts": [

        "V4 vs " + MODEL_NAMES[i]

        for i in COMPARATOR_INDICES
    ],

    "multiplicity_correction":
        "Holm across eight V4 macro-AP contrasts",

    "approximate_p_value_method":
        "Two-sided centered bootstrap null approximation "
        "with plus-one correction",

    "confidence_intervals_multiplicity_adjusted":
        False,

    "secondary_metrics":
        "Exploratory percentile intervals",

    "pretraining_contrasts":
        "Fine-tuned vs random MOMENT; "
        "fine-tuned vs frozen MOMENT",

    "class_specific_intervals":
        "Exploratory unadjusted",

    "previous_test_results_already_examined":
        True,

    "pre_registered_before_test_results":
        False,

    "independent_confirmatory_evidence":
        False,

    "uncertainty_accounts_for_model_selection":
        False,

    "test_based_model_selection":
        False,

    "prediction_sha256":
        EXPECTED_PRED_HASH
}

PROTOCOL_PATH = STATS / "expanded_statistical_protocol.json"

save_json(PROTOCOL_PATH, protocol)

print("Expanded statistical protocol: SAVED", flush=True)


# ------------------------------------------------------------
# 5. Prepare exact weighted ranking calculations
# ------------------------------------------------------------

# A bootstrap sample containing repeated patients can
# be represented by integer sample weights.
#
# Probability rankings are computed once.
# Equal-score groups are handled explicitly to reproduce
# sklearn's non-interpolated average precision.

ONEHOT = np.eye(C, dtype=np.float64)[Y]

ranking_cache = {}


def prepare_ranking(binary, scores):

    order = np.argsort(
        -scores,
        kind="mergesort"
    )

    sorted_scores = scores[order]

    sorted_binary = binary[order].astype(
        np.float64
    )

    group_ends = np.flatnonzero(

        np.r_[

            sorted_scores[:-1]
            != sorted_scores[1:],

            True
        ]
    )

    return {

        "order": order,

        "binary": sorted_binary,

        "ends": group_ends
    }


def weighted_ap_auc(weights, cache):

    ordered_weights = weights[
        cache["order"]
    ].astype(np.float64)

    positive = (

        ordered_weights
        * cache["binary"]
    )

    negative = (

        ordered_weights
        * (1.0 - cache["binary"])
    )

    tp = np.cumsum(positive)[
        cache["ends"]
    ]

    fp = np.cumsum(negative)[
        cache["ends"]
    ]

    total_positive = tp[-1]
    total_negative = fp[-1]

    if total_positive <= 0 or total_negative <= 0:

        return np.nan, np.nan

    precision = np.divide(

        tp,

        tp + fp,

        out=np.zeros_like(tp),

        where=(tp + fp) > 0
    )

    positive_increment = np.diff(
        tp, prepend=0.0
    )

    ap = np.sum(

        precision * positive_increment

    ) / total_positive

    negative_increment = np.diff(
        fp, prepend=0.0
    )

    previous_tp = tp - positive_increment

    auc = np.sum(

        negative_increment

        * (

            previous_tp

            + 0.5 * positive_increment
        )

    ) / (total_positive * total_negative)

    return float(ap), float(auc)


for m in range(M):

    for c in range(C):

        ranking_cache[(m, c)] = prepare_ranking(

            ONEHOT[:, c],

            P[m, :, c]
        )

print("\nPrecomputed ranking caches:", len(ranking_cache), flush=True)


# ------------------------------------------------------------
# 6. Validate optimized metrics against sklearn
# ------------------------------------------------------------

unit_weights = np.ones(
    N, dtype=np.int64
)

POINT_CLASS_AP = np.zeros((M, C))

POINT_CLASS_AUC = np.zeros((M, C))

maximum_ap_error = 0.0

maximum_auc_error = 0.0

for m in range(M):

    for c in range(C):

        ap, auc = weighted_ap_auc(

            unit_weights,

            ranking_cache[(m, c)]
        )

        expected_ap = average_precision_score(

            ONEHOT[:, c],

            P[m, :, c]
        )

        expected_auc = roc_auc_score(

            ONEHOT[:, c],

            P[m, :, c]
        )

        maximum_ap_error = max(

            maximum_ap_error,

            abs(ap - expected_ap)
        )

        maximum_auc_error = max(

            maximum_auc_error,

            abs(auc - expected_auc)
        )

        POINT_CLASS_AP[m, c] = ap

        POINT_CLASS_AUC[m, c] = auc

assert maximum_ap_error < 1e-10

assert maximum_auc_error < 1e-10

print("Optimized AP implementation: PASS", flush=True)

print("Maximum AP error:", maximum_ap_error, flush=True)

print("Optimized AUROC implementation: PASS", flush=True)

print("Maximum AUROC error:", maximum_auc_error, flush=True)


# ------------------------------------------------------------
# 7. Validate repeated-patient and tied-score behavior
# ------------------------------------------------------------

check_rng = np.random.default_rng(9917)

maximum_weighted_ap_error = 0.0

maximum_weighted_auc_error = 0.0

for trial in range(5):

    idx = check_rng.integers(
        0, N, size=N
    )

    weights = np.bincount(
        idx, minlength=N
    )

    for m in range(M):

        for c in range(C):

            ap, auc = weighted_ap_auc(

                weights,

                ranking_cache[(m, c)]
            )

            expected_ap = average_precision_score(

                ONEHOT[idx, c],

                P[m, idx, c]
            )

            expected_auc = roc_auc_score(

                ONEHOT[idx, c],

                P[m, idx, c]
            )

            maximum_weighted_ap_error = max(

                maximum_weighted_ap_error,

                abs(ap - expected_ap)
            )

            maximum_weighted_auc_error = max(

                maximum_weighted_auc_error,

                abs(auc - expected_auc)
            )

assert maximum_weighted_ap_error < 1e-10

assert maximum_weighted_auc_error < 1e-10

# Explicit equal-score regression test.

toy_y = np.array([1, 0, 1, 0, 1, 0])

toy_p = np.array([0.8, 0.8, 0.4, 0.4, 0.1, 0.1])

toy_w = np.array([2, 1, 0, 3, 1, 0])

toy_idx = np.repeat(
    np.arange(len(toy_y)),
    toy_w
)

toy_ap, toy_auc = weighted_ap_auc(

    toy_w,

    prepare_ranking(toy_y, toy_p)
)

assert abs(

    toy_ap - average_precision_score(

        toy_y[toy_idx], toy_p[toy_idx]
    )

) < 1e-10

assert abs(

    toy_auc - roc_auc_score(

        toy_y[toy_idx], toy_p[toy_idx]
    )

) < 1e-10

print("Weighted bootstrap metric replay: PASS", flush=True)

print("Equal-score tie handling: PASS", flush=True)


# ------------------------------------------------------------
# 8. Precompute secondary metric inputs
# ------------------------------------------------------------

ARGMAX = P.argmax(axis=2)

NORMALIZED = P / P.sum(
    axis=2, keepdims=True
)

BRIER_PER_PATIENT = np.square(

    P - ONEHOT[None, :, :]

).sum(axis=2)

TRUE_PROBABILITIES = NORMALIZED[

    np.arange(M)[:, None],

    np.arange(N)[None, :],

    Y[None, :]
]

LOSS_PER_PATIENT = -np.log(

    np.clip(

        TRUE_PROBABILITIES,

        np.finfo(np.float64).eps,

        1.0
    )
)

CONFUSION_CODES = (

    Y[None, :] * C

    + ARGMAX
)

METRIC_NAMES = [

    "macro_ap",

    "macro_auroc",

    "accuracy",

    "balanced_accuracy",

    "macro_f1",

    "multiclass_brier_sum",

    "log_loss"
]


def weighted_secondary(weights, m):

    cm = np.bincount(

        CONFUSION_CODES[m],

        weights=weights,

        minlength=C*C

    ).reshape(C, C)

    tp = np.diag(cm)

    true_counts = cm.sum(axis=1)

    pred_counts = cm.sum(axis=0)

    recall = np.divide(

        tp,

        true_counts,

        out=np.zeros(C),

        where=true_counts > 0
    )

    f1 = np.divide(

        2 * tp,

        true_counts + pred_counts,

        out=np.zeros(C),

        where=(true_counts + pred_counts) > 0
    )

    return np.array([

        tp.sum() / weights.sum(),

        recall.mean(),

        f1.mean(),

        np.dot(

            weights,

            BRIER_PER_PATIENT[m]

        ) / weights.sum(),

        np.dot(

            weights,

            LOSS_PER_PATIENT[m]

        ) / weights.sum()
    ])


POINT = np.zeros((M, len(METRIC_NAMES)))

for m in range(M):

    POINT[m, 0] = POINT_CLASS_AP[m].mean()

    POINT[m, 1] = POINT_CLASS_AUC[m].mean()

    POINT[m, 2:] = weighted_secondary(

        unit_weights, m
    )

# Verify every point estimate against Cell 85B.

old_metrics = pd.read_csv(

    UNIFIED / "nine_model_test_metrics.csv"

).set_index("model_id")

for m, model_id in enumerate(MODEL_IDS):

    for k, metric in enumerate(METRIC_NAMES):

        expected = float(

            old_metrics.loc[model_id, metric]
        )

        assert abs(

            expected - POINT[m, k]

        ) < 1e-10, (

            model_id, metric,

            expected, POINT[m, k]
        )

print("All 63 aggregate point estimates: EXACT REPLAY PASS", flush=True)


# ------------------------------------------------------------
# 9. Prepare paired bootstrap resampling
# ------------------------------------------------------------

CLASS_INDICES = [

    np.flatnonzero(Y == c)

    for c in range(C)
]

STRATIFIED_RNG = np.random.default_rng(SEED)

UNSTRATIFIED_RNG = np.random.default_rng(SEED + 1)

CLASS_AP = np.empty((B, M, C))

CLASS_AUC = np.empty((B, M, C))

BOOT_METRICS = np.empty(

    (B, M, len(METRIC_NAMES))
)

UNSTRATIFIED_AP = np.empty((B, M))

print("\nStarting paired bootstrap analysis", flush=True)

print("Stratified draws:", B, flush=True)

print("Unstratified sensitivity draws:", B, flush=True)


# ------------------------------------------------------------
# 10. Stratified paired bootstrap
# ------------------------------------------------------------

bootstrap_started = time.time()

for b in range(B):

    sampled_indices = np.concatenate([

        STRATIFIED_RNG.choice(

            ids,

            size=len(ids),

            replace=True
        )

        for ids in CLASS_INDICES
    ])

    weights = np.bincount(

        sampled_indices,

        minlength=N
    )

    assert weights.sum() == N

    for m in range(M):

        for c in range(C):

            ap, auc = weighted_ap_auc(

                weights,

                ranking_cache[(m, c)]
            )

            CLASS_AP[b, m, c] = ap

            CLASS_AUC[b, m, c] = auc

        BOOT_METRICS[b, m, 0] = (

            CLASS_AP[b, m].mean()
        )

        BOOT_METRICS[b, m, 1] = (

            CLASS_AUC[b, m].mean()
        )

        BOOT_METRICS[b, m, 2:] = (

            weighted_secondary(weights, m)
        )

    if (b + 1) % 250 == 0:

        elapsed = time.time() - bootstrap_started

        rate = (b + 1) / max(elapsed, 1e-9)

        remaining = (B - b - 1) / rate

        print(

            f"STRATIFIED {b+1}/{B}"

            f" | Elapsed: {elapsed:.1f}s"

            f" | Estimated remaining: {remaining:.1f}s",

            flush=True
        )

assert np.isfinite(BOOT_METRICS).all()

assert np.isfinite(CLASS_AP).all()

assert np.isfinite(CLASS_AUC).all()

print("\nStratified bootstrap: COMPLETE", flush=True)


# ------------------------------------------------------------
# 11. Unstratified sensitivity bootstrap
# ------------------------------------------------------------

sensitivity_started = time.time()

skipped_draws = 0

b = 0

while b < B:

    sampled_indices = UNSTRATIFIED_RNG.integers(

        0, N, size=N
    )

    weights = np.bincount(

        sampled_indices,

        minlength=N
    )

    counts = np.bincount(

        Y,

        weights=weights,

        minlength=C
    )

    if (counts == 0).any():

        skipped_draws += 1

        continue

    for m in range(M):

        class_scores = [

            weighted_ap_auc(

                weights,

                ranking_cache[(m, c)]

            )[0]

            for c in range(C)
        ]

        UNSTRATIFIED_AP[b, m] = np.mean(

            class_scores
        )

    b += 1

    if b % 250 == 0:

        elapsed = time.time() - sensitivity_started

        print(

            f"UNSTRATIFIED {b}/{B}"

            f" | Elapsed: {elapsed:.1f}s",

            flush=True
        )

assert np.isfinite(UNSTRATIFIED_AP).all()

print("\nUnstratified sensitivity: COMPLETE", flush=True)


# ------------------------------------------------------------
# 12. Statistical utilities
# ------------------------------------------------------------

def percentile_ci(draws):

    lower, upper = np.quantile(

        draws,

        [0.025, 0.975]
    )

    return float(lower), float(upper)


def approximate_bootstrap_p(draws, observed):

    # Center the bootstrap distribution at the null.
    # This is an approximate two-sided bootstrap test,
    # not a permutation test.

    centered = draws - observed

    extreme = np.sum(

        np.abs(centered) >= abs(observed)
    )

    return float(

        (extreme + 1) / (len(draws) + 1)
    )


def holm_adjust(p_values):

    p_values = np.asarray(

        p_values,

        dtype=np.float64
    )

    k = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted = np.maximum.accumulate(

        (k - np.arange(k)) * sorted_p
    )

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty_like(adjusted)

    result[order] = adjusted

    return result


# ------------------------------------------------------------
# 13. Model-level confidence intervals
# ------------------------------------------------------------

interval_rows = []

for m in range(M):

    for k, metric in enumerate(METRIC_NAMES):

        draws = BOOT_METRICS[:, m, k]

        lower, upper = percentile_ci(draws)

        interval_rows.append({

            "model_id": MODEL_IDS[m],

            "model": MODEL_NAMES[m],

            "metric": metric,

            "estimate": float(POINT[m, k]),

            "lower_95": lower,

            "upper_95": upper,

            "bootstrap_mean": float(draws.mean()),

            "bootstrap_sd": float(

                draws.std(ddof=1)
            ),

            "bootstrap_draws": B
        })

MODEL_INTERVALS = pd.DataFrame(interval_rows)

assert len(MODEL_INTERVALS) == 63


# ------------------------------------------------------------
# 14. Eight primary V4 comparisons
# ------------------------------------------------------------

contrast_rows = []

for m in COMPARATOR_INDICES:

    observed = POINT[V4_IDX, 0] - POINT[m, 0]

    draws = (

        BOOT_METRICS[:, V4_IDX, 0]

        - BOOT_METRICS[:, m, 0]
    )

    lower, upper = percentile_ci(draws)

    unstratified_draws = (

        UNSTRATIFIED_AP[:, V4_IDX]

        - UNSTRATIFIED_AP[:, m]
    )

    sensitivity_lower, sensitivity_upper = (

        percentile_ci(unstratified_draws)
    )

    contrast_rows.append({

        "comparator_id": MODEL_IDS[m],

        "comparator": MODEL_NAMES[m],

        "contrast": "V4 vs " + MODEL_NAMES[m],

        "v4_macro_ap": float(POINT[V4_IDX, 0]),

        "comparator_macro_ap": float(POINT[m, 0]),

        "absolute_improvement": float(observed),

        "relative_improvement_percent":

            float(observed / POINT[m, 0] * 100),

        "lower_95": lower,

        "upper_95": upper,

        "ci_excludes_zero": bool(

            lower > 0 or upper < 0
        ),

        "bootstrap_fraction_v4_better":

            float((draws > 0).mean()),

        "approximate_p_value":

            approximate_bootstrap_p(draws, observed),

        "unstratified_lower_95":

            sensitivity_lower,

        "unstratified_upper_95":

            sensitivity_upper,

        "independent_confirmation": False
    })

CONTRASTS = pd.DataFrame(contrast_rows)

CONTRASTS["holm_adjusted_p"] = holm_adjust(

    CONTRASTS["approximate_p_value"]
)

CONTRASTS["nominal_holm_reject"] = (

    CONTRASTS["holm_adjusted_p"] < ALPHA
)

CONTRASTS = CONTRASTS.sort_values(

    "comparator_macro_ap",

    ascending=False
).reset_index(drop=True)

assert len(CONTRASTS) == 8

print("\n" + "=" * 75, flush=True)

print("FINAL EIGHT V4 PAIRED COMPARISONS", flush=True)

print("=" * 75, flush=True)

print(

    CONTRASTS[[

        "comparator",

        "absolute_improvement",

        "lower_95",

        "upper_95",

        "holm_adjusted_p",

        "nominal_holm_reject"

    ]].to_string(index=False),

    flush=True
)


# ------------------------------------------------------------
# 15. Per-class model confidence intervals
# ------------------------------------------------------------

class_interval_rows = []

for m in range(M):

    for c in range(C):

        for metric, point_values, draws in [

            (

                "average_precision",

                POINT_CLASS_AP,

                CLASS_AP
            ),

            (

                "auroc",

                POINT_CLASS_AUC,

                CLASS_AUC
            )
        ]:

            lower, upper = percentile_ci(

                draws[:, m, c]
            )

            class_interval_rows.append({

                "model_id": MODEL_IDS[m],

                "model": MODEL_NAMES[m],

                "class_index": c,

                "class": CLASS_NAMES[c],

                "metric": metric,

                "estimate": float(

                    point_values[m, c]
                ),

                "lower_95": lower,

                "upper_95": upper,

                "exploratory_unadjusted": True
            })

CLASS_INTERVALS = pd.DataFrame(

    class_interval_rows
)

assert len(CLASS_INTERVALS) == 72


# ------------------------------------------------------------
# 16. V4 per-class paired differences
# ------------------------------------------------------------

class_contrast_rows = []

for m in COMPARATOR_INDICES:

    for c in range(C):

        for metric, point_values, draws in [

            (

                "average_precision",

                POINT_CLASS_AP,

                CLASS_AP
            ),

            (

                "auroc",

                POINT_CLASS_AUC,

                CLASS_AUC
            )
        ]:

            observed = (

                point_values[V4_IDX, c]

                - point_values[m, c]
            )

            difference_draws = (

                draws[:, V4_IDX, c]

                - draws[:, m, c]
            )

            lower, upper = percentile_ci(

                difference_draws
            )

            class_contrast_rows.append({

                "comparator_id": MODEL_IDS[m],

                "comparator": MODEL_NAMES[m],

                "class_index": c,

                "class": CLASS_NAMES[c],

                "metric": metric,

                "v4_estimate": float(

                    point_values[V4_IDX, c]
                ),

                "comparator_estimate": float(

                    point_values[m, c]
                ),

                "v4_minus_comparator":

                    float(observed),

                "lower_95": lower,

                "upper_95": upper,

                "ci_excludes_zero": bool(

                    lower > 0 or upper < 0
                ),

                "exploratory_unadjusted": True
            })

CLASS_CONTRASTS = pd.DataFrame(

    class_contrast_rows
)

assert len(CLASS_CONTRASTS) == 64


# ------------------------------------------------------------
# 17. Secondary aggregate metric comparisons
# ------------------------------------------------------------

secondary_rows = []

for m in COMPARATOR_INDICES:

    for k in range(1, len(METRIC_NAMES)):

        metric = METRIC_NAMES[k]

        lower_is_better = metric in {

            "multiclass_brier_sum",

            "log_loss"
        }

        direction = -1 if lower_is_better else 1

        observed = direction * (

            POINT[V4_IDX, k] - POINT[m, k]
        )

        draws = direction * (

            BOOT_METRICS[:, V4_IDX, k]

            - BOOT_METRICS[:, m, k]
        )

        lower, upper = percentile_ci(draws)

        secondary_rows.append({

            "comparator_id": MODEL_IDS[m],

            "comparator": MODEL_NAMES[m],

            "metric": metric,

            "v4_estimate": float(POINT[V4_IDX, k]),

            "comparator_estimate": float(POINT[m, k]),

            "v4_favorable_difference":

                float(observed),

            "lower_95": lower,

            "upper_95": upper,

            "positive_favors_v4": True,

            "exploratory_unadjusted": True
        })

SECONDARY_CONTRASTS = pd.DataFrame(

    secondary_rows
)

assert len(SECONDARY_CONTRASTS) == 48


# ------------------------------------------------------------
# 18. MOMENT pretraining and fine-tuning contrasts
# ------------------------------------------------------------

pretraining_rows = []

for a, b, name in [

    (

        FT_IDX,

        RANDOM_IDX,

        "Fine-tuned pretrained vs trained random MOMENT"
    ),

    (

        FT_IDX,

        FROZEN_IDX,

        "Fine-tuned vs frozen pretrained MOMENT"
    )
]:

    observed = POINT[a, 0] - POINT[b, 0]

    draws = (

        BOOT_METRICS[:, a, 0]

        - BOOT_METRICS[:, b, 0]
    )

    lower, upper = percentile_ci(draws)

    pretraining_rows.append({

        "contrast": name,

        "absolute_difference": float(observed),

        "relative_improvement_percent":

            float(observed / POINT[b, 0] * 100),

        "lower_95": lower,

        "upper_95": upper,

        "approximate_p_value":

            approximate_bootstrap_p(draws, observed),

        "exploratory": True
    })

PRETRAINING = pd.DataFrame(pretraining_rows)

PRETRAINING["holm_adjusted_p_separate_family"] = (

    holm_adjust(

        PRETRAINING["approximate_p_value"]
    )
)

print("\nMOMENT PRETRAINING AND FINE-TUNING CONTRASTS")

print(PRETRAINING.to_string(index=False), flush=True)


# ------------------------------------------------------------
# 19. Compare with original five-model statistical results
# ------------------------------------------------------------

OLD_STATS = (

    ROOT / "MIMIC_A100_Training_Outputs"

    / "08_final_evaluation"

    / "CELL_073_test_statistics"
)

OLD_DRAWS = OLD_STATS / "test_bootstrap_draws.npz"

verify_hash(

    OLD_DRAWS,

    previous["original_bootstrap_draws_sha256"]
)

OLD_CONTRASTS = pd.read_csv(

    OLD_STATS / "paired_test_macro_ap_comparisons.csv"
)

old_name_to_id = {

    "V4 vs XGBoost": "XGB",

    "V4 vs Original Transformer": "ORIGINAL",

    "V4 vs Standard Transformer": "STANDARD",

    "V4 vs Logistic regression": "LOGISTIC"
}

replay_rows = []

for row in OLD_CONTRASTS.itertuples():

    model_id = old_name_to_id.get(row.contrast)

    if model_id is None:

        continue

    new = CONTRASTS.loc[

        CONTRASTS["comparator_id"].eq(model_id)

    ].iloc[0]

    point_error = abs(

        row.absolute_improvement

        - new["absolute_improvement"]
    )

    assert point_error < 1e-6

    replay_rows.append({

        "contrast": row.contrast,

        "original_difference":

            float(row.absolute_improvement),

        "expanded_difference":

            float(new["absolute_improvement"]),

        "point_estimate_error":

            float(point_error),

        "original_lower_95":

            float(row.lower_95),

        "original_upper_95":

            float(row.upper_95),

        "expanded_lower_95":

            float(new["lower_95"]),

        "expanded_upper_95":

            float(new["upper_95"]),

        "original_holm_p":

            float(row.holm_adjusted_p),

        "expanded_holm_p":

            float(new["holm_adjusted_p"]),

        "original_reject":

            bool(row.nominal_holm_reject),

        "expanded_reject":

            bool(new["nominal_holm_reject"])
    })

ORIGINAL_COMPARISON = pd.DataFrame(replay_rows)

assert len(ORIGINAL_COMPARISON) == 4

print("\nORIGINAL STATISTICAL RESULT CONSISTENCY")

print(ORIGINAL_COMPARISON.to_string(index=False), flush=True)

# Bootstrap intervals and p-values are not required to be
# identical to the earlier implementation because the
# expanded calculation uses explicitly defined resampling
# and centered-bootstrap testing.


# ------------------------------------------------------------
# 20. Unstratified model-level sensitivity
# ------------------------------------------------------------

sensitivity_rows = []

for m in range(M):

    lower, upper = percentile_ci(

        UNSTRATIFIED_AP[:, m]
    )

    strat_lower, strat_upper = percentile_ci(

        BOOT_METRICS[:, m, 0]
    )

    sensitivity_rows.append({

        "model_id": MODEL_IDS[m],

        "model": MODEL_NAMES[m],

        "macro_ap": float(POINT[m, 0]),

        "stratified_lower_95": strat_lower,

        "stratified_upper_95": strat_upper,

        "unstratified_lower_95": lower,

        "unstratified_upper_95": upper
    })

SENSITIVITY = pd.DataFrame(sensitivity_rows)


# ------------------------------------------------------------
# 21. Save bootstrap draws
# ------------------------------------------------------------

DRAWS_PATH = STATS / "expanded_bootstrap_draws.npz"

np.savez_compressed(

    DRAWS_PATH,

    model_ids=np.asarray(MODEL_IDS),

    model_names=np.asarray(MODEL_NAMES),

    class_names=np.asarray(CLASS_NAMES),

    metric_names=np.asarray(METRIC_NAMES),

    point_metrics=POINT,

    point_class_ap=POINT_CLASS_AP,

    point_class_auc=POINT_CLASS_AUC,

    stratified_metrics=BOOT_METRICS,

    stratified_class_ap=CLASS_AP,

    stratified_class_auc=CLASS_AUC,

    unstratified_macro_ap=UNSTRATIFIED_AP
)

with np.load(DRAWS_PATH, allow_pickle=False) as a:

    assert np.array_equal(

        a["stratified_metrics"], BOOT_METRICS
    )

    assert np.array_equal(

        a["stratified_class_ap"], CLASS_AP
    )

    assert np.array_equal(

        a["unstratified_macro_ap"], UNSTRATIFIED_AP
    )

print("\nBootstrap artifact integrity: PASS", flush=True)


# ------------------------------------------------------------
# 22. Save statistical tables
# ------------------------------------------------------------

TABLES = {

    "nine_model_confidence_intervals.csv":

        MODEL_INTERVALS,

    "v4_paired_macro_ap_comparisons.csv":

        CONTRASTS,

    "per_class_confidence_intervals.csv":

        CLASS_INTERVALS,

    "v4_paired_class_comparisons.csv":

        CLASS_CONTRASTS,

    "v4_secondary_metric_comparisons.csv":

        SECONDARY_CONTRASTS,

    "moment_pretraining_contrasts.csv":

        PRETRAINING,

    "original_statistical_consistency.csv":

        ORIGINAL_COMPARISON,

    "unstratified_bootstrap_sensitivity.csv":

        SENSITIVITY
}

output_hashes = {}

for filename, table in TABLES.items():

    path = STATS / filename

    table.to_csv(path, index=False)

    output_hashes[filename] = sha256_file(path)

output_hashes[PROTOCOL_PATH.name] = (

    sha256_file(PROTOCOL_PATH)
)

output_hashes[DRAWS_PATH.name] = (

    sha256_file(DRAWS_PATH)
)


# ------------------------------------------------------------
# 23. Display final model confidence intervals
# ------------------------------------------------------------

PRIMARY_INTERVALS = MODEL_INTERVALS.loc[

    MODEL_INTERVALS["metric"].eq("macro_ap")

].sort_values("estimate", ascending=False)

print("\n" + "=" * 75)

print("NINE-MODEL MACRO-AP CONFIDENCE INTERVALS")

print("=" * 75)

print(

    PRIMARY_INTERVALS[[

        "model",

        "estimate",

        "lower_95",

        "upper_95"

    ]].to_string(index=False),

    flush=True
)

significant = CONTRASTS.loc[

    CONTRASTS["nominal_holm_reject"],

    "comparator"

].tolist()

non_significant = CONTRASTS.loc[

    ~CONTRASTS["nominal_holm_reject"],

    "comparator"

].tolist()

print(

    "\nNominal Holm-adjusted significant contrasts:",

    len(significant), "/", len(CONTRASTS),

    flush=True
)

print("Significant:", significant, flush=True)

print("Not significant:", non_significant, flush=True)


# ------------------------------------------------------------
# 24. Verify source artifacts unchanged
# ------------------------------------------------------------

verify_hash(PRED_PATH, EXPECTED_PRED_HASH)

for filename, digest in previous["output_sha256"].items():

    verify_hash(UNIFIED / filename, digest)

verify_hash(

    OLD_DRAWS,

    previous["original_bootstrap_draws_sha256"]
)


# ------------------------------------------------------------
# 25. Final statistical evidence report
# ------------------------------------------------------------

report = {

    "status":

        "EXPANDED_NINE_MODEL_STATISTICS_PASS",

    "models_compared": M,

    "test_population": N,

    "unique_patients": len(np.unique(SUBJECTS)),

    "one_stay_per_subject": True,

    "stratified_bootstrap_draws": B,

    "unstratified_bootstrap_draws": B,

    "unstratified_skipped_draws": skipped_draws,

    "bootstrap_seed": SEED,

    "paired_resampling": True,

    "sampling_unit": "individual_patient",

    "primary_metric": "macro_ap",

    "primary_contrasts": len(CONTRASTS),

    "holm_adjustment_family_size": 8,

    "nominal_holm_significant_contrasts":

        len(significant),

    "significant_comparators": significant,

    "non_significant_comparators": non_significant,

    "all_primary_point_differences_favor_v4":

        bool(

            (CONTRASTS["absolute_improvement"] > 0).all()
        ),

    "all_primary_ci_lower_bounds_positive":

        bool((CONTRASTS["lower_95"] > 0).all()),

    "model_metric_intervals": len(MODEL_INTERVALS),

    "class_metric_intervals": len(CLASS_INTERVALS),

    "class_paired_contrasts": len(CLASS_CONTRASTS),

    "secondary_metric_contrasts":

        len(SECONDARY_CONTRASTS),

    "moment_pretraining_contrasts":

        len(PRETRAINING),

    "point_metric_replay_pass": True,

    "weighted_metric_replay_pass": True,

    "tie_handling_pass": True,

    "maximum_ap_replay_error": maximum_ap_error,

    "maximum_auroc_replay_error": maximum_auc_error,

    "maximum_weighted_ap_replay_error":

        maximum_weighted_ap_error,

    "maximum_weighted_auroc_replay_error":

        maximum_weighted_auc_error,

    "original_four_contrasts_point_replay_pass":

        True,

    "original_bootstrap_draws_hash_verified":

        True,

    "original_artifacts_modified": False,

    "previously_exposed_test_population": True,

    "independent_confirmatory_evidence": False,

    "uncertainty_accounts_for_model_selection": False,

    "secondary_intervals_exploratory": True,

    "training_executed": False,

    "inference_executed": False,

    "test_based_model_selection": False,

    "prediction_sha256": EXPECTED_PRED_HASH,

    "unified_report_sha256":

        sha256_file(REPORT_PATH),

    "output_sha256": output_hashes,

    "elapsed_seconds": time.time() - START
}

save_json(

    STATS / "cell86_report.json",

    report
)

print("\n" + "=" * 75)

print("CELL 86 — FINAL STATISTICAL REPORT")

print("=" * 75)

print(

    json.dumps(report, indent=2),

    flush=True
)

print("\nEXPANDED STATISTICAL ANALYSIS: FULL PASS")

print("Training executed: NO")

print("Model inference executed: NO")

print("Original artifacts modified: NO")

print("Results directory:", STATS)

# =================================================================
