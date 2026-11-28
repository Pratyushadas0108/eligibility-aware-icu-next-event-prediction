# CELL 85B — FINAL UNIFIED NINE-MODEL COMPARISON
# 100 GB ACCOUNT | CPU
# NO TRAINING | NO INFERENCE | NO DRIVE SCANNING
# ============================================================

from pathlib import Path
import json
import time
import hashlib

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    confusion_matrix,
    precision_recall_fscore_support
)

START = time.time()

ROOT = Path("/content/drive/MyDrive")

OUT = ROOT / "paper2_complete_test_extension"

FINAL = OUT / "final_matched_comparison"

UNIFIED = FINAL / "unified_nine_model_evaluation"

UNIFIED.mkdir(parents=True, exist_ok=True)

OLD = (
    ROOT
    / "MIMIC_A100_Training_Outputs"
    / "08_final_evaluation"
)

FREEZE = OLD / "CELL_070_freeze"
INFERENCE = OLD / "CELL_071_final_inference"
COMPARISON = OLD / "CELL_072_matched_comparison"
STATISTICS = OLD / "CELL_073_test_statistics"

SEEDS = [2026, 2027, 2028]

CLASSES = [
    "No selected event",
    "AKI",
    "Invasive ventilation",
    "Vasopressor"
]

print("=" * 75, flush=True)
print("CELL 85B — UNIFIED NINE-MODEL COMPARISON", flush=True)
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

    return json.loads(
        Path(path).read_text()
    )


def save_json(path, data):

    path = Path(path)

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(data, indent=2)
    )

    temp.replace(path)


def verify_hash(path, expected):

    assert Path(path).is_file(), str(path)

    actual = sha256_file(path)

    assert actual == expected, (
        str(path),
        actual,
        expected
    )

    return actual


def probability_audit(p):

    p = np.asarray(
        p, dtype=np.float64
    )

    assert p.shape == (2735, 4)
    assert np.isfinite(p).all()
    assert (p >= 0).all()
    assert (p <= 1 + 1e-6).all()

    sums = p.sum(axis=1)

    error = float(
        np.abs(sums - 1).max()
    )

    assert error <= 1e-6

    return error, p / sums[:, None]


def metrics(y, p):

    p = np.asarray(
        p, dtype=np.float64
    )

    _, normalized = probability_audit(p)

    onehot = np.eye(4)[y]

    pred = p.argmax(axis=1)

    return {

        "n": int(len(y)),

        "macro_ap": float(
            average_precision_score(
                onehot, p, average="macro"
            )
        ),

        "macro_auroc": float(
            roc_auc_score(
                onehot, p, average="macro"
            )
        ),

        "accuracy": float(
            accuracy_score(y, pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),

        "macro_f1": float(
            f1_score(
                y, pred,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0
            )
        ),

        "multiclass_brier_sum": float(
            np.square(
                p - onehot
            ).sum(axis=1).mean()
        ),

        "log_loss": float(
            log_loss(
                y,
                normalized,
                labels=[0, 1, 2, 3]
            )
        )
    }


# ------------------------------------------------------------
# 2. Verify completed recovery stages
# ------------------------------------------------------------

report85 = read_json(
    FINAL / "cell85A_report.json"
)

reportR3 = read_json(
    FINAL
    / "direct_original_recovery"
    / "cell85AR3_report.json"
)

assert report85["status"] == (
    "CELL85A_ARTIFACT_INTEGRATION_COMPLETE"
)

assert report85[
    "additional_benchmarks_verified"
] == 4

assert reportR3["status"] == (
    "DIRECT_FINAL_ARTIFACT_INSPECTION_COMPLETE"
)

assert reportR3["patient_identity_verified"]

print("\nPrevious recovery evidence: PASS", flush=True)


# ------------------------------------------------------------
# 3. Verify authoritative TEST cohort
# ------------------------------------------------------------

REFERENCE = Path(
    report85["reference_path"]
)

REFERENCE_HASH = (
    "7018bc5e4d478bdd7067aded6d952a6b358"
    "432f07df4d11a74577566b2130b10"
)

verify_hash(
    REFERENCE,
    REFERENCE_HASH
)

with np.load(
    REFERENCE,
    allow_pickle=False
) as a:

    IDS = a["stay_ids"].copy()

    Y = a["labels"].copy()

    REFERENCE_ORIGINAL = a[
        "transformer_ensemble_probabilities"
    ].copy()

    REFERENCE_ORIGINAL_SEEDS = a[
        "transformer_seed_probabilities"
    ].copy()

    REFERENCE_LOGISTIC = a[
        "logistic_probabilities"
    ].copy()

assert IDS.shape == Y.shape == (2735,)

assert len(np.unique(IDS)) == 2735

assert np.array_equal(
    np.bincount(Y, minlength=4),
    [480, 1993, 148, 114]
)

print("Authoritative TEST reference: HASH PASS", flush=True)


# ------------------------------------------------------------
# 4. Verify original patient identity evidence
# ------------------------------------------------------------

identity = read_json(
    FINAL
    / "direct_original_recovery"
    / "patient_identity_report.json"
)

assert identity["verified"]

assert identity[
    "matched_unique_patients"
] == 2735

assert identity[
    "matched_stay_coverage"
] == 2735

assert identity[
    "conflicting_stay_mappings"
] == 0

assert identity[
    "patients_with_multiple_stays"
] == 0

IDENTITY_PATH = Path(identity["path"])

verify_hash(
    IDENTITY_PATH,
    "446985e53764463d2973afa11aa66d5c1"
    "1136747e0c9d2d5549ea9e33ac35ef3"
)

mapping = pd.read_parquet(
    IDENTITY_PATH,
    columns=["stay_id", "subject_id"]
)

mapping = mapping.loc[
    mapping["stay_id"].isin(IDS)
].drop_duplicates()

assert len(mapping) == 2735

assert mapping["stay_id"].is_unique
assert mapping["subject_id"].is_unique

assert not mapping.isna().any().any()

subjects = (
    mapping.set_index("stay_id")
    .loc[IDS, "subject_id"]
    .to_numpy(dtype=np.int64)
)

assert len(np.unique(subjects)) == 2735

print("Patient identity: 2735/2735 UNIQUE", flush=True)


# ------------------------------------------------------------
# 5. Verify frozen V4 protocol
# ------------------------------------------------------------

FREEZE_PATH = (
    FREEZE
    / "frozen_final_evaluation_protocol.json"
)

FREEZE_HASH = (
    "e4a97bb28bf98406201fe506b6af856132"
    "a35edd70b9d83cb4dfe52474a8dc7e"
)

verify_hash(
    FREEZE_PATH,
    FREEZE_HASH
)

frozen = read_json(FREEZE_PATH)

assert frozen["selected_model"] == "V4_CONFIRM_C"

assert frozen["observation_hours"] == 12
assert frozen["prediction_horizon_hours"] == 24

assert frozen[
    "test_based_checkpoint_selection_allowed"
] is False

assert frozen[
    "architecture_retuning_allowed"
] is False

assert frozen["seeds"] == SEEDS

print(
    "\nFrozen model:", frozen["selected_model"],
    flush=True
)

print(
    "Primary prediction variant:",
    frozen["primary_prediction_variant"],
    flush=True
)

print("Original V4 freeze: HASH PASS", flush=True)


# ------------------------------------------------------------
# 6. Verify original five-model prediction archive
# ------------------------------------------------------------

OLD_PRED = (
    COMPARISON
    / "RESTRICTED_final_matched_test_predictions.npz"
)

OLD_PRED_HASH = (
    "ae3fad9efc06e6bdc2ee6390a5bfac205"
    "c534e987655bb05b6c4e6b68fea6477"
)

verify_hash(
    OLD_PRED,
    OLD_PRED_HASH
)

old_summary = read_json(
    COMPARISON / "summary.json"
)

assert old_summary["status"] == "PASS"

assert old_summary["models_compared"] == 5

assert old_summary[
    "prediction_sha256"
] == OLD_PRED_HASH

assert old_summary[
    "training_executed"
] is False

assert old_summary[
    "test_based_model_selection"
] is False

print(
    "\nOriginal five-model archive: HASH PASS",
    flush=True
)


# ------------------------------------------------------------
# 7. Alignment utility
# ------------------------------------------------------------

def align_archive(a):

    ids = a["stay_ids"].astype(np.int64)
    labels = a["labels"].astype(np.int64)

    assert len(ids) == 2735
    assert len(np.unique(ids)) == 2735

    positions = pd.Index(ids).get_indexer(IDS)

    assert (positions >= 0).all()

    assert np.array_equal(
        ids[positions], IDS
    )

    assert np.array_equal(
        labels[positions], Y
    )

    return positions


# ------------------------------------------------------------
# 8. Load original five models
# ------------------------------------------------------------

MODEL_SPECS = [

    (
        "V4",
        "V4 Transformer",
        "v4_probabilities",
        "v4_seed_probabilities",
        0.46130785562569177
    ),

    (
        "ORIGINAL",
        "Original Transformer",
        "original_transformer_probabilities",
        "original_transformer_seed_probabilities",
        0.43098762601459345
    ),

    (
        "XGB",
        "XGBoost",
        "xgboost_probabilities",
        "xgboost_seed_probabilities",
        0.42650676024842543
    ),

    (
        "STANDARD",
        "Standard Transformer",
        "standard_transformer_probabilities",
        "standard_transformer_seed_probabilities",
        0.41695045031859335
    ),

    (
        "LOGISTIC",
        "Pooled logistic regression",
        "logistic_probabilities",
        None,
        0.38857635324503603
    )
]

PREDICTIONS = {}

SEED_PREDICTIONS = {}

REGISTRY = []

with np.load(
    OLD_PRED,
    allow_pickle=False
) as a:

    pos = align_archive(a)

    for model_id, name, key, seed_key, expected_ap in MODEL_SPECS:

        p = a[key][pos].astype(np.float64)

        error, _ = probability_audit(p)

        actual_ap = metrics(Y, p)["macro_ap"]

        assert abs(
            actual_ap - expected_ap
        ) <= 1e-10, (model_id, actual_ap)

        PREDICTIONS[model_id] = p

        ensemble_error = None

        if seed_key is not None:

            seed_p = a[seed_key][:, pos, :]

            seed_p = seed_p.astype(np.float64)

            assert seed_p.shape == (
                3, 2735, 4
            )

            for sp in seed_p:
                probability_audit(sp)

            ensemble_error = float(
                np.abs(
                    seed_p.mean(axis=0) - p
                ).max()
            )

            assert ensemble_error <= 1e-7

            SEED_PREDICTIONS[model_id] = seed_p

        REGISTRY.append({

            "model_id": model_id,

            "model": name,

            "source_path": str(OLD_PRED),

            "source_sha256": OLD_PRED_HASH,

            "probability_key": key,

            "seed_probability_key": seed_key,

            "candidate_mask": False,

            "membership_exact_match": True,

            "labels_exact_match": True,

            "ensemble_arithmetic_error":
                ensemble_error,

            "maximum_probability_sum_error":
                error,

            "macro_ap": actual_ap,

            "status": "VERIFIED"
        })

        print(
            model_id,
            "| Macro-AP:",
            f"{actual_ap:.9f}",
            "| PASS",
            flush=True
        )


# ------------------------------------------------------------
# 9. Independently cross-check original model files
# ------------------------------------------------------------

assert np.array_equal(
    PREDICTIONS["ORIGINAL"],
    REFERENCE_ORIGINAL
)

assert np.array_equal(
    SEED_PREDICTIONS["ORIGINAL"],
    REFERENCE_ORIGINAL_SEEDS
)

assert np.array_equal(
    PREDICTIONS["LOGISTIC"],
    REFERENCE_LOGISTIC
)

print(
    "\nOriginal Transformer and logistic reference cross-check: EXACT PASS",
    flush=True
)

V4_FILE = (
    INFERENCE
    / "RESTRICTED_v4_test_ensemble_predictions.npz"
)

STANDARD_FILE = (
    COMPARISON
    / "RESTRICTED_standard_test_ensemble.npz"
)

XGB_FILE = (
    COMPARISON
    / "RESTRICTED_xgboost_test_ensemble.npz"
)

verify_hash(
    V4_FILE,

    "cea7ec37648f73a1ae36f58be19d0855"
    "bb6883d8359f994133a556ed1ce4c263"
)

verify_hash(
    STANDARD_FILE,

    "db91ffb0a8168463edc1fe2bb6e7d39a"
    "e24fa4e9daf28481de7bb837004c948a"
)

independent_checks = []

for model_id, path in [

    ("V4", V4_FILE),

    ("STANDARD", STANDARD_FILE),

    ("XGB", XGB_FILE)
]:

    with np.load(
        path,
        allow_pickle=False
    ) as a:

        pos = align_archive(a)

        p = a[
            "ensemble_probabilities"
        ][pos]

        seeds = a[
            "seed_probabilities"
        ][:, pos, :]

        max_error = float(
            np.abs(
                p - PREDICTIONS[model_id]
            ).max()
        )

        seed_error = float(
            np.abs(
                seeds - SEED_PREDICTIONS[model_id]
            ).max()
        )

        assert max_error <= 1e-7

        assert seed_error <= 1e-7

        independent_checks.append({

            "model_id": model_id,

            "source_path": str(path),

            "sha256": sha256_file(path),

            "maximum_ensemble_error": max_error,

            "maximum_seed_error": seed_error,

            "status": "PASS"
        })

        print(
            model_id,
            "| Independent artifact cross-check: PASS",
            "| Error:", max_error,
            flush=True
        )


# ------------------------------------------------------------
# 10. Load four additional benchmark models
# ------------------------------------------------------------

NEW_SPECS = [

    (
        "B03",
        "STraTS",
        "B03_TEST_INFERENCE_PASS",
        0.42253675751652153,
        "d9ec6e4355e84808f07a676ef63201bcc"
        "7d7f7fc4a55161a091f17947b9d7621"
    ),

    (
        "B02-B",
        "Fine-tuned pretrained MOMENT",
        "B02B_TEST_INFERENCE_PASS",
        0.4064139086032948,
        "181284788987ff35173f527ef117074dd"
        "e1f14358b29d84cc366286eab23399a"
    ),

    (
        "B02-C",
        "Random-initialized MOMENT",
        "B02C_TEST_INFERENCE_PASS",
        0.38066528603472816,
        "f4aa0d07d0c48c79f5126c453d99f8d7"
        "b77b02ff6a9abe6f5b78f0d1ef9acdc0"
    ),

    (
        "B02-A",
        "Frozen pretrained MOMENT",
        "B02A_TEST_INFERENCE_PASS",
        0.3776658896708337,
        "62a788fbd1df9aa3235b271691ad12d2"
        "5d7dd560aaf8e1f24ffc5f568c970495"
    )
]

print(
    "\nADDITIONAL BENCHMARK INTEGRATION",
    flush=True
)

for model_id, name, status, expected_ap, expected_hash in NEW_SPECS:

    model_dir = (
        OUT / "test_predictions" / model_id
    )

    manifest_path = (
        model_dir / "test_inference_manifest.json"
    )

    manifest = read_json(manifest_path)

    assert manifest["status"] == status

    assert manifest["candidate_mask"] is False

    assert manifest["training_executed"] is False

    assert manifest[
        "test_based_model_selection"
    ] is False

    assert manifest[
        "original_test_reference_sha256"
    ] == REFERENCE_HASH

    prediction_path = Path(
        manifest["prediction_file"]
    )

    verify_hash(
        prediction_path,
        expected_hash
    )

    assert manifest[
        "prediction_sha256"
    ] == expected_hash

    with np.load(
        prediction_path,
        allow_pickle=False
    ) as a:

        pos = align_archive(a)

        assert a["seeds"].tolist() == SEEDS

        p = a[
            "ensemble_probabilities"
        ][pos].astype(np.float64)

        seed_p = a[
            "seed_probabilities"
        ][:, pos, :].astype(np.float64)

    assert seed_p.shape == (3, 2735, 4)

    for sp in seed_p:
        probability_audit(sp)

    error, _ = probability_audit(p)

    ensemble_error = float(
        np.abs(
            seed_p.mean(axis=0) - p
        ).max()
    )

    assert ensemble_error <= 1e-7

    actual_ap = metrics(Y, p)["macro_ap"]

    assert abs(
        actual_ap - expected_ap
    ) <= 1e-10

    PREDICTIONS[model_id] = p

    SEED_PREDICTIONS[model_id] = seed_p

    REGISTRY.append({

        "model_id": model_id,

        "model": name,

        "source_path": str(prediction_path),

        "source_sha256": expected_hash,

        "probability_key": "ensemble_probabilities",

        "seed_probability_key": "seed_probabilities",

        "manifest_path": str(manifest_path),

        "manifest_sha256": sha256_file(manifest_path),

        "candidate_mask": False,

        "membership_exact_match": True,

        "labels_exact_match": True,

        "ensemble_arithmetic_error": ensemble_error,

        "maximum_probability_sum_error": error,

        "macro_ap": actual_ap,

        "status": "VERIFIED"
    })

    print(
        model_id,
        "| Macro-AP:",
        f"{actual_ap:.9f}",
        "| PASS",
        flush=True
    )

assert len(PREDICTIONS) == 9

assert len(SEED_PREDICTIONS) == 8

print("\nAll nine prediction models: VERIFIED", flush=True)


# ------------------------------------------------------------
# 11. Unified aggregate metrics
# ------------------------------------------------------------

metric_rows = []

class_rows = []

confusion_rows = []

seed_rows = []

for record in REGISTRY:

    model_id = record["model_id"]

    name = record["model"]

    p = PREDICTIONS[model_id]

    result = metrics(Y, p)

    metric_rows.append({

        "model_id": model_id,

        "model": name,

        **result
    })

    pred = p.argmax(axis=1)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            Y,
            pred,
            labels=[0, 1, 2, 3],
            zero_division=0
        )
    )

    for c, class_name in enumerate(CLASSES):

        binary = (Y == c).astype(int)

        class_rows.append({

            "model_id": model_id,

            "model": name,

            "class_index": c,

            "class": class_name,

            "support": int(support[c]),

            "prevalence": float(binary.mean()),

            "average_precision": float(
                average_precision_score(
                    binary, p[:, c]
                )
            ),

            "auroc": float(
                roc_auc_score(
                    binary, p[:, c]
                )
            ),

            "precision": float(precision[c]),

            "recall": float(recall[c]),

            "f1": float(f1[c])
        })

    cm = confusion_matrix(
        Y,
        pred,
        labels=[0, 1, 2, 3]
    )

    assert cm.sum() == 2735

    assert np.array_equal(
        cm.sum(axis=1),
        [480, 1993, 148, 114]
    )

    for actual in range(4):

        for predicted in range(4):

            confusion_rows.append({

                "model_id": model_id,

                "model": name,

                "actual_class": CLASSES[actual],

                "predicted_class": CLASSES[predicted],

                "count": int(cm[actual, predicted])
            })

    if model_id in SEED_PREDICTIONS:

        for index, seed in enumerate(SEEDS):

            seed_rows.append({

                "model_id": model_id,

                "model": name,

                "seed": seed,

                **metrics(
                    Y,
                    SEED_PREDICTIONS[model_id][index]
                )
            })

METRICS = pd.DataFrame(metric_rows)

METRICS = METRICS.sort_values(
    "macro_ap",
    ascending=False
).reset_index(drop=True)

METRICS.insert(
    0,
    "rank",
    np.arange(1, len(METRICS)+1)
)

PER_CLASS = pd.DataFrame(class_rows)

CONFUSIONS = pd.DataFrame(confusion_rows)

SEED_METRICS = pd.DataFrame(seed_rows)

assert len(METRICS) == 9
assert len(PER_CLASS) == 36
assert len(CONFUSIONS) == 144
assert len(SEED_METRICS) == 24

print("\n" + "=" * 75)
print("FINAL NINE-MODEL TEST LEADERBOARD")
print("=" * 75)

print(
    METRICS.to_string(index=False),
    flush=True
)


# ------------------------------------------------------------
# 12. V4 improvement over each comparator
# ------------------------------------------------------------

v4_ap = float(

    METRICS.loc[
        METRICS["model_id"].eq("V4"),
        "macro_ap"
    ].iloc[0]
)

contrast_rows = []

for row in METRICS.itertuples():

    if row.model_id == "V4":
        continue

    difference = v4_ap - row.macro_ap

    contrast_rows.append({

        "reference_model": "V4 Transformer",

        "comparator_id": row.model_id,

        "comparator": row.model,

        "v4_macro_ap": v4_ap,

        "comparator_macro_ap": row.macro_ap,

        "absolute_difference": difference,

        "percentage_point_difference": difference * 100,

        "relative_improvement_percent":
            difference / row.macro_ap * 100,

        "statistical_significance_assessed": False
    })

CONTRASTS = pd.DataFrame(contrast_rows)

print("\nV4 OBSERVED PERFORMANCE DIFFERENCES")

print(
    CONTRASTS[[
        "comparator",
        "absolute_difference",
        "percentage_point_difference",
        "relative_improvement_percent"
    ]].to_string(index=False),
    flush=True
)


# ------------------------------------------------------------
# 13. Recover original statistical protocol
# ------------------------------------------------------------

STATS_PROTOCOL_PATH = (
    STATISTICS / "statistical_protocol.json"
)

stats_protocol = read_json(
    STATS_PROTOCOL_PATH
)

assert stats_protocol["status"] == (
    "TEST_STATISTICAL_ANALYSIS_SPECIFIED"
)

assert stats_protocol["bootstrap_draws"] == 5000

assert stats_protocol["one_stay_per_subject"]

assert stats_protocol["paired_resampling"]

assert stats_protocol[
    "prediction_sha256"
] == OLD_PRED_HASH

OLD_BOOTSTRAP = (
    STATISTICS / "test_bootstrap_draws.npz"
)

verify_hash(

    OLD_BOOTSTRAP,

    "ad310bad4b6943eb6759709840c2df197"
    "416291f91b42fa9665abb3ce8f53049"
)

old_stats_summary = read_json(
    STATISTICS / "summary.json"
)

assert old_stats_summary["status"] == "PASS"

assert old_stats_summary[
    "bootstrap_sha256"
] == sha256_file(OLD_BOOTSTRAP)

print("\n" + "=" * 75)
print("ORIGINAL STATISTICAL PROTOCOL")
print("=" * 75)

print(
    json.dumps(stats_protocol, indent=2),
    flush=True
)

print("Original bootstrap draws: HASH PASS", flush=True)

print("\nORIGINAL FIVE-MODEL PAIRED COMPARISONS")

print(
    pd.read_csv(
        STATISTICS
        / "paired_test_macro_ap_comparisons.csv"
    ).to_string(index=False),
    flush=True
)


# ------------------------------------------------------------
# 14. Save unified restricted prediction archive
# ------------------------------------------------------------

MODEL_ORDER = [
    row["model_id"]
    for row in REGISTRY
]

MODEL_NAMES = [
    row["model"]
    for row in REGISTRY
]

PROBABILITY_STACK = np.stack([

    PREDICTIONS[model_id]

    for model_id in MODEL_ORDER
])

assert PROBABILITY_STACK.shape == (
    9, 2735, 4
)

SEED_MODEL_ORDER = [

    model_id

    for model_id in MODEL_ORDER

    if model_id in SEED_PREDICTIONS
]

SEED_STACK = np.stack([

    SEED_PREDICTIONS[model_id]

    for model_id in SEED_MODEL_ORDER
])

assert SEED_STACK.shape == (
    8, 3, 2735, 4
)

PRED_PATH = (
    UNIFIED
    / "RESTRICTED_unified_nine_model_predictions.npz"
)

TEMP_PRED = PRED_PATH.with_suffix(
    ".tmp.npz"
)

np.savez_compressed(

    TEMP_PRED,

    stay_ids=IDS,

    subject_ids=subjects,

    labels=Y,

    model_ids=np.asarray(MODEL_ORDER),

    model_names=np.asarray(MODEL_NAMES),

    probabilities=PROBABILITY_STACK,

    seed_model_ids=np.asarray(SEED_MODEL_ORDER),

    seeds=np.asarray(SEEDS),

    seed_probabilities=SEED_STACK,

    class_names=np.asarray(CLASSES)
)

TEMP_PRED.replace(PRED_PATH)

with np.load(
    PRED_PATH,
    allow_pickle=False
) as a:

    assert np.array_equal(
        a["stay_ids"], IDS
    )

    assert np.array_equal(
        a["subject_ids"], subjects
    )

    assert np.array_equal(
        a["labels"], Y
    )

    assert np.array_equal(
        a["probabilities"],
        PROBABILITY_STACK
    )

    assert np.array_equal(
        a["seed_probabilities"],
        SEED_STACK
    )

    assert a["model_ids"].tolist() == MODEL_ORDER

print(
    "\nUnified prediction archive: SAVE + RELOAD PASS",
    flush=True
)


# ------------------------------------------------------------
# 15. Save aggregate evidence tables
# ------------------------------------------------------------

TABLES = {

    "nine_model_test_metrics.csv":
        METRICS,

    "nine_model_per_class_metrics.csv":
        PER_CLASS,

    "nine_model_confusion_matrices.csv":
        CONFUSIONS,

    "all_seed_test_metrics.csv":
        SEED_METRICS,

    "v4_observed_performance_differences.csv":
        CONTRASTS
}

output_hashes = {}

for filename, table in TABLES.items():

    path = UNIFIED / filename

    table.to_csv(
        path, index=False
    )

    output_hashes[filename] = sha256_file(path)

REGISTRY_PATH = (
    UNIFIED / "unified_model_registry.json"
)

save_json(
    REGISTRY_PATH,
    REGISTRY
)

CHECK_PATH = (
    UNIFIED / "original_model_cross_checks.json"
)

save_json(
    CHECK_PATH,
    independent_checks
)

PROTOCOL_COPY = (
    UNIFIED / "original_statistical_protocol.json"
)

save_json(
    PROTOCOL_COPY,
    stats_protocol
)

for path in [
    REGISTRY_PATH,
    CHECK_PATH,
    PROTOCOL_COPY
]:

    output_hashes[path.name] = sha256_file(path)


# ------------------------------------------------------------
# 16. Verify source artifacts remain unchanged
# ------------------------------------------------------------

verify_hash(
    OLD_PRED,
    OLD_PRED_HASH
)

verify_hash(
    REFERENCE,
    REFERENCE_HASH
)

verify_hash(
    FREEZE_PATH,
    FREEZE_HASH
)

for record in REGISTRY:

    verify_hash(
        record["source_path"],
        record["source_sha256"]
    )


# ------------------------------------------------------------
# 17. Final report
# ------------------------------------------------------------

report = {

    "status":
        "NINE_MODEL_MATCHED_COMPARISON_PASS",

    "selected_primary_model":
        "V4_CONFIRM_C",

    "primary_prediction_variant":
        "Unmasked uncalibrated three-seed ensemble",

    "observation_window_hours":
        12,

    "prediction_horizon_hours":
        24,

    "models_compared":
        9,

    "models_with_three_seed_predictions":
        8,

    "seed_prediction_sets":
        24,

    "test_population":
        2735,

    "unique_test_patients":
        2735,

    "one_stay_per_patient":
        True,

    "class_counts":
        [480, 1993, 148, 114],

    "class_order":
        CLASSES,

    "model_order":
        MODEL_ORDER,

    "all_prediction_hashes_verified":
        True,

    "all_model_memberships_exact_match":
        True,

    "all_model_labels_exact_match":
        True,

    "original_model_cross_checks_pass":
        True,

    "all_ensemble_arithmetic_checks_pass":
        True,

    "all_model_metrics_recomputed":
        True,

    "best_observed_macro_ap_model":
        str(METRICS.iloc[0]["model"]),

    "best_observed_macro_ap":
        float(METRICS.iloc[0]["macro_ap"]),

    "v4_macro_ap":
        v4_ap,

    "v4_highest_observed_macro_ap":
        bool(METRICS.iloc[0]["model_id"] == "V4"),

    "original_freeze_protocol_sha256":
        FREEZE_HASH,

    "original_five_model_prediction_sha256":
        OLD_PRED_HASH,

    "original_test_reference_sha256":
        REFERENCE_HASH,

    "original_bootstrap_protocol_sha256":
        sha256_file(STATS_PROTOCOL_PATH),

    "original_bootstrap_draws_sha256":
        sha256_file(OLD_BOOTSTRAP),

    "original_bootstrap_draws":
        5000,

    "recommended_resampling_unit":
        "individual_patient",

    "original_five_model_statistics_available":
        True,

    "expanded_nine_model_statistics_completed":
        False,

    "candidate_mask_applied":
        False,

    "test_population_previously_exposed":
        True,

    "independent_confirmatory_evidence":
        False,

    "training_executed":
        False,

    "inference_executed":
        False,

    "test_based_model_selection":
        False,

    "original_artifacts_modified":
        False,

    "prediction_file":
        str(PRED_PATH),

    "prediction_sha256":
        sha256_file(PRED_PATH),

    "output_sha256":
        output_hashes,

    "elapsed_seconds":
        time.time() - START
}

REPORT_PATH = (
    UNIFIED / "cell85B_report.json"
)

save_json(
    REPORT_PATH,
    report
)

print("\n" + "=" * 75)
print("CELL 85B — FINAL REPORT")
print("=" * 75)

print(
    json.dumps(report, indent=2),
    flush=True
)

print("\nNINE-MODEL COMPARISON: FULL PASS")
print("Original artifacts modified: NO")
print("Training executed: NO")
print("Inference executed: NO")
print("Evidence saved:", UNIFIED)

# =================================================================
