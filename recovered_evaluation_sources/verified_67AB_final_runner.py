# CELL 67A + 67B
# CROSS-MODEL CLINICAL FEATURE AND FAMILY AGREEMENT

import json
import hashlib
import itertools
import time
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import spearmanr, kendalltau

START_67 = time.time()

DRIVE_ROOT = Path("/content/drive/MyDrive")

SHARED_INTERP_ROOT = (
    DRIVE_ROOT / "VERIFIED_INTERP_100GB"
)

PRO_INTERP_ROOT = (
    DRIVE_ROOT /
    "MIMIC_A100_Training_Outputs" /
    "09_final_interpretability"
)

OUT_67A = (
    PRO_INTERP_ROOT /
    "CELL_067A_cross_model_feature_agreement"
)

OUT_67B = (
    PRO_INTERP_ROOT /
    "CELL_067B_clinical_family_agreement"
)

for root in [OUT_67A,OUT_67B]:
    root.mkdir(parents=True,exist_ok=True)

OUTCOMES = [
    "AKI",
    "Invasive ventilation",
    "Vasopressor"
]

SEEDS = [2026,2027,2028]

def sha256_file(path):

    h = hashlib.sha256()

    with open(path,"rb") as f:

        for chunk in iter(
            lambda: f.read(1024*1024),b""
        ):

            h.update(chunk)

    return h.hexdigest()

def read_json(path):

    return json.loads(
        Path(path).read_text()
    )

def save_json(obj,path):

    Path(path).write_text(
        json.dumps(
            obj,indent=2,allow_nan=False
        )
    )

def finite_stat(value):

    return (
        float(value)
        if np.isfinite(value)
        else None
    )

# ============================================================
# 1. VERIFIED CLINICAL FEATURE DICTIONARY
# ============================================================

dictionary_path = (
    SHARED_INTERP_ROOT /
    "CELL_057_feature_dictionary" /
    "verified_train_feature_availability.csv"
)

dictionary = pd.read_csv(
    dictionary_path
)

required_columns = [
    "feature_id",
    "feature_name",
    "source_family",
    "unit"
]

assert set(required_columns).issubset(
    dictionary.columns
)

dictionary = dictionary.loc[
    dictionary["feature_id"].notna()
].copy()

dictionary["feature_id"] = (
    dictionary["feature_id"].astype(int)
)

dictionary = dictionary.loc[
    dictionary["feature_id"].between(4,102)
]

dictionary = dictionary[
    required_columns
].drop_duplicates()

assert dictionary["feature_id"].is_unique

assert len(dictionary)==99

assert dictionary[
    ["feature_name","source_family"]
].notna().all().all()

FEATURE_IDS = dictionary[
    "feature_id"
].to_numpy()

FAMILY_MAP = dict(zip(
    dictionary["feature_id"],
    dictionary["source_family"]
))

print("Verified clinical features:",len(dictionary))

print(
    "Clinical source families:",
    dictionary["source_family"].nunique()
)

dictionary.to_csv(
    OUT_67A / "verified_feature_dictionary.csv",
    index=False
)

# ============================================================
# 2. REGISTER MATCHED FOUR-CLASS MODEL ARTIFACTS
# ============================================================

MODEL_ROOTS = {

    "Event LSTM":
        SHARED_INTERP_ROOT /
        "CELL_064B_event_lstm_interpretation",

    "Standard Transformer":
        SHARED_INTERP_ROOT /
        "CELL_065A_standard_transformer",

    "Original Transformer":
        SHARED_INTERP_ROOT /
        "CELL_066A_original_transformer",

    "V4 Transformer":
        SHARED_INTERP_ROOT /
        "CELL_066D_v4_transformer_interpretation",

    "Pretrained MOMENT":
        PRO_INTERP_ROOT /
        "CELL_065D_finetuned_moment_interpretation",

    "Random MOMENT":
        PRO_INTERP_ROOT /
        "CELL_065E_random_moment_interpretation",

    "STraTS":
        SHARED_INTERP_ROOT /
        "CELL_065F_strats_interpretation"
}

for name,root in MODEL_ROOTS.items():

    summary = read_json(
        root / "summary.json"
    )

    assert summary["status"]=="PASS",name

    assert summary["validation_stays"]==2621,name

    print(name,": PASS")


# ============================================================
# 3. RESTORE ROW-ALIGNED PATIENT-LEVEL ATTRIBUTIONS
# ============================================================

REFERENCE_IDS = None
REFERENCE_LABELS = None

MODEL_DATA = {}
inventory_rows = []

for name,root in MODEL_ROOTS.items():

    print("\nLOADING:",name)

    artifact = VERIFIED_ARTIFACTS[name]

    assert artifact.exists(),name

    summary = read_json(
        root / "summary.json"
    )

    actual_hash = sha256_file(
        artifact
    )

    if "attribution_sha256" in summary:

        assert actual_hash == (
            summary["attribution_sha256"]
        ),name

    with np.load(
        artifact,allow_pickle=False
    ) as z:

        print(
            "Available arrays:",
            z.files
        )

        ids = z["stay_ids"].copy()

        labels = z["labels"].copy()

        absolute = z[
            ABSOLUTE_ARRAY_KEYS[name]
        ].astype(np.float64)

        signed = z[
            "feature_signed"
        ].astype(np.float64)

        stored_feature_ids = (
            z["feature_ids"].copy()
            if "feature_ids" in z.files
            else None
        )

        native_counts = (
            z["feature_counts"].copy()
            if "feature_counts" in z.files
            else None
        )

    assert len(ids)==2621

    assert len(np.unique(ids))==2621

    assert absolute.shape[:3] == (
        3,2621,3
    ),(name,absolute.shape)

    assert signed.shape==absolute.shape

    assert np.isfinite(absolute).all()
    assert np.isfinite(signed).all()

    assert (absolute>=0).all()

    # --------------------------------------------------------
    # Map each model to clinically verified feature IDs.
    # --------------------------------------------------------

    if name=="STraTS":

        variable_dictionary = pd.read_csv(
            root /
            "verified_variable_dictionary.csv"
        )

        assert {
            "variable_id","feature_id"
        }.issubset(
            variable_dictionary.columns
        )

        mapping = variable_dictionary.copy()

        mapping["feature_id"] = pd.to_numeric(
            mapping["feature_id"],
            errors="coerce"
        )

        mapping = mapping.loc[
            mapping["feature_id"].isin(FEATURE_IDS)
        ].copy()

        mapping["feature_id"] = (
            mapping["feature_id"].astype(int)
        )

        mapping["variable_id"] = (
            mapping["variable_id"].astype(int)
        )

        mapping = mapping.loc[
            mapping["feature_id"].isin(
                FEATURE_IDS
            )
        ]

        assert mapping[
            "variable_id"
        ].is_unique

        assert mapping[
            "variable_id"
        ].between(
            0,absolute.shape[-1]-1
        ).all()

        model_fids = np.sort(
            mapping["feature_id"].unique()
        )

        mapped_abs = np.zeros(
            (3,2621,3,len(model_fids))
        )

        mapped_signed = np.zeros_like(
            mapped_abs
        )

        for j,fid in enumerate(model_fids):

            variables = mapping.loc[
                mapping["feature_id"]==fid,
                "variable_id"
            ].to_numpy()

            mapped_abs[:,:,:,j] = (
                absolute[:,:,:,variables]
                .sum(-1)
            )

            mapped_signed[:,:,:,j] = (
                signed[:,:,:,variables]
                .sum(-1)
            )

        absolute = mapped_abs
        signed = mapped_signed

        mapping_method = (
            "Verified STraTS variable-to-feature mapping"
        )

    elif stored_feature_ids is not None:

        model_fids = (
            stored_feature_ids.astype(int)
        )

        assert len(model_fids)==absolute.shape[-1]

        mapping_method = (
            "Explicit archived feature IDs"
        )

    elif absolute.shape[-1]==103:

        model_fids = np.arange(103)

        mapping_method = (
            "Verified corrective vocabulary indices"
        )

    else:

        raise ValueError(
            (name,"Unknown feature axis",absolute.shape)
        )

    keep = np.isin(
        model_fids,FEATURE_IDS
    )

    model_fids = model_fids[keep]

    absolute = absolute[:,:,:,keep]
    signed = signed[:,:,:,keep]

    assert len(np.unique(model_fids)) == (
        len(model_fids)
    )

    # --------------------------------------------------------
    # Patient identity and label alignment.
    # --------------------------------------------------------

    if REFERENCE_IDS is None:

        REFERENCE_IDS = ids.copy()

        REFERENCE_LABELS = labels.copy()

    assert set(ids)==set(REFERENCE_IDS)

    order = pd.Index(
        ids
    ).get_indexer(
        REFERENCE_IDS
    )

    assert (order>=0).all()

    assert np.array_equal(
        labels[order],
        REFERENCE_LABELS
    )

    absolute = absolute[:,order]
    signed = signed[:,order]

    # Sum magnitude across patients and seeds.
    # Each model retains its own native attribution scale.

    global_magnitude = absolute.mean(
        axis=(0,1)
    )

    global_signed = signed.mean(
        axis=(0,1)
    )

    MODEL_DATA[name] = {

        "feature_ids":model_fids,

        "feature_abs":absolute,

        "feature_signed":signed,

        "global_magnitude":global_magnitude,

        "global_signed":global_signed,

        "mapping_method":mapping_method
    }

    inventory_rows.append({

        "model":name,

        "clinical_features":len(model_fids),

        "validation_stays":len(ids),

        "mapping_method":mapping_method,

        "artifact_sha256":actual_hash,

        "artifact":str(artifact)
    })

    print(
        "Clinical features mapped:",
        len(model_fids)
    )

    print("Patient alignment: PASS")

assert len(MODEL_DATA)==7

assert np.bincount(
    REFERENCE_LABELS.astype(int),
    minlength=4
).tolist()==[488,1869,157,107]

pd.DataFrame(
    inventory_rows
).to_csv(
    OUT_67A /
    "verified_model_attribution_inventory.csv",
    index=False
)

# ============================================================
# CELL 67A
# 4. PAIRWISE COMPARISON ON SHARED FEATURES
# ============================================================

def normalized(values):

    total = values.sum()

    if total<=0:

        return np.zeros_like(values)

    return values/total

def compare_vectors(a,b,top_k=10):

    assert len(a)==len(b)

    # Exclude features with zero attribution
    # in both models, retaining asymmetric zeros.

    active = (a>0)|(b>0)

    a=a[active]
    b=b[active]

    if len(a)<3:

        return None

    k = min(
        top_k,
        int((a>0).sum()),
        int((b>0).sum())
    )

    if k==0:

        return None

    top_a = set(
        np.argsort(a,kind="stable")[-k:]
    )

    top_b = set(
        np.argsort(b,kind="stable")[-k:]
    )

    return {

        "active_shared_features":len(a),

        "spearman":finite_stat(
            spearmanr(a,b).statistic
        ),

        "kendall_tau":finite_stat(
            kendalltau(a,b).statistic
        ),

        "top_k":k,

        "top_k_overlap":len(
            top_a&top_b
        ),

        "top_k_jaccard":(
            len(top_a&top_b)/
            len(top_a|top_b)
        ),

        "normalized_l1_distance":float(
            np.abs(
                normalized(a)-normalized(b)
            ).sum()
        )
    }

agreement_rows = []

for model_a,model_b in (
    itertools.combinations(MODEL_DATA,2)
):

    a = MODEL_DATA[model_a]
    b = MODEL_DATA[model_b]

    common = np.intersect1d(
        a["feature_ids"],
        b["feature_ids"]
    )

    index_a = pd.Index(
        a["feature_ids"]
    ).get_indexer(common)

    index_b = pd.Index(
        b["feature_ids"]
    ).get_indexer(common)

    for k,outcome in enumerate(
        OUTCOMES
    ):

        result = compare_vectors(

            a["global_magnitude"][
                k,index_a
            ],

            b["global_magnitude"][
                k,index_b
            ]
        )

        if result is None:
            continue

        agreement_rows.append({

            "model_a":model_a,

            "model_b":model_b,

            "outcome":outcome,

            "shared_features":len(common),

            **result
        })

feature_agreement = pd.DataFrame(
    agreement_rows
)

assert len(feature_agreement)==63

feature_agreement.to_csv(
    OUT_67A /
    "pairwise_feature_agreement.csv",
    index=False
)

print("\nV4 FEATURE AGREEMENT")

display(
    feature_agreement.loc[
        feature_agreement[
            "model_a"
        ].eq("V4 Transformer")
        |
        feature_agreement[
            "model_b"
        ].eq("V4 Transformer")
    ]
)

# ============================================================
# 5. ALL-MODEL COMMON FEATURE UNIVERSE
# ============================================================

COMMON_FEATURE_IDS = sorted(
    set.intersection(*[
        set(d["feature_ids"])
        for d in MODEL_DATA.values()
    ])
)

assert len(COMMON_FEATURE_IDS)>=3

print(
    "\nAll-model common clinical features:",
    len(COMMON_FEATURE_IDS)
)

common_rows = []

for name,data in MODEL_DATA.items():

    indices = pd.Index(
        data["feature_ids"]
    ).get_indexer(
        COMMON_FEATURE_IDS
    )

    for k,outcome in enumerate(
        OUTCOMES
    ):

        magnitudes = data[
            "global_magnitude"
        ][k,indices]

        proportions = normalized(
            magnitudes
        )

        ranks = pd.Series(
            magnitudes
        ).rank(
            ascending=False,
            method="average"
        ).to_numpy()

        for j,fid in enumerate(
            COMMON_FEATURE_IDS
        ):

            common_rows.append({

                "model":name,

                "outcome":outcome,

                "feature_id":int(fid),

                "normalized_magnitude":
                    float(proportions[j]),

                "rank":float(ranks[j])
            })

common_table = pd.DataFrame(
    common_rows
).merge(
    dictionary,
    on="feature_id",
    validate="many_to_one"
)

common_table.to_csv(
    OUT_67A /
    "common_feature_normalized_attributions.csv",
    index=False
)

# ============================================================
# 6. MODEL CONSENSUS WITHOUT RAW SCALE POOLING
# ============================================================

consensus = (
    common_table.groupby(
        [
            "outcome",
            "feature_id",
            "feature_name",
            "source_family"
        ],
        as_index=False
    )
    .agg(
        mean_rank=("rank","mean"),

        median_rank=("rank","median"),

        rank_sd=("rank","std"),

        models_represented=("model","nunique"),

        mean_normalized_magnitude=(
            "normalized_magnitude","mean"
        )
    )
)

assert (
    consensus["models_represented"]==7
).all()

consensus = consensus.sort_values(
    ["outcome","mean_rank"]
)

consensus.to_csv(
    OUT_67A /
    "common_feature_rank_consensus.csv",
    index=False
)

for outcome in OUTCOMES:

    print("\nCONSENSUS TOP 10:",outcome)

    display(
        consensus.loc[
            consensus["outcome"]==outcome
        ].head(10)
    )

# ============================================================
# 7. V4 VERSUS ORIGINAL TRANSFORMER
# ============================================================

v4 = MODEL_DATA["V4 Transformer"]
original = MODEL_DATA["Original Transformer"]

common = np.intersect1d(
    v4["feature_ids"],
    original["feature_ids"]
)

iv = pd.Index(
    v4["feature_ids"]
).get_indexer(common)

io = pd.Index(
    original["feature_ids"]
).get_indexer(common)

shift_rows = []

for k,outcome in enumerate(OUTCOMES):

    vm = normalized(
        v4["global_magnitude"][k,iv]
    )

    om = normalized(
        original["global_magnitude"][k,io]
    )

    vr = pd.Series(vm).rank(
        ascending=False,
        method="average"
    ).to_numpy()

    orange = pd.Series(om).rank(
        ascending=False,
        method="average"
    ).to_numpy()

    for j,fid in enumerate(common):

        shift_rows.append({

            "outcome":outcome,

            "feature_id":int(fid),

            "v4_share":float(vm[j]),

            "original_share":float(om[j]),

            "v4_minus_original_share":
                float(vm[j]-om[j]),

            "v4_rank":float(vr[j]),

            "original_rank":float(orange[j]),

            "rank_improvement":
                float(orange[j]-vr[j])
        })

shift_table = pd.DataFrame(
    shift_rows
).merge(
    dictionary,
    on="feature_id",
    validate="many_to_one"
)

shift_table.to_csv(
    OUT_67A /
    "v4_original_feature_rank_shifts.csv",
    index=False
)

SUMMARY_67A = {

    "status":"PASS",

    "models_compared":len(MODEL_DATA),

    "validation_stays":2621,

    "outcomes":3,

    "pairwise_comparisons":
        len(feature_agreement),

    "all_model_common_features":
        len(COMMON_FEATURE_IDS),

    "mean_pairwise_feature_spearman":float(
        feature_agreement["spearman"].mean()
    ),

    "identity_alignment_verified":True,

    "label_alignment_verified":True,

    "raw_attribution_scale_pooled":False,

    "unavailable_features_treated_as_zero":False,

    "causal_interpretation":False,

    "training_executed":False,

    "test_data_used":False
}

save_json(
    SUMMARY_67A,
    OUT_67A / "summary.json"
)

print("\nCELL 67A SUMMARY")
print(json.dumps(SUMMARY_67A,indent=2))

print("\nCELL_67A_PASS")


# ============================================================
# CELL 67B
# 8. CLINICAL SOURCE-FAMILY ATTRIBUTION
# ============================================================

family_rows = []
family_data = {}

for name,data in MODEL_DATA.items():

    fids = data["feature_ids"]

    families = sorted({
        FAMILY_MAP[int(fid)]
        for fid in fids
    })

    family_abs = np.zeros(
        (3,2621,3,len(families)),
        dtype=np.float64
    )

    for j,family in enumerate(families):

        mask = np.array([
            FAMILY_MAP[int(fid)]==family
            for fid in fids
        ])

        family_abs[:,:,:,j] = (
            data["feature_abs"][:,:,:,mask]
            .sum(-1)
        )

    assert np.allclose(

        family_abs.sum(-1),

        data["feature_abs"].sum(-1),

        rtol=1e-8,
        atol=1e-8
    )

    magnitude = family_abs.mean(
        axis=(0,1)
    )

    family_data[name] = {

        "families":families,

        "magnitude":magnitude,

        "patient_attribution":family_abs
    }

    for k,outcome in enumerate(
        OUTCOMES
    ):

        fractions = normalized(
            magnitude[k]
        )

        for j,family in enumerate(
            families
        ):

            feature_count = sum(
                FAMILY_MAP[int(fid)]==family
                for fid in fids
            )

            family_rows.append({

                "model":name,

                "outcome":outcome,

                "source_family":family,

                "features_represented":
                    feature_count,

                "mean_absolute_attribution":
                    float(magnitude[k,j]),

                "magnitude_fraction":
                    float(fractions[j]),

                "magnitude_per_feature":
                    float(
                        magnitude[k,j]/
                        feature_count
                    )
            })

family_table = pd.DataFrame(
    family_rows
)

family_table.to_csv(
    OUT_67B /
    "native_clinical_family_attributions.csv",
    index=False
)

# ============================================================
# 9. FAIR FAMILY COMPARISON USING COMMON FEATURES
# ============================================================

common_families = sorted({
    FAMILY_MAP[int(fid)]
    for fid in COMMON_FEATURE_IDS
})

common_family_rows = []

for name,data in MODEL_DATA.items():

    indices = pd.Index(
        data["feature_ids"]
    ).get_indexer(
        COMMON_FEATURE_IDS
    )

    common_magnitude = data[
        "global_magnitude"
    ][:,indices]

    family_matrix = np.zeros(
        (3,len(common_families))
    )

    for j,family in enumerate(
        common_families
    ):

        mask = np.array([
            FAMILY_MAP[int(fid)]==family
            for fid in COMMON_FEATURE_IDS
        ])

        family_matrix[:,j] = (
            common_magnitude[:,mask]
            .sum(-1)
        )

    assert np.allclose(

        family_matrix.sum(-1),

        common_magnitude.sum(-1)
    )

    for k,outcome in enumerate(
        OUTCOMES
    ):

        fractions = normalized(
            family_matrix[k]
        )

        for j,family in enumerate(
            common_families
        ):

            common_family_rows.append({

                "model":name,

                "outcome":outcome,

                "source_family":family,

                "magnitude_fraction":
                    float(fractions[j])
            })

common_family_table = pd.DataFrame(
    common_family_rows
)

common_family_table.to_csv(
    OUT_67B /
    "common_feature_family_attributions.csv",
    index=False
)

# ============================================================
# 10. PAIRWISE FAMILY RANK AGREEMENT
# ============================================================

family_agreement_rows = []

for outcome in OUTCOMES:

    pivot = (
        common_family_table.loc[
            common_family_table[
                "outcome"
            ]==outcome
        ].pivot(
            index="source_family",

            columns="model",

            values="magnitude_fraction"
        )
    )

    assert pivot.notna().all().all()

    for a,b in itertools.combinations(
        pivot.columns,2
    ):

        result = compare_vectors(
            pivot[a].to_numpy(),
            pivot[b].to_numpy(),
            top_k=3
        )

        if result is None:
            continue

        family_agreement_rows.append({

            "model_a":a,

            "model_b":b,

            "outcome":outcome,

            "common_families":
                len(common_families),

            **result
        })

family_agreement = pd.DataFrame(
    family_agreement_rows
)

family_agreement.to_csv(
    OUT_67B /
    "pairwise_family_agreement.csv",
    index=False
)

# ============================================================
# 11. PATIENT-LEVEL SEED AGREEMENT
# ============================================================

patient_stability_rows = []

for name,data in family_data.items():

    array = data[
        "patient_attribution"
    ]

    for k,outcome in enumerate(
        OUTCOMES
    ):

        agreement = []

        for a,b in [
            (0,1),(0,2),(1,2)
        ]:

            valid = (

                (array[a,:,k].sum(-1)>0)

                &

                (array[b,:,k].sum(-1)>0)
            )

            top_a = array[
                a,:,k
            ].argmax(-1)

            top_b = array[
                b,:,k
            ].argmax(-1)

            rate = (
                float(
                    (top_a[valid]==top_b[valid])
                    .mean()
                )

                if valid.any()
                else None
            )

            patient_stability_rows.append({

                "model":name,

                "outcome":outcome,

                "seed_a":SEEDS[a],

                "seed_b":SEEDS[b],

                "evaluable_stays":
                    int(valid.sum()),

                "top_family_agreement":rate
            })

patient_stability = pd.DataFrame(
    patient_stability_rows
)

patient_stability.to_csv(
    OUT_67B /
    "patient_level_family_seed_agreement.csv",
    index=False
)

# ============================================================
# 12. V4 FAMILY RESULTS
# ============================================================

print("\nV4 NATIVE FAMILY ATTRIBUTIONS")

display(
    family_table.loc[
        family_table["model"]
        =="V4 Transformer"
    ].sort_values(
        ["outcome","magnitude_fraction"],
        ascending=[True,False]
    )
)

print("\nV4 PATIENT-LEVEL SEED AGREEMENT")

display(
    patient_stability.loc[
        patient_stability["model"]
        =="V4 Transformer"
    ]
)

# ============================================================
# 13. INVENTORY OTHER ATTRIBUTION METHODS
# ============================================================

# These methods are preserved separately.
# Do not silently pool pooled-variable,
# representation-level or historical-task
# attribution scores with matched event models.

OTHER_ROOTS = {

    "Logistic regression":
        "CELL_061_logistic_interpretability",

    "XGBoost":
        "CELL_062_xgboost_interpretability",

    "MLP":
        "CELL_063_mlp_interpretability",

    "Time-aware GRU":
        "CELL_064C_time_aware_gru",

    "Hourly Transformer":
        "CELL_065B_hourly_transformer",

    "Frozen MOMENT":
        "CELL_065C_frozen_moment_interpretation",

    "Historical V2":
        "CELL_066B_historical_v2_interpretation",

    "Historical V3":
        "CELL_066C_historical_v3_interpretation"
}

other_inventory = []

for model,folder in OTHER_ROOTS.items():

    root = SHARED_INTERP_ROOT / folder

    assert root.exists()

    summary = read_json(
        root / "summary.json"
    )

    assert summary["status"]=="PASS"

    for path in sorted(
        root.glob("*.csv")
    ):

        if not any(
            term in path.name.lower()
            for term in [
                "attribution",
                "contribution",
                "importance",
                "perturbation",
                "consistency"
            ]
        ):

            continue

        headers = pd.read_csv(
            path,nrows=0
        ).columns.tolist()

        other_inventory.append({

            "model":model,

            "file":str(path),

            "columns":json.dumps(headers),

            "sha256":sha256_file(path)
        })

pd.DataFrame(
    other_inventory
).to_csv(
    OUT_67B /
    "additional_model_interpretation_inventory.csv",
    index=False
)

SUMMARY_67B = {

    "status":"PASS",

    "matched_models_compared":7,

    "additional_models_inventoried":8,

    "validation_stays":2621,

    "common_feature_count":
        len(COMMON_FEATURE_IDS),

    "common_clinical_families":
        len(common_families),

    "family_pairwise_comparisons":
        len(family_agreement),

    "mean_pairwise_family_spearman":float(
        family_agreement[
            "spearman"
        ].mean()
    ),

    "patient_level_seed_comparisons":
        len(patient_stability),

    "family_aggregation_verified":True,

    "common_feature_comparison_used":True,

    "historical_tasks_pooled_with_matched_task":
        False,

    "different_attribution_methods_pooled":
        False,

    "causal_interpretation":False,

    "training_executed":False,

    "test_data_used":False,

    "runtime_minutes":round(
        (time.time()-START_67)/60,3
    )
}

save_json(
    SUMMARY_67B,
    OUT_67B / "summary.json"
)

print("\nCELL 67B SUMMARY")
print(json.dumps(SUMMARY_67B,indent=2))

print("\nCELL_67B_PASS")

print("\nCELL_67AB_COMPLETE")