# CELL 65D + 65E — COMPLETE MOMENT INTERPRETABILITY
# PRETRAINED AND RANDOM INITIALIZATION
# SIX FROZEN CHECKPOINTS — VALIDATION ONLY

import os
import sys
import ast
import copy
import json
import time
import random
import hashlib
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

START_MOMENT = time.time()

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

if DEVICE.type == "cuda":

    print("GPU:", torch.cuda.get_device_name(0))

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

torch.backends.mha.set_fastpath_enabled(False)

DRIVE_ROOT = Path("/content/drive/MyDrive")

EXT_ROOT = DRIVE_ROOT / "16_transformer_xai_extension"

PRETRAINED_ROOT = EXT_ROOT / "04_pretrained_transformers"

A100_OUTPUT_ROOT = (
    DRIVE_ROOT / "MIMIC_A100_Training_Outputs"
)

PRO_INTERP_ROOT = (
    A100_OUTPUT_ROOT / "09_final_interpretability"
)

OUT_78B = (
    PRO_INTERP_ROOT / "MOMENT_source_recovery"
)

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024*1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def save_json_atomic(obj, path):

    path = Path(path)

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(obj, indent=2, allow_nan=False)
    )

    os.replace(temp, path)

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# 1. RESTORE ORIGINAL MOMENT PACKAGE
# ============================================================

PACKAGE_ROOT = (
    PRETRAINED_ROOT /
    "CELL_023A_weight_verification" /
    "archived_package"
)

assert (
    PACKAGE_ROOT / "momentfm"
).exists(), "Archived MOMENT package missing"

sys.path.insert(
    0, str(PACKAGE_ROOT)
)

# Avoid silently using an already imported
# incompatible MOMENT implementation.

if "momentfm" in sys.modules:

    imported_path = Path(
        sys.modules["momentfm"].__file__
    )

    assert str(PACKAGE_ROOT) in str(imported_path), (
        "Different MOMENT version already imported. "
        "Restart Python session before this cell."
    )

from momentfm import MOMENTPipeline
import momentfm

assert str(PACKAGE_ROOT) in momentfm.__file__

print("Archived MOMENT implementation:")
print(momentfm.__file__)


# ============================================================
# 2. RECOVER EXACT VERIFIED PUBLIC MODEL CONFIGURATION
# ============================================================


PUBLIC_MODEL_ROOT = (
    PRETRAINED_ROOT /
    "public_checkpoints" /
    "MOMENT_1_small" /
    "411e288267f82cce86296dbe4d6c8bc533cc162f"
)

PUBLIC_CONFIG = json.loads(
    (PUBLIC_MODEL_ROOT / "config.json").read_text()
)

assert PUBLIC_CONFIG["patch_len"] == 8
assert PUBLIC_CONFIG["t5_config"]["d_model"] == 512

print("Exact original configuration restored")
print("Public weight reload not required")

# ============================================================
# 3. LOAD RECOVERED ORIGINAL FUNCTIONS
# ============================================================

source_inventory = json.loads(
    (
        OUT_78B /
        "recovered_source_inventory.json"
    ).read_text()
)

recovered_functions = {}

TARGETS = [
    "make_moment_model",
    "full_moment_forward"
]

for record in source_inventory:

    source_path = Path(
        record["saved_source"]
    )

    assert sha256_file(source_path) == (
        record["sha256"]
    )

    source = source_path.read_text()

    try:

        tree = ast.parse(source)

    except SyntaxError:

        continue

    for node in ast.walk(tree):

        if (
            isinstance(node, ast.FunctionDef)
            and node.name in TARGETS
        ):

            function_source = (
                ast.get_source_segment(
                    source,node
                )
            )

            if node.name in recovered_functions:

                assert (
                    recovered_functions[node.name]
                    == function_source
                ), "Duplicate source disagreement"

            recovered_functions[node.name] = (
                function_source
            )

assert set(TARGETS).issubset(
    recovered_functions
)

for name in TARGETS:

    exec(
        recovered_functions[name],
        globals()
    )

    print(name,": EXACT SOURCE RESTORED")


# ============================================================
# 4. VERIFY VALIDATION GRID AND CHECKPOINT INVENTORY
# ============================================================

VAL_GRID_PATH = (
    PRETRAINED_ROOT /
    "CELL_023B_clinical_adapter" /
    "RESTRICTED_moment_grid_validation.npz"
)

assert sha256_file(VAL_GRID_PATH) == (
    "f29898fb10eea123700f3ea65ce61461e95d5ebac94b68de8ddabaa4c7071973"
)

with np.load(
    VAL_GRID_PATH,
    allow_pickle=False
) as z:

    X = z["X"].astype(
        np.float32
    )

    IDS = z["stay_ids"].copy()

    LABELS = z["labels"].astype(
        np.int64
    )

    FEATURE_IDS = z[
        "feature_ids"
    ].copy()

assert X.shape == (2621,146,48)
assert len(np.unique(IDS)) == 2621

assert len(
    np.unique(FEATURE_IDS)
) == 73

assert np.isfinite(X).all()

assert np.bincount(
    LABELS,minlength=4
).tolist() == [488,1869,157,107]

assert np.isin(
    X[:,73:,:],[0,1]
).all()

N = len(IDS)

checkpoint_records = json.loads(
    (
        OUT_78B /
        "verified_checkpoint_inventory.json"
    ).read_text()
)

assert len(checkpoint_records)==6

for record in checkpoint_records:

    assert sha256_file(
        record["checkpoint"]
    ) == record["checkpoint_sha256"]

    assert sha256_file(
        record["predictions"]
    ) == record["prediction_sha256"]

print("\nSix checkpoints and validation grid: PASS")


# ============================================================
# 5. RECOVER EXACT CLINICAL FEATURE DICTIONARY
# ============================================================

dictionary_candidates = []

dictionary_roots = [

    DRIVE_ROOT /
    "VERIFIED_INTERP_100GB" /
    "CELL_057_feature_dictionary",

    EXT_ROOT / "01_audit"
]

for root in dictionary_roots:

    if not root.exists():
        continue

    for path in root.rglob("*.csv"):

        try:

            table = pd.read_csv(path)

        except Exception:

            continue

        if not {
            "feature_id","feature_name"
        }.issubset(table.columns):

            continue

        table = table.loc[
            table["feature_id"].notna()
        ].copy()

        try:

            table["feature_id"] = (
                table["feature_id"].astype(int)
            )

        except Exception:

            continue

        subset = table.loc[
            table["feature_id"].isin(FEATURE_IDS)
        ]

        if (
            len(subset)==73
            and subset["feature_id"].is_unique
        ):

            dictionary_candidates.append(
                (path,subset.copy())
            )

assert dictionary_candidates, (
    "Verified 73-feature dictionary not found"
)

dictionary_path,dictionary = (
    dictionary_candidates[0]
)

print("\nClinical dictionary:",dictionary_path)

print("All 73 feature IDs mapped: PASS")


# ============================================================
# 6. DEFINE METRIC AND REPLAY FUNCTIONS
# ============================================================

OUTCOMES = [
    "AKI",
    "Invasive ventilation",
    "Vasopressor"
]

SEEDS = [2026,2027,2028]

COMPONENTS = [
    "numeric_values",
    "observation_indicators"
]

PATCH_COUNT = 6

def class_ap(y,p):

    return np.asarray([
        average_precision_score(
            y==k,p[:,k]
        )
        for k in range(4)
    ])

def load_archived_predictions(path):

    with np.load(
        path,allow_pickle=False
    ) as z:

        id_key = next(
            (
                k for k in [
                    "stay_ids",
                    "ids"
                ]
                if k in z.files
            ),
            None
        )

        label_key = next(
            (
                k for k in [
                    "labels",
                    "y_true",
                    "targets"
                ]
                if k in z.files
            ),
            None
        )

        prob_key = next(
            (
                k for k in [
                    "probabilities",
                    "probs",
                    "validation_probabilities",
                    "selected_probabilities"
                ]
                if k in z.files
            ),
            None
        )

        assert all([
            id_key,
            label_key,
            prob_key
        ]), z.files

        archived_ids = z[id_key].copy()

        archived_labels = z[
            label_key
        ].copy()

        archived_probs = z[
            prob_key
        ].copy()

    assert len(
        np.unique(archived_ids)
    ) == N

    assert set(
        archived_ids
    ) == set(IDS)

    lookup = {
        int(sid):i
        for i,sid in enumerate(
            archived_ids
        )
    }

    order = [
        lookup[int(sid)]
        for sid in IDS
    ]

    assert np.array_equal(
        archived_labels[order],
        LABELS
    )

    p = archived_probs[order]

    assert p.shape == (N,4)

    return p


# ============================================================
# 7. SET GPU BATCH SIZE
# ============================================================

# MOMENT processes 146 channels separately.
# Keep gradient batches conservative.

BATCH_SIZE = (
    8 if DEVICE.type=="cuda" else 2
)

print("\nInterpretability batch size:",BATCH_SIZE)


# ============================================================
# 8. RUN COMPLETE INTERPRETATION PER MODEL
# ============================================================

def run_moment_interpretation(
    experiment,
    initialization,
    output_folder,
    expected_ensemble_ap
):

    started = time.time()

    OUT = PRO_INTERP_ROOT / output_folder

    OUT.mkdir(
        parents=True,exist_ok=True
    )

    component_abs = np.zeros(
        (3,N,3,2),
        dtype=np.float64
    )

    component_signed = np.zeros_like(
        component_abs
    )

    feature_abs = np.zeros(
        (3,N,3,73),
        dtype=np.float64
    )

    feature_signed = np.zeros_like(
        feature_abs
    )

    time_abs = np.zeros(
        (3,N,3,48),
        dtype=np.float64
    )

    time_signed = np.zeros_like(
        time_abs
    )

    patch_abs = np.zeros(
        (3,N,3,PATCH_COUNT),
        dtype=np.float64
    )

    baseline_probs = np.zeros(
        (3,N,4),
        dtype=np.float64
    )

    perturbed_probs = np.zeros(
        (3,N,2,4),
        dtype=np.float64
    )

    replay_records = []

    for s,seed in enumerate(SEEDS):

        record = next(
            r for r in checkpoint_records
            if r["experiment"]==experiment
            and r["seed"]==seed
        )

        archived = (
            load_archived_predictions(
                record["predictions"]
            )
        )

        seed_path = (
            OUT /
            f"RESTRICTED_seed_{seed}_attributions.npz"
        )

        # ----------------------------------------------------
        # Resume previously completed seed.
        # ----------------------------------------------------

        if seed_path.exists():

            with np.load(
                seed_path,
                allow_pickle=False
            ) as z:

                assert np.array_equal(
                    z["stay_ids"],IDS
                )

                assert np.array_equal(
                    z["labels"],LABELS
                )

                assert np.array_equal(
                    z["feature_ids"],FEATURE_IDS
                )

                assert z[
                    "checkpoint_sha256"
                ].item() == (
                    record["checkpoint_sha256"]
                )

                assert z[
                    "processed"
                ].all()

                component_abs[s] = z[
                    "component_abs"
                ]

                component_signed[s] = z[
                    "component_signed"
                ]

                feature_abs[s] = z[
                    "feature_abs"
                ]

                feature_signed[s] = z[
                    "feature_signed"
                ]

                time_abs[s] = z[
                    "time_abs"
                ]

                time_signed[s] = z[
                    "time_signed"
                ]

                patch_abs[s] = z[
                    "patch_abs"
                ]

                baseline_probs[s] = z[
                    "baseline_probs"
                ]

                perturbed_probs[s] = z[
                    "perturbed_probs"
                ]

            print(
                experiment,seed,
                ": RECOVERED COMPLETED SEED"
            )

        else:

            # ------------------------------------------------
            # Construct exact original architecture.
            # Full trained weights loaded strictly afterward.
            # ------------------------------------------------

            model = make_moment_model_for_replay(
                initialization,seed
            )

            checkpoint = torch.load(
                record["checkpoint"],
                map_location="cpu",
                weights_only=True
            )

            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True
            )

            assert sum(
                p.numel()
                for p in model.parameters()
            ) == 35636420

            model = model.to(
                DEVICE
            ).eval()

            # No parameter gradients needed.
            # Input gradients remain enabled.

            for parameter in model.parameters():

                parameter.requires_grad_(False)

            print(
                "\nMODEL:",experiment,
                "| SEED:",seed
            )

            # ------------------------------------------------
            # Verify full validation prediction replay
            # before expensive attribution.
            # ------------------------------------------------

            with torch.no_grad():

                for start in range(
                    0,N,BATCH_SIZE
                ):

                    end = min(
                        start+BATCH_SIZE,N
                    )

                    x = torch.from_numpy(
                        X[start:end]
                    ).to(DEVICE)

                    logits = full_moment_forward(
                        model,x
                    )

                    baseline_probs[
                        s,start:end
                    ] = (
                        logits.softmax(-1)
                        .cpu().numpy()
                    )

            error = np.abs(
                archived-baseline_probs[s]
            )

            class_error = np.abs(
                class_ap(
                    LABELS,archived
                )
                -class_ap(
                    LABELS,
                    baseline_probs[s]
                )
            )

            disagreement = int(
                (
                    archived.argmax(1)
                    !=baseline_probs[s].argmax(1)
                ).sum()
            )

            print("Replay max error:",error.max())
            print("Replay mean error:",error.mean())

            print(
                "Maximum class AP error:",
                class_error.max()
            )

            print(
                "Prediction disagreements:",
                disagreement
            )

            assert error.max() <= 5e-4
            assert error.mean() <= 5e-5
            assert class_error.max() <= 1e-4
            assert disagreement == 0

            print("Frozen prediction replay: PASS")

            # ------------------------------------------------
            # Input-gradient attribution and perturbation.
            # ------------------------------------------------

            processed = np.zeros(
                N,dtype=bool
            )

            for start in range(
                0,N,BATCH_SIZE
            ):

                end = min(
                    start+BATCH_SIZE,N
                )

                x = torch.from_numpy(
                    X[start:end]
                ).to(
                    DEVICE
                ).requires_grad_(True)

                logits = full_moment_forward(
                    model,x
                )

                for k in range(3):

                    contrast = (
                        logits[:,k+1]
                        -logits[:,0]
                    ).sum()

                    gradient = torch.autograd.grad(
                        contrast,
                        x,
                        retain_graph=(k<2),
                        allow_unused=False
                    )[0]

                    attribution = (
                        gradient*x
                    ).detach()

                    assert torch.isfinite(
                        attribution
                    ).all()

                    a = attribution.cpu().numpy()

                    magnitude = np.abs(a)

                    # Numeric versus observation channels.

                    component_abs[
                        s,start:end,k,0
                    ] = magnitude[
                        :,:73,:
                    ].sum(axis=(1,2))

                    component_abs[
                        s,start:end,k,1
                    ] = magnitude[
                        :,73:,:
                    ].sum(axis=(1,2))

                    component_signed[
                        s,start:end,k,0
                    ] = a[
                        :,:73,:
                    ].sum(axis=(1,2))

                    component_signed[
                        s,start:end,k,1
                    ] = a[
                        :,73:,:
                    ].sum(axis=(1,2))

                    # Combine corresponding value and
                    # indicator channels per feature.

                    feature_abs[
                        s,start:end,k
                    ] = (
                        magnitude[:,:73,:]
                        +magnitude[:,73:,:]
                    ).sum(-1)

                    feature_signed[
                        s,start:end,k
                    ] = (
                        a[:,:73,:]
                        +a[:,73:,:]
                    ).sum(-1)

                    # Temporal attribution across 48 bins.

                    time_abs[
                        s,start:end,k
                    ] = magnitude.sum(1)

                    time_signed[
                        s,start:end,k
                    ] = a.sum(1)

                    # Six native patches, eight bins each.

                    patch_abs[
                        s,start:end,k
                    ] = (
                        magnitude.sum(1)
                        .reshape(-1,6,8)
                        .sum(-1)
                    )

                # Component perturbations.
                # Retain identical input_mask and grid shape.

                with torch.no_grad():

                    for j in range(2):

                        modified = (
                            x.detach().clone()
                        )

                        if j==0:

                            modified[:,:73,:] = 0

                        else:

                            modified[:,73:,:] = 0

                        p = full_moment_forward(
                            model,modified
                        ).softmax(-1)

                        perturbed_probs[
                            s,start:end,j
                        ] = p.cpu().numpy()

                processed[start:end] = True

                if end%320==0 or end==N:

                    print(
                        f"{experiment} | "
                        f"Seed {seed}: {end}/{N}",
                        "| Minutes:",
                        round(
                            (time.time()-started)/60,
                            2
                        ),
                        flush=True
                    )

                del x,logits,gradient,attribution

            assert processed.all()

            # ------------------------------------------------
            # Verify attribution aggregation before saving.
            # ------------------------------------------------

            reference = (
                component_abs[s].sum(-1)
            )

            for other in [

                feature_abs[s].sum(-1),
                time_abs[s].sum(-1),
                patch_abs[s].sum(-1)

            ]:

                assert np.allclose(
                    reference,other,
                    rtol=1e-5,
                    atol=1e-5
                )

            temp = seed_path.with_name(
                seed_path.stem + ".tmp.npz"
            )

            np.savez_compressed(
                temp,
                stay_ids=IDS,
                labels=LABELS,
                feature_ids=FEATURE_IDS,
                checkpoint_sha256=record[
                    "checkpoint_sha256"
                ],
                component_abs=component_abs[s],
                component_signed=component_signed[s],
                feature_abs=feature_abs[s],
                feature_signed=feature_signed[s],
                time_abs=time_abs[s],
                time_signed=time_signed[s],
                patch_abs=patch_abs[s],
                baseline_probs=baseline_probs[s],
                perturbed_probs=perturbed_probs[s],
                processed=processed
            )

            os.replace(temp,seed_path)

            print("Seed artifacts saved:",seed)

            del model,checkpoint

            if DEVICE.type=="cuda":

                torch.cuda.empty_cache()

        # ----------------------------------------------------
        # Final replay verification for new or resumed seed.
        # ----------------------------------------------------

        error = np.abs(
            archived-baseline_probs[s]
        )

        class_error = np.abs(
            class_ap(
                LABELS,archived
            )
            -class_ap(
                LABELS,baseline_probs[s]
            )
        )

        disagreement = int(
            (
                archived.argmax(1)
                !=baseline_probs[s].argmax(1)
            ).sum()
        )

        assert error.max()<=5e-4
        assert error.mean()<=5e-5
        assert class_error.max()<=1e-4
        assert disagreement==0

        replay_records.append({
            "seed":seed,
            "maximum_error":float(
                error.max()
            ),
            "mean_error":float(
                error.mean()
            ),
            "maximum_class_AP_error":float(
                class_error.max()
            ),
            "prediction_disagreements":
                disagreement
        })

    # ========================================================
    # 9. VERIFY COMPLETE MODEL ATTRIBUTIONS
    # ========================================================

    for array in [

        component_abs,
        component_signed,
        feature_abs,
        feature_signed,
        time_abs,
        time_signed,
        patch_abs,
        baseline_probs,
        perturbed_probs

    ]:

        assert np.isfinite(array).all()

    for aggregated in [

        feature_abs.sum(-1),
        time_abs.sum(-1),
        patch_abs.sum(-1)

    ]:

        assert np.allclose(
            component_abs.sum(-1),
            aggregated,
            rtol=1e-5,
            atol=1e-5
        )

    assert np.allclose(
        component_signed.sum(-1),
        feature_signed.sum(-1),
        rtol=1e-5,
        atol=1e-4
    )

    assert np.allclose(
        component_signed.sum(-1),
        time_signed.sum(-1),
        rtol=1e-5,
        atol=1e-4
    )

    ensemble = baseline_probs.mean(0)

    baseline_ap = float(
        class_ap(
            LABELS,ensemble
        ).mean()
    )

    assert abs(
        baseline_ap-expected_ensemble_ap
    )<=1e-4

    print(
        "\nENSEMBLE REPLAY MACRO-AP:",
        baseline_ap
    )

    output_path = (
        OUT / "RESTRICTED_attributions.npz"
    )

    np.savez_compressed(
        output_path,
        stay_ids=IDS,
        labels=LABELS,
        feature_ids=FEATURE_IDS,
        component_abs=component_abs,
        component_signed=component_signed,
        feature_abs=feature_abs,
        feature_signed=feature_signed,
        time_abs=time_abs,
        time_signed=time_signed,
        patch_abs=patch_abs,
        baseline_probs=baseline_probs,
        perturbed_probs=perturbed_probs
    )

    # ========================================================
    # 10. COMPONENT ATTRIBUTION
    # ========================================================

    component_rows = []

    for k,outcome in enumerate(OUTCOMES):

        magnitude = component_abs[
            :,:,k
        ].mean(axis=(0,1))

        signed = component_signed[
            :,:,k
        ].mean(axis=(0,1))

        for j,component in enumerate(
            COMPONENTS
        ):

            component_rows.append({

                "outcome":outcome,

                "component":component,

                "mean_absolute_attribution":
                    float(magnitude[j]),

                "magnitude_fraction":
                    float(
                        magnitude[j]
                        /magnitude.sum()
                    ),

                "mean_signed_attribution":
                    float(signed[j])
            })

    component_table = pd.DataFrame(
        component_rows
    )

    display(component_table)

    component_table.to_csv(
        OUT / "component_attribution.csv",
        index=False
    )

    # ========================================================
    # 11. COMPONENT PERTURBATION
    # ========================================================

    perturbation_rows = []

    for j,component in enumerate(
        COMPONENTS
    ):

        p = perturbed_probs[
            :,:,j
        ].mean(0)

        aps = class_ap(LABELS,p)

        perturbation_rows.append({

            "component":component,

            "baseline_macro_ap":
                baseline_ap,

            "perturbed_macro_ap":
                float(aps.mean()),

            "macro_ap_drop":float(
                baseline_ap-aps.mean()
            ),

            "aki_ap":float(aps[1]),

            "ventilation_ap":
                float(aps[2]),

            "vasopressor_ap":
                float(aps[3])
        })

    perturbation_table = pd.DataFrame(
        perturbation_rows
    )

    display(perturbation_table)

    perturbation_table.to_csv(
        OUT / "component_perturbation.csv",
        index=False
    )

    # ========================================================
    # 12. CLINICAL FEATURE ATTRIBUTION
    # ========================================================

    feature_rows = []

    observed = X[:,73:,:]>0

    for k,outcome in enumerate(
        OUTCOMES
    ):

        magnitude = feature_abs[
            :,:,k
        ].mean(axis=(0,1))

        signed = feature_signed[
            :,:,k
        ].mean(axis=(0,1))

        for j,fid in enumerate(
            FEATURE_IDS
        ):

            observed_stays = (
                observed[:,j,:]
                .any(1)
            )

            feature_rows.append({

                "outcome":outcome,

                "feature_id":int(fid),

                "observation_fraction":
                    float(
                        observed_stays.mean()
                    ),

                "mean_absolute_attribution":
                    float(magnitude[j]),

                "mean_signed_attribution":
                    float(signed[j])
            })

    feature_table = pd.DataFrame(
        feature_rows
    ).merge(
        dictionary,
        on="feature_id",
        how="left",
        validate="many_to_one"
    )

    feature_table.to_csv(
        OUT / "clinical_feature_attribution.csv",
        index=False
    )

    for outcome in OUTCOMES:

        print("\nTOP FEATURES:",outcome)

        display(
            feature_table.loc[
                feature_table["outcome"]
                ==outcome
            ].nlargest(
                10,
                "mean_absolute_attribution"
            )
        )

    # ========================================================
    # 13. TEMPORAL AND PATCH ATTRIBUTION
    # ========================================================

    temporal_rows = []
    patch_rows = []

    for k,outcome in enumerate(
        OUTCOMES
    ):

        time_magnitude = time_abs[
            :,:,k
        ].mean(axis=(0,1))

        patch_magnitude = patch_abs[
            :,:,k
        ].mean(axis=(0,1))

        for t in range(48):

            temporal_rows.append({

                "outcome":outcome,

                "bin":t,

                "start_hour":t/4,

                "end_hour":(t+1)/4,

                "mean_absolute_attribution":
                    float(time_magnitude[t]),

                "magnitude_fraction":
                    float(
                        time_magnitude[t]
                        /time_magnitude.sum()
                    )
            })

        for t in range(6):

            patch_rows.append({

                "outcome":outcome,

                "patch":t,

                "start_hour":2*t,

                "end_hour":2*(t+1),

                "mean_absolute_attribution":
                    float(patch_magnitude[t]),

                "magnitude_fraction":
                    float(
                        patch_magnitude[t]
                        /patch_magnitude.sum()
                    )
            })

    pd.DataFrame(
        temporal_rows
    ).to_csv(
        OUT / "temporal_attribution.csv",
        index=False
    )

    pd.DataFrame(
        patch_rows
    ).to_csv(
        OUT / "patch_attribution.csv",
        index=False
    )

    # ========================================================
    # 14. ACROSS-SEED CONSISTENCY
    # ========================================================

    consistency_rows = []

    observed_features = (
        observed.any(axis=(0,2))
    )

    for k,outcome in enumerate(
        OUTCOMES
    ):

        for a,b in [
            (0,1),(0,2),(1,2)
        ]:

            feature_a = feature_abs[
                a,:,k
            ].mean(0)[observed_features]

            feature_b = feature_abs[
                b,:,k
            ].mean(0)[observed_features]

            time_a = time_abs[
                a,:,k
            ].mean(0)

            time_b = time_abs[
                b,:,k
            ].mean(0)

            consistency_rows.append({

                "outcome":outcome,

                "seed_a":SEEDS[a],

                "seed_b":SEEDS[b],

                "feature_spearman":float(
                    spearmanr(
                        feature_a,feature_b
                    ).statistic
                ),

                "temporal_spearman":float(
                    spearmanr(
                        time_a,time_b
                    ).statistic
                )
            })

    consistency = pd.DataFrame(
        consistency_rows
    )

    display(consistency)

    consistency.to_csv(
        OUT / "seed_rank_consistency.csv",
        index=False
    )

    # ========================================================
    # 15. FINAL MODEL SUMMARY
    # ========================================================

    summary = {

        "status":"PASS",

        "model":experiment,

        "initialization":
            initialization,

        "validation_stays":N,

        "seeds":SEEDS,

        "parameters_per_seed":
            35636420,

        "baseline_macro_ap":
            baseline_ap,

        "replay_records":
            replay_records,

        "clinical_features":73,

        "numeric_channels":73,

        "observation_indicator_channels":73,

        "temporal_bins":48,

        "native_patches":6,

        "component_perturbation":
            perturbation_rows,

        "mean_feature_rank_consistency":
            float(
                consistency[
                    "feature_spearman"
                ].mean()
            ),

        "mean_temporal_rank_consistency":
            float(
                consistency[
                    "temporal_spearman"
                ].mean()
            ),

        "attribution_aggregation_verified":
            True,

        "method":
            "Input gradient times activation",

        "target":
            "Clinical outcome logit minus no-event logit",

        "complete_logit_decomposition_claimed":
            False,

        "internal_attention_attribution_claimed":
            False,

        "zero_perturbation_may_be_out_of_distribution":
            True,

        "attribution_is_causal":
            False,

        "training_executed":
            False,

        "test_data_used":
            False,

        "attribution_sha256":
            sha256_file(output_path),

        "runtime_minutes":
            round(
                (time.time()-started)/60,3
            )
    }

    save_json_atomic(
        summary,
        OUT / "summary.json"
    )

    print("\nFINAL MODEL SUMMARY")

    print(
        json.dumps(summary,indent=2)
    )

    return summary


# ============================================================
# CELL 65D — FINE-TUNED PRETRAINED MOMENT
# ============================================================

RESULT_65D = run_moment_interpretation(

    experiment="B02-B",

    initialization="pretrained",

    output_folder=(
        "CELL_065D_finetuned_moment_interpretation"
    ),

    expected_ensemble_ap=(
        0.4281139026247413
    )
)

assert RESULT_65D["status"]=="PASS"

print("\nCELL_65D_PASS")


# ============================================================
# CELL 65E — FINE-TUNED RANDOM MOMENT
# ============================================================

RESULT_65E = run_moment_interpretation(

    experiment="B02-C",

    initialization="random",

    output_folder=(
        "CELL_065E_random_moment_interpretation"
    ),

    expected_ensemble_ap=(
        0.4139855994362911
    )
)

assert RESULT_65E["status"]=="PASS"

print("\nCELL_65E_PASS")


# ============================================================
# 16. PRETRAINED VERSUS RANDOM ATTRIBUTION AGREEMENT
# ============================================================

ROOT_D = (
    PRO_INTERP_ROOT /
    "CELL_065D_finetuned_moment_interpretation"
)

ROOT_E = (
    PRO_INTERP_ROOT /
    "CELL_065E_random_moment_interpretation"
)

OUT_COMPARE = (
    PRO_INTERP_ROOT /
    "CELL_065DE_moment_comparison"
)

OUT_COMPARE.mkdir(exist_ok=True)

with np.load(
    ROOT_D / "RESTRICTED_attributions.npz",
    allow_pickle=False
) as d:

    with np.load(
        ROOT_E / "RESTRICTED_attributions.npz",
        allow_pickle=False
    ) as e:

        assert np.array_equal(
            d["stay_ids"],e["stay_ids"]
        )

        assert np.array_equal(
            d["labels"],e["labels"]
        )

        assert np.array_equal(
            d["feature_ids"],e["feature_ids"]
        )

        d_feature = d[
            "feature_abs"
        ].mean(axis=(0,1))

        e_feature = e[
            "feature_abs"
        ].mean(axis=(0,1))

        d_time = d[
            "time_abs"
        ].mean(axis=(0,1))

        e_time = e[
            "time_abs"
        ].mean(axis=(0,1))

        comparison_rows = []

        for k,outcome in enumerate(
            OUTCOMES
        ):

            d_top10 = set(
                np.argsort(
                    d_feature[k]
                )[-10:]
            )

            e_top10 = set(
                np.argsort(
                    e_feature[k]
                )[-10:]
            )

            comparison_rows.append({

                "outcome":outcome,

                "clinical_feature_spearman":
                    float(
                        spearmanr(
                            d_feature[k],
                            e_feature[k]
                        ).statistic
                    ),

                "temporal_spearman":
                    float(
                        spearmanr(
                            d_time[k],
                            e_time[k]
                        ).statistic
                    ),

                "top10_feature_overlap":
                    len(
                        d_top10&e_top10
                    ),

                "top10_jaccard":
                    len(d_top10&e_top10)
                    /len(d_top10|e_top10)
            })

comparison_table = pd.DataFrame(
    comparison_rows
)

print("\nPRETRAINED VERSUS RANDOM MOMENT")
display(comparison_table)

comparison_table.to_csv(
    OUT_COMPARE /
    "pretrained_random_attribution_agreement.csv",
    index=False
)

FINAL_DE = {

    "status":"PASS",

    "models_interpreted":2,

    "checkpoints_interpreted":6,

    "validation_stays":N,

    "pretrained_macro_ap":
        RESULT_65D["baseline_macro_ap"],

    "random_macro_ap":
        RESULT_65E["baseline_macro_ap"],

    "pretrained_feature_consistency":
        RESULT_65D[
            "mean_feature_rank_consistency"
        ],

    "random_feature_consistency":
        RESULT_65E[
            "mean_feature_rank_consistency"
        ],

    "cross_model_attribution_agreement":
        comparison_rows,

    "training_executed":False,

    "test_data_used":False,

    "runtime_minutes":round(
        (time.time()-START_MOMENT)/60,3
    )
}

save_json_atomic(
    FINAL_DE,
    OUT_COMPARE / "summary.json"
)

print("\nFINAL CELL 65D + 65E SUMMARY")
print(json.dumps(FINAL_DE,indent=2))

print("\nCELL_65DE_PASS")