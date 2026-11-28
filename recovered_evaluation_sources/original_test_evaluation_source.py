# R193 — FROZEN SECONDARY TEST EVALUATION
from pathlib import Path
import ast
import gc
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    average_precision_score, accuracy_score,
    balanced_accuracy_score, f1_score,
)

BASE = Path(
    "/content/drive/MyDrive/MIMIC_IV_Colab_Project/reports/paper_final/"
    "corrective_development_20261027T173952_080332Z"
)
PROTOCOL_DIR = BASE / "correction_development_protocol_20261027T194854_918871Z"
RUN = PROTOCOL_DIR / "transformer_refit_v1"
CONTRACT_DIR = BASE / "secondary_test_contract_20261027T204159_040609Z"
ENCODED = BASE / "test_encoded_sequences_20261028T212754_697390Z"
VERIFICATION = ENCODED / "independent_test_verification_20261028T213307_073417Z"
TARGETS = BASE / "test_target_reconstruction_20261027T204750_140922Z"
BASELINE = BASE / "pooled_logistic_development_20261027T195128_893502Z"
MODEL_DIR = BASE / "transformer_implementation_check_20261027T195655_069569Z"
BUNDLE = BASE / (
    "assembly_source_recovery_20261028T212003_512876Z/"
    "saved_assembly_and_encoding_sources.json"
)
EXPECTED_PROTOCOL = (
    "65bc0e2a1860749c8ccdc4b32c34a128529686a4f780f144cc625ed30ed5eaf0"
)
EXPECTED_CONTRACT = (
    "cd0d87dd58865d9f9cf39635b53b6979d572448d5f94ff9336f899b1551937f6"
)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def metrics(y, probabilities):
    onehot = np.eye(4)[y]
    predicted = probabilities.argmax(axis=1)
    return {
        "macro_auprc": float(
            average_precision_score(onehot, probabilities, average="macro")
        ),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(
            f1_score(y, predicted, labels=[0, 1, 2, 3],
                     average="macro", zero_division=0)
        ),
        "multiclass_brier_sum": float(
            np.square(probabilities - onehot).sum(axis=1).mean()
        ),
    }

def align(ids, labels, probabilities, expected_ids, expected_labels):
    assert len(np.unique(ids)) == len(ids)
    order = np.argsort(ids)
    ids, labels, probabilities = ids[order], labels[order], probabilities[order]
    assert np.array_equal(ids, expected_ids)
    assert np.array_equal(labels, expected_labels)
    assert probabilities.shape == (len(ids), 4)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    return probabilities

print("=" * 76)
print("R193 — FROZEN SECONDARY TEST EVALUATION")
print("=" * 76)

assert sha(PROTOCOL_DIR / "development_protocol.json") == EXPECTED_PROTOCOL
assert sha(CONTRACT_DIR / "secondary_test_evaluation_contract.json") == EXPECTED_CONTRACT
protocol = read_json(PROTOCOL_DIR / "development_protocol.json")
contract = read_json(CONTRACT_DIR / "secondary_test_evaluation_contract.json")
verification = read_json(VERIFICATION / "status.json")
assert verification["status"] == "TEST_PREPROCESSING_AND_SEQUENCE_VERIFICATION_PASS"
assert verification["contract_sha256"] == EXPECTED_CONTRACT
assert sha(ENCODED / "sequence_manifest.csv") == verification["sequence_manifest_sha256"]

target_path = TARGETS / "RESTRICTED_targets_12h_test.npz"
assert sha(target_path) == verification["target_file_sha256"]
with np.load(target_path, allow_pickle=False) as a:
    valid = a["next_event_valid_mask"].astype(bool)
    expected_ids = a["stay_ids"][valid].astype(np.int64)
    expected_y = a["next_event_label"][valid].astype(np.int64)
order = np.argsort(expected_ids)
expected_ids, expected_y = expected_ids[order], expected_y[order]
assert len(expected_ids) == 2735
assert np.array_equal(np.bincount(expected_y, minlength=4), [480, 1993, 148, 114])

identity = read_json(RUN / "run_identity.json")
assert identity["protocol_sha256"] == EXPECTED_PROTOCOL

artifacts = protocol["artifacts"].copy()
loader_path = Path(artifacts["loader_source"])
model_path = MODEL_DIR / "correction_event_transformer.py"
assert sha(loader_path) == identity["loader_source_sha256"]
assert sha(model_path) == identity["model_source_sha256"]

loader_ns, model_ns = {}, {}
exec(compile(loader_path.read_text(), str(loader_path), "exec"), loader_ns)
exec(compile(model_path.read_text(), str(model_path), "exec"), model_ns)
DatasetClass = loader_ns["CorrectionSequenceDataset"]
collate = loader_ns["correction_collate"]
ModelClass = model_ns["CorrectionEventTransformer"]

baseline_manifest = read_json(BASELINE / "baseline_manifest.json")
assert baseline_manifest["protocol_sha256"] == EXPECTED_PROTOCOL
for name, expected in baseline_manifest["output_sha256"].items():
    assert sha(BASELINE / name) == expected

vocab = read_json(
    Path(artifacts["preprocessing_directory"]) / "train_vocabularies.json"
)
nf = len(vocab["feature_vocabulary"])
nc = len(vocab["category_vocabulary"])
dimension = 3 * nf + nc
clip_lower, clip_upper = protocol[
    "common_input_policy"
]["numeric_value_clip_for_both_models"]

# Extract only R157's pooling loop body—not fitting or model-selection code.
bundle = read_json(BUNDLE)
records = [x for x in bundle["matches"] if x["label"] == "R157"]
assert len({x["source_sha256"] for x in records}) == 1
pool_source = records[0]["source"]
assert hashlib.sha256(pool_source.encode()).hexdigest() == records[0]["source_sha256"]

tree = ast.parse(pool_source)
pool_loops = [
    node for node in tree.body
    if isinstance(node, ast.For)
    and isinstance(node.target, ast.Tuple)
    and [ast.unparse(x) for x in node.target.elts] == ["split", "expected_n"]
]
assert len(pool_loops) == 1
function = ast.FunctionDef(
    name="pool_saved_sequences",
    args=ast.arguments(
        posonlyargs=[], args=[ast.arg(arg="split"), ast.arg(arg="expected_n")],
        kwonlyargs=[], kw_defaults=[], defaults=[],
    ),
    body=pool_loops[0].body,
    decorator_list=[],
)
exec(
    compile(
        ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
        "<frozen_R157_pooling_only>", "exec",
    ),
    globals(),
)
prepared = {}

with np.load(BASELINE / "summary_scaler.npz", allow_pickle=False) as a:
    scaler_mean, scaler_scale = a["mean"], a["scale"]
assert scaler_mean.shape == scaler_scale.shape == (dimension,)
assert (scaler_scale > 0).all()

with np.load(BASELINE / "selected_logistic_coefficients.npz", allow_pickle=False) as a:
    coefficients, intercept = a["coef"], a["intercept"]
    assert np.array_equal(a["classes"], [0, 1, 2, 3])

def logistic_probabilities(X):
    standardized = (X - scaler_mean) / scaler_scale
    logits = standardized @ coefficients.T + intercept
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return standardized, probabilities

# Verify pooling/scaling on development validation before TEST inference.
pool_saved_sequences("VALIDATION", 2621)
scaled_validation, replay_validation = logistic_probabilities(
    prepared["VALIDATION"]["X"]
)
with np.load(BASELINE / "RESTRICTED_pooled_validation.npz", allow_pickle=False) as a:
    assert np.array_equal(a["stay_ids"], prepared["VALIDATION"]["stay_ids"])
    assert np.array_equal(a["labels"], prepared["VALIDATION"]["labels"])
    assert np.allclose(scaled_validation, a["X"], atol=1e-10, rtol=0)
with np.load(BASELINE / "RESTRICTED_validation_predictions.npz", allow_pickle=False) as a:
    assert np.array_equal(a["stay_ids"], prepared["VALIDATION"]["stay_ids"])
    assert np.allclose(replay_validation, a["probabilities"], atol=1e-10, rtol=1e-10)
del prepared["VALIDATION"], scaled_validation, replay_validation
print("Frozen pooling, scaler and logistic validation replay: PASS")

# TEST-only paths; no changes to the frozen development artifacts.
artifacts["sequence_directory"] = str(ENCODED)
artifacts["target_directory"] = str(TARGETS)
pool_saved_sequences("TEST", 2735)
scaled_test, logistic_p = logistic_probabilities(prepared["TEST"]["X"])
logistic_p = align(
    prepared["TEST"]["stay_ids"], prepared["TEST"]["labels"],
    logistic_p, expected_ids, expected_y,
)
print("TEST loader, labels and pooling alignment: PASS")

OUT = CONTRACT_DIR / "secondary_test_evaluation_v1"
assert not OUT.exists(), (
    "STOP: this evaluation directory already exists. "
    "Inspect/resume its saved results instead of starting another evaluation."
)
OUT.mkdir(parents=True, exist_ok=False)
(OUT / "build_state.json").write_text(json.dumps({"status": "BUILDING"}))

np.savez_compressed(
    OUT / "RESTRICTED_logistic_test_predictions.npz",
    stay_ids=expected_ids, labels=expected_y, probabilities=logistic_p,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print("Device:", device)
print("AMP: disabled | Output masking: none")

dataset = DatasetClass(ENCODED, target_path, "TEST", cache_size=2)
assert len(dataset) == 2735
loader = DataLoader(
    dataset, batch_size=32, shuffle=False, num_workers=0,
    pin_memory=(device.type == "cuda"), collate_fn=collate,
)

rows = [{
    "model": "Selected pooled logistic", "n": 2735,
    **metrics(expected_y, logistic_p),
}]
seed_probabilities, checkpoint_hashes = [], {}

for selected in contract["frozen_models"]["transformer_checkpoints"]:
    seed = int(selected["seed"])
    checkpoint_path = Path(selected["checkpoint"])
    assert sha(checkpoint_path) == selected["checkpoint_sha256"]
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    assert checkpoint["identity"] == identity
    assert int(checkpoint["seed"]) == seed
    assert int(checkpoint["best_epoch"]) == int(selected["selected_epoch"])

    model = ModelClass(
        checkpoint["vocabulary_sizes"], checkpoint["config"], 512
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    ids_all, y_all, p_all = [], [], []
    started = time.monotonic()
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, start=1):
            inputs = {
                k: v.to(device, non_blocking=True)
                for k, v in batch["inputs"].items()
            }
            probabilities = torch.softmax(
                model(inputs).float(), dim=1
            ).cpu().numpy()
            ids_all.append(batch["audit_stay_ids"].cpu().numpy())
            y_all.append(batch["labels"].cpu().numpy())
            p_all.append(probabilities)
            if batch_number % 20 == 0:
                print(
                    f"Seed {seed}: {batch_number}/{len(loader)} batches | "
                    f"{time.monotonic() - started:.0f}s"
                )

    p = align(
        np.concatenate(ids_all), np.concatenate(y_all),
        np.concatenate(p_all).astype(np.float64),
        expected_ids, expected_y,
    )
    np.savez_compressed(
        OUT / f"RESTRICTED_transformer_seed_{seed}_test_predictions.npz",
        stay_ids=expected_ids, labels=expected_y, probabilities=p,
    )
    seed_probabilities.append(p)
    checkpoint_hashes[str(checkpoint_path)] = sha(checkpoint_path)
    rows.append({
        "model": f"Transformer seed {seed}", "n": 2735,
        **metrics(expected_y, p),
    })
    del model, checkpoint
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

assert len(seed_probabilities) == 3
ensemble_p = np.mean(np.stack(seed_probabilities), axis=0)
rows.append({
    "model": "Transformer three-seed ensemble", "n": 2735,
    **metrics(expected_y, ensemble_p),
})
np.savez_compressed(
    OUT / "RESTRICTED_matched_test_predictions.npz",
    stay_ids=expected_ids, labels=expected_y,
    logistic_probabilities=logistic_p,
    transformer_seed_probabilities=np.stack(seed_probabilities),
    transformer_ensemble_probabilities=ensemble_p,
)

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "secondary_test_metrics.csv", index=False)
(OUT / "evaluation_manifest.json").write_text(json.dumps({
    "status": "FROZEN_SECONDARY_TEST_INFERENCE_COMPLETE",
    "analysis_role": "SECONDARY_PREVIOUSLY_EXPOSED_HOLDOUT_ANALYSIS",
    "contract_sha256": EXPECTED_CONTRACT,
    "development_protocol_sha256": EXPECTED_PROTOCOL,
    "verification_status_sha256": sha(VERIFICATION / "status.json"),
    "target_file_sha256": sha(target_path),
    "selected_checkpoint_sha256": checkpoint_hashes,
    "pooling_source_sha256": records[0]["source_sha256"],
    "baseline_manifest_sha256": sha(BASELINE / "baseline_manifest.json"),
    "loader_source_sha256": sha(loader_path),
    "model_source_sha256": sha(model_path),
    "evaluated_stays": 2735,
    "class_counts": np.bincount(expected_y, minlength=4).tolist(),
    "device": str(device),
    "amp": False,
    "output_masking": "NONE",
    "models_fitted": False,
    "models_reselected": False,
    "output_sha256": {
        p.name: sha(p) for p in OUT.iterdir()
        if p.is_file() and p.name != "build_state.json"
    },
}, indent=2))
(OUT / "build_state.json").write_text(json.dumps({"status": "COMPLETE"}))

dataset.cache.clear()
print("\nSECONDARY PREVIOUSLY EXPOSED TEST RESULTS")
print(summary.to_string(index=False))
print("\nSaved:", OUT)
print("No fitting, tuning, calibration fitting or model reselection.")
print("Next: paired uncertainty, per-class diagnostics and final handoff.")