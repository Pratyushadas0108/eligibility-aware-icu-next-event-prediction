# Authorized artifacts and data access

The repository intentionally does not bundle MIMIC-IV data, patient-level outputs, trained weights or fitted preprocessing tables. Obtain MIMIC-IV v3.1 through the authorized PhysioNet credentialed process, follow the applicable data-use agreement, and use an approved local/BigQuery research environment. Do not commit source data or identifiable or restricted derivatives. Permission to redistribute fitted models, vocabularies or statistics must be assessed separately; no permission is asserted here.

The new notebooks accept `ICU_ARTIFACT_DIR`, pointing outside the checkout. The following names are local aliases for original files (copy/rename locally without modifying bytes):

| Required name | Original artifact |
|---|---|
| `train_vocabularies.json` | TRAIN-only frozen R150/R151 vocabulary |
| `train_numeric_normalization.csv` | TRAIN-only frozen numeric parameters |
| `v4_{seed}.pt` | V4_CONFIRM_C selected checkpoint |
| `original_{seed}.pt` | Original correction Transformer selected checkpoint |
| `standard_{seed}.pt` | B01 selected checkpoint |
| `strats_{seed}.pt` | B03 selected checkpoint |
| `train_variable_dictionary.csv` | Original 191-variable STraTS dictionary |
| `summary_scaler.npz` | Original pooled TRAIN scaler |
| `selected_logistic_coefficients.npz` | Selected four-class logistic parameters |
| `xgboost_{seed}.json` | Original depth3_child1 selected model.json |
| `B02-A_{seed}.pt`, `B02-B_{seed}.pt`, `B02-C_{seed}.pt` | Frozen-head, full fine-tuned and trained random-initialized MOMENT checkpoints |
| `moment_public/config.json`, `moment_public/model.safetensors` | Exact MOMENT-1-small revision in artifact registry |

`{seed}` is 2026, 2027 or 2028. See `configs/inference_artifacts.json` for fingerprints. The public MOMENT weights are distinguished from locally trained checkpoints. The original archived `momentfm` package must be available on the Python import path, with its dependencies and original configuration. M07 used 21 archived Python files and the exact revision recorded in the registry; that package is not copied into this candidate. The refactored code verifies the public weights; Phase 7D recorded the current public config hash and the 21 archived Python files, but does not independently verify the installed package or public config against original historical fingerprints. Use the original verified environment, not an arbitrary package version. See M07 summary for observed historical versions. Set `ICU_MOMENT_DEVICE=cuda` only if desired; no GPU is required for the evidence walkthrough. No artifact is fetched automatically.

For manuscript reproduction from authorized clinical records, follow `SQL_EXECUTION_ORDER.md` and existing base-repository data lineage documents. SQL rendering is not a successful BigQuery replay. Never run preserved original scripts against production tables or export their restricted per-stay results.


Notebook 04 also supports external authorized artifacts using the same aliases. In its editable cell set `MODE = "authorized"`, set `ARTIFACT_DIR` or `ICU_ARTIFACT_DIR`, choose model groups, and point `INPUT_PATH` at a compatible one-stay CSV or JSON file. The authorized artifact directory must be outside the repository. Its default artifact-free mode is strictly synthetic, with invented preprocessing and random weights. See `examples/custom_inputs/README.md`.
