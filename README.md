# Eligibility-aware ICU next-event prediction

**Private author-review repository candidate — computational acceptance passed; public release approval pending.**

Retrospective MIMIC-IV v3.1 study of a four-class next-event prediction problem using irregular ICU records. The primary model is a three-seed V4 event Transformer (V4_CONFIRM_C); eight comparator pipelines are retained. The observation interval is [0,12) hours, history is established through hour 12, and the prediction horizon is (12,36) hours. The four classes are no selected event, AKI, invasive ventilation and vasopressor initiation. No selected event is not equivalent to absence of all clinical deterioration. Eligibility adjustment excludes previously occurring selected endpoints after model inference; it is not a new trained classifier.

## Quick start: no clinical data or checkpoints

Python 3.11+ is required. The local Phase 6 checks used Python 3.13 with the package versions in `requirements-local-tested.txt`. Install in a virtual environment; on CPU use the appropriate PyTorch distribution for your platform.

```bash
python -m venv .venv
# Activate .venv for your OS before installation.
python -m pip install -r requirements-local-tested.txt
python scripts/verify_package.py
python -m pytest -q
jupyter notebook notebooks/01_evidence_and_synthetic_checks.ipynb
```

The first notebook independently checks the supplied synthetic grid, pooled vector shape and five history scenarios, and displays the nine-model predictions from the previously verified evidence. It does not run original trained checkpoints.

## Authorized inference

Read [artifact access](docs/ARTIFACT_ACCESS.md). Set `ICU_ARTIFACT_DIR` to an external local folder with original frozen artifacts; never add it to Git. Notebook 02 encodes the synthetic clinical measurements and restores V4. Notebook 03 runs all nine models from the same synthetic encoded input, with explicit SHA-256 verification of checkpoint files. The readiness paths run without artifacts and explicitly skip trained inference. The author-reported Phase 7D authorized CPU run passed all three notebooks, exact encoder reconstruction and all nine model probability checks (maximum error 1.5894571941954538e-07 at tolerance 1e-5). See `verification/phase7_authorized_acceptance_report.json` and its provenance note. The original successful Colab runs are preserved in `evidence/usability/` and `evidence/moment/`.

## Repository layout

| Path | Contents |
|---|---|
| `src/inference/` | Explicit-input clinical encoder, frozen artifact loader, V4 and comparator adapters, history adjustment |
| `phase4a/`, `src/models/`, `configs/` | Recovered architectures and selected configurations; exact checkpoint fingerprints |
| `sql/`, `render_sql.py` | Historical SQL templates; see documented dependencies and authorized-data restrictions |
| `src/training/`, `recovered_training_sources/` | Recovered training engines and source fragments; not a complete clean training pipeline |
| `src/evaluation/`, `src/statistics/`, `src/interpretability/` | Portable evaluation and explanation utilities |
| `recovered_evaluation_sources/` | Original evaluation and attribution scripts; private review material, not standalone commands |
| `notebooks/` | Four clean entrypoints with outputs removed |
| `evidence/` | Original M07 and U10 evidence packages plus selected manuscript aggregate data and figures |
| `tests/` | Synthetic and structural tests |

## Verification and limitations

The original U-series verified 20/20 checks: 117 validation stays/26,037 events for historical encoding, all 2,621 matched validation pooled feature vectors, all 2,735 original MOMENT TEST grids, all nine synthetic-input pipelines and a controlled CPU/T4 numerical parity test. M07 reproduced all nine individual MOMENT checkpoint TEST arrays and all three ensemble outputs within the original tolerance. These are scoped verification results, not fresh independent clinical validation. The historical TEST cohort was previously evaluated; no prospective or external validation is claimed.

The selected V4 matched TEST macro-AP was approximately 0.4613, versus 0.4310 for the original Transformer and 0.4265 for XGBoost. See `evidence/manuscript/02_final_aggregate_evidence/` for original aggregate metrics and contrasts. Synthetic predictions are separate from performance metrics; they have no observed ground truth. No clinical treatment recommendation or deployment claim is supported.

## Integration and release

This source tree preserves all 26 original GitHub files by blob hash (canonical replacements and retired aliases have exact copies under `provenance/github_base/`). The candidate is intended for a private review branch preserving existing Git history. See [current acceptance and release scope](docs/CURRENT_ACCEPTANCE_AND_LIMITATIONS.md), [reproduction](docs/REPRODUCTION.md) and [release review](docs/RELEASE_REVIEW.md). The older merge plan and phase-status files are historical provenance, not current instructions. Historical status documents remain intact for provenance; use the [Phase 7 acceptance report](docs/PHASE7_ACCEPTANCE.md) for updated verification scope.

No real patient rows, patient-level prediction arrays, fitted preprocessing tables or checkpoints are intentionally included. This candidate has not received final author disclosure or licensing approval. Automated and manual source screening does not establish authorization to publish. Keep it private until all authors/institution approve disclosure and licensing. Full raw BigQuery-to-retraining-to-results execution from this tree has not been certified.


## Final R01–R06 verification update

See [final scoped reproducibility acceptance](docs/FINAL_REPRODUCIBILITY_ACCEPTANCE.md) for the later full intermediate-sequence replay, clinical TEST target reconstruction, archived nine-model metric and independent bootstrap replay, interpretability aggregate reconciliation, and CPU-only Phase 8 acceptance. Earlier scope statements describe their dated verification stage. Full raw-to-model retraining and public disclosure are not certified.


## Researcher-editable input to prediction

[Notebook 04](notebooks/04_researcher_input_to_prediction.ipynb) accepts one stay as an editable event table or a compatible local CSV/JSON file plus three pre-landmark history states. The [synthetic input files](examples/custom_inputs/) contain the same independently constructed 22 events as U04C, not MIMIC-IV rows. With no artifacts, the notebook executes an actual random-weight V4 forward pass using invented preprocessing; the outputs are explicitly not clinical predictions. In authorized mode, point to external frozen artifacts and select V4 or any of the comparator groups (all groups cover nine models). The interface validates event/availability times, rejects extra columns and unknown mappings, uses frozen preprocessing in authorized mode, and returns four-class probabilities, eligibility status, masked probabilities and top eligible outcomes in memory. It neither downloads clinical artifacts nor writes patient-level outputs. See [artifact access](docs/ARTIFACT_ACCESS.md) and [input format](examples/custom_inputs/README.md).

Local acceptance of the added interface covers synthetic CSV/JSON ingestion, actual random-weight architecture execution, edited-input sensitivity, history adjustment, invalid inputs and the new notebook. The new custom-input wrapper has not yet been freshly verified using the authorized trained checkpoints; the original checkpoint adapters retain their separate Phase 7D acceptance. Full clinical retraining and public disclosure are not certified.
