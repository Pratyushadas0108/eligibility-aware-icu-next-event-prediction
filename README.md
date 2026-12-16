# Eligibility-aware ICU next-event prediction

Research software for predicting the earliest eligible complication from irregular ICU observations in MIMIC-IV v3.1. This repository supports the accompanying research manuscript in preparation for BMC Digital Health.

> **Release status:** public pre-release research repository. The original project software is MIT-licensed; final disclosure review and versioned release are pending. Research use only; not validated for clinical decision-making.

## Research overview

At the 12-hour ICU landmark, the model estimates probabilities for four mutually exclusive outcomes over the strict future horizon (12, 36) hours: no selected event, acute kidney injury (AKI), invasive mechanical ventilation, and vasopressor initiation. No selected event does not mean no clinical deterioration. The historical outcome adjudication and eligibility rules are implemented in the supplied SQL and Python sources. Post-hoc eligibility adjustment suppresses ineligible classes and is evaluated separately from unmasked predictions.

The proposed V4 Transformer combines five learned clinical embeddings and a continuous projection, projects the concatenation into a 256-dimensional event representation, and adds a separate relative-time representation before two pre-norm encoder layers. Effective-number class-balanced learning and three-seed probability averaging complete the model. Eight comparison pipelines use irregular tokens, sparse triplets, pooled features or regular-grid time-series representations.

## Selected study results

The retrospective, matched patient-disjoint TEST cohort contains 2,735 evaluable ICU stays. The following are archived, unmasked point estimates, not synthetic-demo performance or prospective validation.

| Pipeline | Macro-AP | Macro-AUROC |
|---|---:|---:|
| Proposed V4 Transformer | **0.4613** | **0.8210** |
| Original Transformer | 0.4310 | 0.7992 |
| XGBoost | 0.4265 | 0.7953 |
| STraTS-style supervised adaptation | 0.4225 | 0.7874 |
| Standard Transformer | 0.4170 | 0.7867 |
| Fine-tuned MOMENT | 0.4064 | 0.7738 |
| Pooled logistic regression | 0.3886 | 0.7597 |
| Random-initialized MOMENT | 0.3807 | 0.7500 |
| Frozen MOMENT | 0.3777 | 0.7456 |

Separate retrospective eligibility masking increased V4 Macro-AP to 0.5490 and eliminated 273 prior-event top-1 conflicts by construction. See the [aggregate evidence](evidence/manuscript/02_final_aggregate_evidence/) and [verification scope](docs/FINAL_REPRODUCIBILITY_ACCEPTANCE.md). The proposed V4 Transformer was frozen before its final TEST evaluation, with model selection and hyperparameter optimisation conducted using development data. Earlier model versions had previously been evaluated on this TEST cohort; the V4 evaluation is not an independent, previously unseen holdout. These comparisons are exploratory and specific to this outcome-enriched, retrospectively selected cohort.

## Quick start — no clinical data or trained weights

Use Python 3.13 and a virtual environment **outside** the repository. Follow [installation instructions](docs/INSTALLATION.md) for CPU dependencies and platform-specific setup. From the checkout root, after installing the dependencies:

```bash
python scripts/verify_package.py
python scripts/phase7_screen.py
python -m pytest -q
python scripts/run_synthetic_notebooks.py
```

The synthetic workflow needs no MIMIC-IV access, credentials, GPU, clinical data or trained model artifacts. It is a software check, not a clinical validation experiment.

## Choose a notebook

| Notebook | Purpose | Required artifacts |
|---|---|---|
| [01 — Evidence and synthetic checks](notebooks/01_evidence_and_synthetic_checks.ipynb) | Recompute synthetic representations and inspect archived predictions | None |
| [02 — Authorized V4 inference](notebooks/02_authorized_v4_inference.ipynb) | Check V4 predictions against frozen reference values | Authorized preprocessing and V4 checkpoints |
| [03 — Authorized nine-model comparison](notebooks/03_authorized_nine_model_comparison.ipynb) | Fixed synthetic-case parity for nine trained pipelines | All relevant authorized artifacts and external MOMENT package |
| [04 — Researcher input to prediction](notebooks/04_researcher_input_to_prediction.ipynb) | Edit inputs or supply one-stay CSV/JSON and obtain four-class probabilities and eligibility-adjusted output | None for synthetic mode; authorized artifacts for trained mode |

Notebook 04 defaults to an actual random-weight V4 forward pass with invented preprocessing and [22 artificial events](examples/custom_inputs/). These outputs are not clinical predictions. The original trained inference adapters passed authorized parity checks; the new custom-input wrapper passed artifact-free tests but has not separately undergone checkpoint-backed acceptance. Notebooks 02 and 03 skip trained execution explicitly when artifacts are absent.

Read the [input format](examples/custom_inputs/README.md), [authorized artifact guide](docs/ARTIFACT_ACCESS.md) and [reproduction paths](docs/REPRODUCTION.md). Never commit clinical inputs, fitted preprocessing, patient-level outputs or checkpoints.

## Repository map

| Location | Contents |
|---|---|
| `sql/`, `render_sql.py` | Historical SQL and portable template rendering |
| `src/preprocessing/`, `src/eligibility/` | TRAIN-fitted encoders, pooling and outcome adjudication |
| `phase4a/`, `src/models/`, `configs/` | Model definitions and frozen configuration fingerprints |
| `src/training/` | Recovered training engines |
| `src/inference/` | Inference adapters and researcher-input interface |
| `src/evaluation/`, `src/statistics/`, `src/interpretability/` | Evaluation, paired statistics and attribution utilities |
| `recovered_training_sources/`, `recovered_evaluation_sources/` | Preserved historical sources, not standalone end-to-end entrypoints |
| `notebooks/`, `examples/`, `tests/` | Executable examples and synthetic tests |
| `evidence/`, `verification/`, `provenance/` | Aggregate research evidence and dated verification/provenance records |

## Reproducibility and data access

The scoped verification records cover exact intermediate-sequence replay, TRAIN preprocessing, clinical TEST target reconstruction, archived nine-model metrics, an independent paired bootstrap, interpretability aggregate reconciliation and authorized inference parity. They do not certify fresh raw BigQuery extraction, full clinical retraining, exact original bootstrap/Holm replay or fresh regeneration of all interpretability results. See [final acceptance](docs/FINAL_REPRODUCIBILITY_ACCEPTANCE.md) and [current limitations](docs/CURRENT_ACCEPTANCE_AND_LIMITATIONS.md).

Access [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) through PhysioNet under the applicable credentialing and data-use requirements (DOI: 10.13026/kpb9-mt58). Restricted data, fitted artifacts and trained clinical weights are not redistributed here. Aggregate evidence and preserved historical sources remain subject to disclosure review.

## Citation, licensing and release

Use [CITATION.cff](CITATION.cff) to cite the software and record the exact Git commit used. A manuscript DOI and a versioned software release will be added only when confirmed. Original project-owned software is licensed under [MIT](LICENSE); existing third-party notices remain in [licenses/](licenses/). See the [licensing review](docs/LICENSE_REVIEW.md), [release checklist](docs/RELEASE_REVIEW.md), [privacy audit](docs/PUBLICATION_PRIVACY_AUDIT.md) and [planned release notes](CHANGELOG.md). No versioned release has yet been issued. The MIT license does not grant rights to MIMIC-IV data, restricted derivatives, or third-party materials.
