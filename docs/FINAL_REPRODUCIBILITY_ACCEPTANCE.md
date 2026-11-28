# Final scoped reproducibility verification (2026-11-28)

The author-executed R01–R06 reduced verification plan passed 30/30 cross-stage checks. The final Phase 8 source archive (SHA-256 recorded in the R06B report) passed 205/205 manifest checks, 20/20 automated tests and all three notebooks in independent kernels, without clinical artifacts or GPU access. The integrated revision adds evidence and documentation; these historical counts refer to the tested base archive, not a fresh test of this revision.

## Evidence

- [Consolidated acceptance](../evidence/reproducibility/R06A_FINAL_REPRODUCIBILITY_ACCEPTANCE.json), [scorecard](../evidence/reproducibility/REPRODUCIBILITY_SCORECARD.csv), and [original evidence checksums](../evidence/reproducibility/SHA256SUMS.txt).
- [Isolated-source acceptance](../verification/R06B_final_repository_acceptance.json).
- Registry: 231 locked artifacts (195 historical fingerprints, 36 current fingerprints); underlying restricted registry not redistributed.
- TRAIN preprocessing refit: 4,717,581 events; exact intermediate staging-to-sequence replay: 30,000 stays, 96 partitions, 14 fields, 6,717,281 retained events, zero numerical error. No patient overlap across splits.
- Original target adjudication passed 15 synthetic boundary tests; clinical TEST reconstruction from frozen extracted outcome inputs passed all six fields for 4,500 stays, yielding 2,735 evaluable stays.
- Training evidence: 16 configuration files, 67 inspected histories, 45 archived selection checks, four imported modules, synthetic V4 engine execution across three seeds (toy model, not the actual clinical architecture).
- Archived clinical evaluation: 9/9 macro-AP matches, 8/8 ensemble reconstructions, 6/6 separate archive comparisons. Independent 5,000-draw class-stratified paired bootstrap produced eight positive individual (unadjusted) confidence intervals; it is not the original RNG/Holm replay.
- Interpretability: aggregate reconciliation, seven V4 component checks, ten numerical reference checks; 247 historically verified artifacts, not freshly regenerated or rehashed in full.

## CPU portability

R06B used Python 3.13.16 and an isolated `xgboost-cpu==3.4.1` installation because the installed CUDA-enabled distribution attempted CUDA despite CPU configuration. The version was unchanged. In a dedicated CPU virtual environment, replace the XGBoost requirement with the CPU-only distribution of the same supported version (do not install both distributions into the same environment). The exact R06B dependency versions are in its report. The earlier local-tested requirements remain historical and unchanged. R06B reused other installed dependencies; this was not a fresh dependency installation.

## Boundaries and release

Fresh raw BigQuery extraction, full upstream component assembly, clinical TRAIN/VALIDATION target adjudication, full clinical retraining (including actual V4/STraTS/MOMENT training), full checkpoint-to-archive lineage re-verification, exact historical bootstrap and Holm replay, fresh attribution generation and perturbation inference, and complete historical figure regeneration are not certified by these checks. Previously examined TEST data are not independent prospective validation. No clinical deployment or causal claim is supported. Keep this repository private pending author/institution disclosure and license approval. Restricted clinical records, checkpoints, patient-level predictions and fitted artifacts are not included in this update.
