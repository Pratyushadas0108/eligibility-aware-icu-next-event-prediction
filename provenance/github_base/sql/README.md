# SQL execution order and remaining source gates

Status: recovered cohort and sampling producers and both previously missing predictor views are now committed. This is a partial, source-level integration, not an end-to-end reproduction certificate.

Use a fresh authorized dataset. Run the local renderer with a valid project and dataset. Do not run files alphabetically or against the original research dataset; historical views use CREATE OR REPLACE. Never publish rendered private identifiers.

| Order | Component | Repository / prerequisite |
|---|---|---|
| 1 | First ICU cohort, deterministic splits, snapshots | sql/01_cohort/01_cohort_and_splits.sql |
| 2 | Patient split verification (read-only) | sql/06_validation/patient_split_audit.sql |
| 3 | Clinical evidence, historical hourly feature table and final multilabel targets | Original upstream producers must be reconciled; temporal_dataset_hourly_multilabel_v2, multilabel_outcomes_multisnapshot_v2_1 |
| 4 | Step 8 final dataset audit | final_dataset_audit_multisnapshot_v2; producer located in R246 job archive, SHA-256 306e41ed25295e449252b68665e0ae67824ab73f95b0c7cf843c2aaecb770baa; source body not in current recovery package |
| 5 | Dense export view | sql/04_predictors/01_dense_export.sql |
| 6 | Original single-cutoff 30k selection | model30k_maxevent_selection_12h_v1; original producer not yet verified |
| 7 | Approved 12-hour view | sql/04_predictors/02_hourly_approved_12h.sql |
| 8 | Historical predictor schema | sql/04_predictors/03_hourly_predictors_12h.sql |
| 9 | Multicutoff sampling, target and predictor views | sql/05_snapshots/02_outcome_enriched_sampling.sql |
| 10 | Final irregular event extraction, strict-future target construction and encoding | Complete driver and original manifests still to reconcile; src/eligibility and src/preprocessing provide recovered components |

## Source lineage and checks

Original successful BigQuery job history recovered both previously missing view producers on 2026-09-16. The historical multicutoff sampling job on 2026-09-18 uses the approved 254-column schema. The historical checks expect 244 predictors, 10 metadata columns, 360000 12h hourly rows and 1350000 multicutoff hourly rows. These are not final V4 feature counts. Historical pre-landmark history fields must not be silently conflated with the final irregular-event features-only input contract.

The committed cohort and sampling scripts are reformatted transcriptions of the previously recovered portable originals. Source hashes are recorded in the script headers and PHASE3C_COHORT_LINEAGE.md. Do not equate Git blob hashes with the byte-preserving portable template hashes documented in PHASE3D_PORTABLE_SQL.md.

Current archive inspection located a corrected multilabel parent SQL candidate and a successful hourly child CREATE TABLE referencing temporary data, but the recovered full hourly parent is explicitly marked FAILED. Do not run that failed script as the authoritative producer. The final dataset audit source was identified by user-side filename and hash, but the full SQL body is not available in the current archives. Do not manufacture replacements.

No SQL executed in this integration. Authorized-data parity, upstream lineage, schema order and clinical leakage checks remain release gates. In particular, the 18141 final evaluable stays must be validated against the original cohort membership and targets, not counts alone. Earlier phase documents retain historical status; this file supersedes their claims that the dense export and approved hourly view creators were missing.
