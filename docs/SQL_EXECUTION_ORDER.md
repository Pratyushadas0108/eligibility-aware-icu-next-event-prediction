# Historical SQL execution order
Use an empty, authorized US-region research dataset; review costs before running. Render placeholders with `render_sql.py`. Do not execute against the original production research tables. Each script is a separate BigQuery multi-statement job. The following order follows the tracked dependencies (not a claim of executed replay).

1. `sql/01_cohort/01_cohort_and_splits.sql`
2. `sql/02_outcomes/05a_clinical_evidence.sql`
3. `sql/02_outcomes/05b_original_multilabel_targets.sql`
4. `sql/04_predictors/06a_hourly_grid_and_vitals.sql`
5. `sql/04_predictors/06b_laboratory_extraction.sql`
6. `sql/04_predictors/06b_laboratory_correction.sql`
7. `sql/04_predictors/06c_hourly_clinical_support.sql`
8. `sql/04_predictors/00_hourly_assembly.sql`
9. `sql/02_outcomes/07a_final_masks.sql`
10. `sql/04_predictors/04_irregular_events.sql`
11. `sql/06_validation/08_final_dataset_audit.sql`
12. `sql/04_predictors/01_dense_export.sql`
13. `sql/05_snapshots/01_historical_12h_selection.sql`
14. `sql/04_predictors/02_hourly_approved_12h.sql`
15. `sql/04_predictors/03_hourly_predictors_12h.sql`
16. `sql/05_snapshots/02_outcome_enriched_sampling.sql`
17. `sql/05_snapshots/03_multicutoff_irregular_events.sql`

Historical SQL is not the corrected final model contract: subsequent target-only adjudication, source extraction/encoding, frozen vocabularies and TRAIN-only scaling must be applied separately. Historical Step 6A uses charttime, not verified storetime. Step 8 creates a restricted clinical review sample; never export its rows into the repository. Authorized-data replay and final lineage parity remain pending. All 17 canonical script paths are present. `sql/06_validation/patient_split_audit.sql` is an optional read-only audit after step 1. Earlier SQL aliases 09/10/11 and the reformatted cohort/sampling variants are preserved under `provenance/github_base/` as non-executable `.sql.txt` files. The original successful portable cohort/sampling templates are the canonical versions.
