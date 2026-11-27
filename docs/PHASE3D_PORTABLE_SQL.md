# Portable cohort SQL preparation

Two original source scripts have been parameterized locally, with byte-for-byte reverse substitution verified.

| Template | Original SHA-256 | Template SHA-256 |
|---|---|---|
| 01_cohort_and_splits.sql | 4d0e88aefdc6f8eca74995d7bd823ea64e22cd0a9eae25f44642c20780e198be | 99f743dd051dab6b4d57f9c54b2b92c4edfea3d8e6b7bf6e0399af5023d80649 |
| 02_outcome_enriched_sampling.sql | 2faec24c40241cc0c190dae56976ca441134bbcb868cb8a211e9965cc895e416 | 384bc669411a6e5630943e0852b9961af63f6c13f3ed5526bd9b3e5d44fd44d6 |

The local templates replace private project and dataset names with RESEARCH_PROJECT and RESEARCH_DATASET placeholders. The original source tables, declarations, assertions, seed, sampling and boundary logic are unchanged. Local renderer tests and archive integrity passed. The actual SQL templates have been packaged locally; this documentation is not a claim that they are committed.

Partial dependency order:
1. Cohort, splits and prediction snapshots.
2. Clinical evidence and original/corrected multilabel endpoint tables.
3. Dense export, approved hourly predictor view and final dataset audit.
4. Outcome-enriched 30,000-stay selection and views.
5. Final strict-future targets, irregular-event extraction and encoding.

Recovered standalone SQL archives contain candidate endpoint parent scripts, but exact producers for dense_model_export_multisnapshot_v2, model30k_maxevent_hourly_predictors_12h_v1 and final_dataset_audit_multisnapshot_v2 were not located by the static CREATE TABLE/VIEW search. Do not assume they are absent from notebook sources or historical job logs.

Status: partial. No BigQuery dry run or authorized-data parity performed. Full dependency reconciliation and review remain required.
