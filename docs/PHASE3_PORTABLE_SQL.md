# Portable cohort SQL — source integration candidate

The two templates preserve original SQL bytes apart from reversible replacement of the private research project and dataset identifiers. Original PhysioNet MIMIC-IV v3.1 table references are retained; authorized access is required. No clinical data is included. The selected sampling version moves its declaration to the beginning, as recorded in the original recovery evidence.

Render locally: `python render_sql.py your-project your_dataset ./rendered` (new output directory; never run rendered SQL blindly). The renderer does not connect to BigQuery. Use a fresh authorized dataset and review the scripts before execution. Do not commit rendered files containing private project identifiers.

Execution dependency order (partial):
1. `sql/01_cohort/01_cohort_and_splits.sql`: cohort, split and snapshots.
2. Original clinical evidence and endpoint builders, including the corrected multilabel outcomes. Parent scripts exist among earlier recovery candidates; successful execution lineage and complete dependencies are not yet certified.
3. Original dense export, approved hourly view and final dataset audit. Exact producers not found in the recovered standalone SQL archives. These are mandatory dependencies of step 4.
4. `sql/01_cohort/02_outcome_enriched_sampling.sql`: selection, historical hourly and target views, and audit.
5. Final strict-future target adjudication, irregular event extraction and encoding; exact full driver chain and authorized-data parity are outstanding.

The initial historical snapshot script prints a half-open outcome interval. The final next-event target uses the strict open horizon; the target adjudication module remains separate. Do not alter historical source semantics to reconcile these labels.

No BigQuery dry run, execution or real-data verification performed. The two SQL templates are not a complete pipeline. See SQL_PROVENANCE.json for source and template hashes.
