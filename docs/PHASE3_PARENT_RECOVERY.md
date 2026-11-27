# Recovered parent SQL provenance (Phase 3)
All four parent scripts recovered from BigQuery job metadata on 2026-09-16. Portable source package prepared locally; the SQL bodies are not yet committed.
| Script | Historical status | Portable SHA-256 |
|---|---|---|
| sql/04_predictors/00_hourly_assembly.sql | Destination created; subsequent reporting error | d4bcfeba1d86a4a13b007305f5f29e047cb0db1c83a10229fc492ae45e1fdb99 |
| sql/02_outcomes/07a_final_masks.sql | Successful | a6bac6cfc482f72a352710d0101e7d2976dc242cb94dc21c0f4de104934085af |
| sql/04_predictors/04_irregular_events.sql | Successful | 76745ae8bf6dde7d54da9c2eba985e4fa089ea390176419d9b91b5a4ad8d77d1 |
| sql/06_validation/08_final_dataset_audit.sql | Successful | 864abb024e43175ee515211823f16e9891ed88b922a49e2ec8a0b2cff0a |

Only Step 6D reporting alias t.table_name is corrected to t.table_id; private research identifiers are parameterized. No patient rows or credentials in this source package. Clinical review sample produced by Step 8 must remain in the authorized environment.

The previously missing historical 12-hour selection and multicutoff irregular-event view have already been committed under sql/05_snapshots.

Remaining earlier dependencies to reconcile: hourly grid, vital signs, corrected laboratory events and hourly laboratory aggregation, hourly clinical support, original multilabel targets, AKI evidence, ventilation evidence and vasoactive evidence. Do not equate historical event extraction with the later corrected final model input contract. No authorized-data replay performed in this integration.
