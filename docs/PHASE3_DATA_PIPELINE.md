# Phase 3: data pipeline reconciliation

Status: partial. Do not execute historical SQL candidates as a production pipeline.

## Verified target source
The recovered TEST reconstruction manifest identifies the target-only builder by SHA-256 `2399fd641ae9691add793a77e8c57e756266dcac28a0b07ca8c3566f9ddae78b`. The recovered development target contract references the same builder. Its executable logic excludes time zero and times at or beyond 24 hours, despite an inconsistent historical docstring. The strict-future interval is (0,24) hours relative to the 12-hour landmark. Target-only adjudication does not export retrospective eligibility as a prediction mask.

The archived aggregate adjudication table reports valid TRAIN/VALIDATION/SECONDARY_TEST counts of 12,785/2,621/2,735. Historical reconstruction summaries also report an earlier TRAIN reconstruction with 10 validity disagreements; that intermediate run is not interchangeable with the final contract.

Archived preprocessing reports record zero mismatches across nine fields for 5,722,514 development events and 1,007,113 test events; a separate sequence verification reports zero mismatches across 15 fields for 1,006,154 retained test events. These are archived verification reports, not new executions in this repository.

## Remaining prerequisites
- Identify exact original cohort selection and patient-disjoint split producer.
- Resolve SQL producer dependencies and endpoint source definitions; parameterize project references without changing semantics.
- Reconcile complete train-only scaler, vocabulary and sequence construction drivers.
- Confirm final target archive lineage and split parity locally on authorized data.
- Run BigQuery dry runs and authorized end-to-end parity checks before claiming full reproduction.
- Review licenses and disclosure before publication.

No real patient data, predictions, checkpoints or private project identifiers are included here. No SQL, training or inference was executed for this repository update.
