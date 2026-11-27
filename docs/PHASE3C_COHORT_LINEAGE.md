# Phase 3C: recovered cohort SQL lineage

Three original SQL candidates were recovered from R246_remaining_methods and their SHA-256 hashes matched the discovery output. Static source inspection confirms the following rules; no BigQuery execution or final roster parity test has been performed.

- Cohort/splits/snapshot producer: `Q4_candidate_job_EGOqfhruRRFbk9KUNFVc8L9IRy2d.sql`, SHA-256 `4d0e88aefdc6f8eca74995d7bd823ea64e22cd0a9eae25f44642c20780e198be`.
- First ICU stay per patient selected by ICU intime then stay_id before screening. Adult age >=18, valid linked records and timing, alive and still in ICU and hospital at hour 12.
- Split seed `mimic_multisnapshot_v2_seed_2026`; bucket = MOD(MOD(FARM_FINGERPRINT(CONCAT(split_seed, ':', CAST(subject_id AS STRING))),10000)+10000,10000). TRAIN <7000; VALIDATION 7000–8499; TEST >=8500.
- Snapshots at 12, 15, 18 hours, horizon 24 hours. Later snapshot eligibility requires continued ICU/hospital presence and survival. Administrative follow-up metadata is not a predictor or proof of outcome surveillance.
- Sampling candidate `Q4_candidate_job_vWg7mveDQlY8YlzF16CkMb_lcJi2.sql`, SHA-256 `2faec24c40241cc0c190dae56976ca441134bbcb868cb8a211e9965cc895e416`, preferred for static review. The alternate `Q4_candidate_job_mUDrQG-jKZMJ8Cs4nnGgC6eVQ_lB.sql`, SHA-256 `6454afb6e4185ef507c30f032ce0f530e0f7c818ae34f8883117732f696ace86`, differs only in placement of DECLARE approved_column_list; the preferred script declares it at the beginning.
- Sampling retains every available stay with any positive selected endpoint (COALESCE missing labels to zero for sampling), fills remaining quotas by signed FARM_FINGERPRINT of `MIMIC_MODEL30K_V1|` + cutoff + `|` + split + `|` + stay_id, ordering by hash and stay_id. Quotas 21000/4500/4500 per cutoff. Outcome-enriched, not a random population sample.
- Sampling depends on multilabel_outcomes_multisnapshot_v2_1, dense_model_export_multisnapshot_v2, model30k_maxevent_hourly_predictors_12h_v1 and final_dataset_audit_multisnapshot_v2. Original scripts produce selection, target view, historical hourly view and audit. The earlier snapshot script's displayed half-open outcome window is historical metadata; final strict-future next-event target adjudication is separately defined.

Original producer identity and seed recovered. Actual successful job provenance, intermediate SQL dependencies, encoding chain and authorized-data parity remain outstanding. No raw query logs, patient data or private project identifiers are included in this document. Do not claim full end-to-end reproducibility yet.
