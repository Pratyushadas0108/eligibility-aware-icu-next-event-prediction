-- GoogleSQL: aggregate split validation only, adapted from R247.
-- Replace {{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}} with the authorized research dataset.
-- This is not the original cohort-selection or split-creation query.
-- Returns aggregate counts; does not export patient identifiers.
WITH split_rows AS (
  SELECT subject_id, stay_id, dataset_split, split_seed, split_bucket,
    MOD(MOD(FARM_FINGERPRINT(CONCAT(split_seed, ':', CAST(subject_id AS STRING))), 10000) + 10000, 10000) AS recomputed_bucket
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.patient_splits_multisnapshot_v2`
),
by_patient AS (
  SELECT subject_id, COUNT(DISTINCT dataset_split) AS n_splits,
    COUNT(DISTINCT split_seed) AS n_seeds
  FROM split_rows
  GROUP BY subject_id
)
SELECT
  dataset_split,
  COUNT(*) AS row_count,
  COUNT(DISTINCT subject_id) AS patient_count,
  COUNT(DISTINCT stay_id) AS stay_count,
  COUNTIF(split_bucket != recomputed_bucket) AS bucket_mismatches,
  COUNTIF(
    (split_bucket < 7000 AND dataset_split != 'TRAIN')
    OR (split_bucket >= 7000 AND split_bucket < 8500 AND dataset_split != 'VALIDATION')
    OR (split_bucket >= 8500 AND dataset_split != 'TEST')
  ) AS assignment_mismatches,
  COUNTIF(split_seed IS NULL OR split_bucket IS NULL OR dataset_split IS NULL) AS missing_split_fields,
  (SELECT COUNTIF(n_splits > 1) FROM by_patient) AS patients_in_multiple_splits,
  (SELECT COUNTIF(n_seeds > 1) FROM by_patient) AS patients_with_multiple_seeds
FROM split_rows
GROUP BY dataset_split
ORDER BY dataset_split;
