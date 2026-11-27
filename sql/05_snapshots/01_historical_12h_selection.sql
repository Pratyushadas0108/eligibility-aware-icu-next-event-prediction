-- Historical 12-hour selection; recovered successful child CREATE TABLE job, 2026-09-16.
-- Run only in a fresh authorized research dataset.
CREATE OR REPLACE TABLE `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_maxevent_selection_12h_v1`
CLUSTER BY dataset_split, stay_id AS
WITH candidates AS (
  SELECT subject_id, stay_id, dataset_split, observation_cutoff_hours,
    GREATEST(aki_label, ventilation_label, vasopressor_label) AS any_event_label,
    CASE WHEN GREATEST(aki_label, ventilation_label, vasopressor_label) = 1
      THEN 1 ELSE 2 END AS sampling_priority,
    FARM_FINGERPRINT(CONCAT(CAST(subject_id AS STRING), ':',
      CAST(stay_id AS STRING), ':12:MAXEVENT30K_V1')) AS sampling_hash
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`
  WHERE observation_cutoff_hours = 12
), ranked AS (
  SELECT *, ROW_NUMBER() OVER (
    PARTITION BY dataset_split
    ORDER BY sampling_priority, sampling_hash, stay_id
  ) AS split_rank
  FROM candidates
)
SELECT subject_id, stay_id, dataset_split, observation_cutoff_hours,
  any_event_label, sampling_priority, sampling_hash, split_rank,
  CURRENT_TIMESTAMP() AS selection_created_at
FROM ranked
WHERE (dataset_split = 'TRAIN' AND split_rank <= 21000)
   OR (dataset_split = 'VALIDATION' AND split_rank <= 4500)
   OR (dataset_split = 'TEST' AND split_rank <= 4500);
