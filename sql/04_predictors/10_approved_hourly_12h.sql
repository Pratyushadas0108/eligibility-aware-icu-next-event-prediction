-- Recovered successful CREATE_VIEW from 2026-09-16 18:52:49 UTC.
CREATE OR REPLACE VIEW
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_maxevent_hourly_approved_12h_v1`
AS
SELECT approved_hourly.*
FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.dense_model_export_multisnapshot_v2` AS approved_hourly
INNER JOIN `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_maxevent_selection_12h_v1` AS selected
ON approved_hourly.subject_id = selected.subject_id
AND approved_hourly.stay_id = selected.stay_id
AND approved_hourly.dataset_split = selected.dataset_split
AND approved_hourly.observation_cutoff_hours = selected.observation_cutoff_hours
WHERE approved_hourly.observation_cutoff_hours = 12;
