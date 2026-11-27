CREATE VIEW
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.dense_model_export_multisnapshot_v2`
AS
SELECT
  h.*,
  -- Independent targets.
  t.aki_label,
  t.ventilation_label,
  t.vasopressor_label,
  -- Independent target masks.
  t.aki_observed_mask,
  t.ventilation_observed_mask,
  t.vasopressor_observed_mask,
  -- Eligibility is retained for auditing, not prediction.
  t.aki_eligible,
  t.ventilation_eligible,
  t.vasopressor_eligible,
  -- AKI sensitivity-analysis target.
  t.aki_label_with_1h_buffer,
  t.aki_observed_mask_with_1h_buffer
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.temporal_dataset_hourly_multilabel_v2` AS h
JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1` AS t
ON h.stay_id = t.stay_id
AND h.observation_cutoff_hours = t.observation_cutoff_hours;
