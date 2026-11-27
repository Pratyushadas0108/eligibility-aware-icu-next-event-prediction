DECLARE predictor_column_sql STRING;
SET predictor_column_sql = (
  SELECT STRING_AGG(FORMAT('approved.`%s`', column_name), ',\n  ' ORDER BY ordinal_position)
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
  WHERE table_name = 'model30k_maxevent_hourly_approved_12h_v1'
    AND data_type != 'DATETIME'
    AND column_name NOT IN (
      'subject_id', 'hadm_id', 'stay_id', 'dataset_split', 'observation_cutoff_hours', 'hour_index',
      'aki_label', 'ventilation_label', 'vasopressor_label',
      'aki_observed_mask', 'ventilation_observed_mask', 'vasopressor_observed_mask',
      'aki_eligible', 'ventilation_eligible', 'vasopressor_eligible',
      'aki_label_with_1h_buffer', 'aki_observed_mask_with_1h_buffer'
    )
);
ASSERT predictor_column_sql IS NOT NULL AS 'No predictor columns were identified.';
EXECUTE IMMEDIATE FORMAT('''
  CREATE OR REPLACE VIEW `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_maxevent_hourly_predictors_12h_v1` AS
  SELECT
    approved.subject_id, approved.hadm_id, approved.stay_id,
    approved.dataset_split, approved.observation_cutoff_hours, approved.hour_index,
    approved.hour_start, approved.hour_end, approved.icu_intime, approved.prediction_time,
    %s
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_maxevent_hourly_approved_12h_v1` AS approved
''', predictor_column_sql);
ASSERT (
  SELECT COUNT(*) = 254
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
  WHERE table_name = 'model30k_maxevent_hourly_predictors_12h_v1'
) AS 'Expected 10 metadata columns plus 244 predictors.';
ASSERT (
  SELECT COUNT(*) = 244
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
  WHERE table_name = 'model30k_maxevent_hourly_predictors_12h_v1'
    AND column_name NOT IN (
      'subject_id','hadm_id','stay_id','dataset_split','observation_cutoff_hours',
      'hour_index','hour_start','hour_end','icu_intime','prediction_time'
    )
) AS 'Model view does not contain exactly 244 predictors.';
ASSERT (
  SELECT COUNT(*) = 0
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
  WHERE table_name = 'model30k_maxevent_hourly_predictors_12h_v1'
    AND (
      REGEXP_CONTAINS(LOWER(column_name), r'(^|_)(label|outcome|target)($|_)')
      OR column_name IN ('aki_observed_mask','ventilation_observed_mask','vasopressor_observed_mask',
        'aki_eligible','ventilation_eligible','vasopressor_eligible')
    )
) AS 'A target, label, mask or eligibility field leaked into predictors.';
ASSERT (
  SELECT COUNT(*) = 360000
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_maxevent_hourly_predictors_12h_v1`
) AS 'Expected exactly 360,000 hourly rows.';
ASSERT (
  SELECT COUNT(*) = 0 FROM (
    SELECT stay_id, COUNT(*) AS rows_per_stay, COUNT(DISTINCT hour_index) AS hours_per_stay
    FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_maxevent_hourly_predictors_12h_v1`
    GROUP BY stay_id HAVING rows_per_stay != 12 OR hours_per_stay != 12
  )
) AS 'At least one stay has an invalid sequence.';
ASSERT (
  SELECT COUNT(*) = 0 FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_maxevent_hourly_predictors_12h_v1`
  WHERE hour_start >= prediction_time OR hour_end > prediction_time
) AS 'A predictor hour extends beyond prediction time.';
SELECT COUNT(*) AS total_columns,
  COUNTIF(column_name IN ('subject_id','hadm_id','stay_id','dataset_split','observation_cutoff_hours',
    'hour_index','hour_start','hour_end','icu_intime','prediction_time')) AS metadata_columns,
  COUNTIF(column_name NOT IN ('subject_id','hadm_id','stay_id','dataset_split','observation_cutoff_hours',
    'hour_index','hour_start','hour_end','icu_intime','prediction_time')) AS predictor_columns
FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
WHERE table_name = 'model30k_maxevent_hourly_predictors_12h_v1';
