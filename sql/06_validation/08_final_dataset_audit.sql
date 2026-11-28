-- ============================================================
-- STEP 8
-- FINAL DOCUMENTATION, REVIEW SAMPLES AND DATASET AUDIT
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();
DECLARE nonfinite_expression STRING;
DECLARE nonfinite_predictor_values INT64 DEFAULT 0;

-- ------------------------------------------------------------
-- 1. CHECK FINAL INPUT TABLES AND PROTECT OUTPUTS
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 4
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'temporal_dataset_hourly_multilabel_v2',
    'temporal_event_sequence_multilabel_v2',
    'multilabel_outcomes_multisnapshot_v2_1',
    'prediction_snapshots_multilabel_v2'
  )
) AS 'One or more final input tables are missing.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'feature_dictionary_multisnapshot_v2',
    'treatment_decisions_multisnapshot_v2',
    'clinical_review_sample_multisnapshot_v2',
    'multisnapshot_comparison_v2',
    'final_dataset_audit_multisnapshot_v2'
  )
) AS 'One or more Step 8 output tables already exist.';

-- ============================================================
-- 2. FEATURE DICTIONARY
-- ============================================================

CREATE TEMP TABLE feature_dictionary_ready AS
SELECT
  columns.ordinal_position,
  columns.column_name AS feature_name,
  columns.data_type,

  CASE
    WHEN columns.column_name IN (
      'subject_id',
      'hadm_id',
      'stay_id',
      'dataset_split',
      'observation_cutoff_hours',
      'hour_index',
      'hour_start',
      'hour_end',
      'icu_intime',
      'prediction_time'
    )
      THEN 'METADATA'

    WHEN columns.column_name IN (
      'admission_age',
      'gender',
      'admission_type',
      'first_careunit'
    )
      THEN 'DEMOGRAPHIC_OR_ADMISSION'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(vasopressor|vasoactive|norepinephrine|epinephrine|phenylephrine|vasopressin|dopamine|dobutamine|milrinone|inotrope|ventilat|oxygen|peep|tidal|plateau|minute_volume|high_flow|hfnc|niv|airway|tracheostomy)'
    )
      THEN 'TREATMENT_OR_SUPPORT'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(observed_this_hour|ever_observed_mask|measurement_count|valid_count|negative_count|interval_count)'
    )
      THEN 'OBSERVATION_PROCESS'

    WHEN STARTS_WITH(
      columns.column_name,
      'hours_since_last_'
    )
      THEN 'TIME_GAP'

    WHEN columns.column_name IN (
      'aki_present_before_prediction',
      'ventilation_present_before_prediction',
      'vasopressor_present_before_prediction'
    )
      THEN 'HISTORICAL_CLINICAL_STATE'

    ELSE 'BIOLOGICAL_MEASUREMENT'
  END AS feature_role,

  CASE
    WHEN columns.column_name IN (
      'subject_id',
      'hadm_id',
      'stay_id',
      'dataset_split',
      'observation_cutoff_hours',
      'hour_index',
      'hour_start',
      'hour_end',
      'icu_intime',
      'prediction_time'
    )
      THEN 'PIPELINE_METADATA'

    WHEN columns.column_name IN (
      'admission_age',
      'gender',
      'admission_type',
      'first_careunit'
    )
      THEN 'approved_cohort_multisnapshot_v2'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(heart_rate|sbp|dbp|mbp|resp_rate|temperature|spo2|bedside_glucose|vital_)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.vitalsign'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(albumin|aniongap|bicarbonate|bun|calcium|chloride|creatinine|chemistry_glucose|sodium|potassium)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.chemistry'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(hematocrit|hemoglobin|platelet|rbc|rdw|wbc)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.complete_blood_count'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(d_dimer|fibrinogen|inr|pt_mean|ptt)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.coagulation'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(arterial_|venous_|central_venous_|mixed_|other_bg_|lactate)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.bg'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(urine_)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.urine_output'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(gcs_)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.gcs'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(oxygen_|high_flow|niv_|airway)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.oxygen_delivery'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(ventilator_|peep|tidal_volume|plateau_pressure|minute_volume)'
    )
      THEN 'physionet-data.mimiciv_3_1_derived.ventilator_setting'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(norepinephrine|epinephrine|phenylephrine|vasopressin|dopamine|dobutamine|milrinone|vasoactive|vasopressor|inotrope)'
    )
      THEN 'validated derived vasoactive tables'

    WHEN ENDS_WITH(columns.column_name, '_time')
      OR ENDS_WITH(columns.column_name, '_start')
      THEN 'TIMESTAMP_AUDIT_METADATA'

    ELSE 'COMPOSITE_OR_DERIVED_SOURCE'
  END AS mimic_source,

  CASE
    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(heart_rate)'
    )
      THEN 'beats/min'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(sbp|dbp|mbp|blood_pressure|plateau_pressure)'
    )
      THEN 'mmHg_or_source_defined'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(temperature)'
    )
      THEN 'degrees_C'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(spo2|fio2)'
    )
      THEN 'percent'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(urine_output)'
    )
      THEN 'mL'

    WHEN STARTS_WITH(
      columns.column_name,
      'hours_since_last_'
    )
      THEN 'hours'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(peep)'
    )
      THEN 'cmH2O'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(tidal_volume)'
    )
      THEN 'mL'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(minute_volume|flow_rate|oxygen_flow)'
    )
      THEN 'L/min_or_source_defined'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(creatinine|bun|calcium|glucose)'
    )
      THEN 'mg/dL'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(sodium|potassium|chloride|bicarbonate|aniongap)'
    )
      THEN 'mEq/L_or_mmol/L'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(ph_)'
    )
      THEN 'unitless'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(po2|pco2|pf_ratio)'
    )
      THEN 'mmHg'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(lactate)'
    )
      THEN 'mmol/L'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(measurement_count|valid_count|negative_count|interval_count)'
    )
      THEN 'count'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(flag|mask|present_before_prediction|active_)'
    )
      THEN 'binary'

    ELSE 'source_defined_or_not_applicable'
  END AS unit,

  REPLACE(
    columns.column_name,
    '_',
    ' '
  ) AS clinical_definition,

  CASE
    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(heart_rate|sbp|dbp|mbp|resp_rate|temperature|spo2)'
    )
      THEN 'eICU vitalPeriodic or vitalAperiodic'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(albumin|aniongap|bicarbonate|bun|calcium|chloride|creatinine|glucose|sodium|potassium|hematocrit|hemoglobin|platelet|rbc|rdw|wbc|inr|ptt|fibrinogen|lactate)'
    )
      THEN 'eICU lab'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(gcs_)'
    )
      THEN 'eICU apacheApsVar or nurseCharting'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(urine_)'
    )
      THEN 'eICU intakeOutput'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(oxygen_|ventilator_|peep|tidal|plateau|minute_volume|airway)'
    )
      THEN 'eICU respiratoryCharting or respiratoryCare'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(norepinephrine|epinephrine|phenylephrine|vasopressin|dopamine|dobutamine|milrinone)'
    )
      THEN 'eICU infusionDrug'

    WHEN columns.column_name IN (
      'admission_age',
      'gender',
      'admission_type',
      'first_careunit'
    )
      THEN 'eICU patient or hospital metadata'

    ELSE 'Requires external mapping review'
  END AS likely_eicu_equivalent,

  CASE
    WHEN columns.column_name IN (
      'subject_id',
      'hadm_id',
      'stay_id',
      'dataset_split',
      'observation_cutoff_hours',
      'hour_index',
      'hour_start',
      'hour_end',
      'icu_intime',
      'prediction_time'
    )
      THEN FALSE

    WHEN columns.data_type IN (
      'DATETIME',
      'TIMESTAMP',
      'DATE',
      'TIME'
    )
      THEN FALSE

    WHEN ENDS_WITH(columns.column_name, '_time')
      OR ENDS_WITH(columns.column_name, '_start')
      THEN FALSE

    ELSE TRUE
  END AS include_in_dense_model,

  CASE
    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(heart_rate|sbp|dbp|mbp|resp_rate|temperature|spo2|creatinine|bun|sodium|potassium|bicarbonate|glucose|hemoglobin|hematocrit|wbc|platelet|lactate|urine_output|gcs_|peep|fio2|ventilator_rr|admission_age|gender)'
    )
      THEN TRUE
    ELSE FALSE
  END AS transportable_core_feature,

  CASE
    WHEN columns.column_name IN (
      'gender',
      'admission_type',
      'first_careunit',
      'oxygen_primary_device_last',
      'oxygen_secondary_device_last',
      'ventilator_mode_last',
      'hamilton_mode_last',
      'ventilator_type_last',
      'ventilation_status_last'
    )
      THEN 'TRAIN_VOCABULARY_ONE_HOT_WITH_UNKNOWN'

    WHEN STARTS_WITH(
      columns.column_name,
      'hours_since_last_'
    )
      THEN 'NEVER_OBSERVED_SENTINEL_PLUS_MASK_THEN_TRAIN_SCALING'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(observed_this_hour|ever_observed_mask|flag|present_before_prediction|active_)'
    )
      THEN 'KEEP_BINARY_UNSCALED'

    WHEN REGEXP_CONTAINS(
      columns.column_name,
      r'(norepinephrine|epinephrine|phenylephrine|vasopressin|dopamine|dobutamine|milrinone)_max_rate'
    )
      THEN 'STRUCTURAL_ZERO_THEN_TRAIN_SCALING'

    WHEN columns.column_name = 'urine_output_total_ml'
      THEN 'TRAIN_MEDIAN_PLUS_MASK_NO_FORWARD_FILL'

    WHEN columns.data_type IN ('FLOAT64', 'NUMERIC', 'BIGNUMERIC')
      THEN 'ONE_HOUR_FORWARD_FILL_THEN_TRAIN_MEDIAN_AND_SCALING'

    WHEN columns.data_type IN ('INT64', 'INTEGER')
      THEN 'KEEP_OR_TRAIN_SCALE_AFTER_VARIANCE_AUDIT'

    ELSE 'EXCLUDE_OR_REVIEW'
  END AS preprocessing_rule

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
  AS columns

WHERE columns.table_name =
  'temporal_dataset_hourly_multilabel_v2';

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.feature_dictionary_multisnapshot_v2`
AS
SELECT *
FROM feature_dictionary_ready
ORDER BY ordinal_position;

-- ============================================================
-- 3. TREATMENT DECISIONS
-- ============================================================

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.treatment_decisions_multisnapshot_v2`
AS
SELECT *
FROM UNNEST([
  STRUCT(
    'Vasopressors' AS treatment_group,
    'INCLUDED' AS decision,
    'Previously validated drug list, exact item matching and positive-rate intervals'
      AS reason
  ),
  STRUCT(
    'Oxygen therapy',
    'INCLUDED',
    'Previously validated oxygen-delivery source'
  ),
  STRUCT(
    'Ventilator settings',
    'INCLUDED',
    'Previously validated ventilator-setting source'
  ),
  STRUCT(
    'Antibiotics',
    'DEFERRED',
    'Requires approved drug list, routes and timing definition'
  ),
  STRUCT(
    'IV fluids',
    'DEFERRED',
    'Requires approved crystalloid, colloid and bolus definitions'
  ),
  STRUCT(
    'Sedatives',
    'DEFERRED',
    'Requires approved drug, route and infusion definitions'
  )
]);

-- ============================================================
-- 4. STRATIFIED CLINICAL REVIEW SAMPLE
-- ============================================================

CREATE TEMP TABLE review_candidates AS

SELECT
  'AKI' AS review_outcome,
  subject_id,
  hadm_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  prediction_time,
  horizon_end,
  aki_label AS outcome_label,
  CAST(aki_eligible AS INT64) AS outcome_eligible,
  aki_observed_mask AS outcome_observed_mask,

  CASE
    WHEN aki_label = 1 THEN 'POSITIVE'
    WHEN aki_eligible IS FALSE THEN 'INELIGIBLE_ALREADY_PRESENT'
    WHEN aki_observed_mask = 1 THEN 'OBSERVED_NEGATIVE'
    ELSE 'UNOBSERVED_OR_CENSORED'
  END AS review_case_type,

  aki_onset_time AS onset_time,
  time_from_prediction_to_aki AS time_to_onset_hours,
  CAST(aki_onset_stage AS INT64) AS outcome_stage,
  aki_definition_basis AS definition_detail,
  aki_mask_reason AS mask_reason

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`

UNION ALL

SELECT
  'INVASIVE_VENTILATION',
  subject_id,
  hadm_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  prediction_time,
  horizon_end,
  ventilation_label,
  CAST(ventilation_eligible AS INT64),
  ventilation_observed_mask,

  CASE
    WHEN ventilation_label = 1 THEN 'POSITIVE'
    WHEN ventilation_eligible IS FALSE
      THEN 'INELIGIBLE_ALREADY_PRESENT'
    WHEN ventilation_observed_mask = 1
      THEN 'OBSERVED_NEGATIVE'
    ELSE 'UNOBSERVED_OR_CENSORED'
  END,

  ventilation_onset_time,
  time_from_prediction_to_ventilation,
  CAST(NULL AS INT64),
  IF(
    ventilation_label = 1,
    'NEW_INVASIVE_VENTILATION',
    NULL
  ),
  ventilation_mask_reason

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`

UNION ALL

SELECT
  'VASOPRESSOR',
  subject_id,
  hadm_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  prediction_time,
  horizon_end,
  vasopressor_label,
  CAST(vasopressor_eligible AS INT64),
  vasopressor_observed_mask,

  CASE
    WHEN vasopressor_label = 1 THEN 'POSITIVE'
    WHEN vasopressor_eligible IS FALSE
      THEN 'INELIGIBLE_ALREADY_PRESENT'
    WHEN vasopressor_observed_mask = 1
      THEN 'OBSERVED_NEGATIVE'
    ELSE 'UNOBSERVED_OR_CENSORED'
  END,

  vasopressor_onset_time,
  time_from_prediction_to_vasopressor,
  CAST(NULL AS INT64),
  vasopressor_onset_drug,
  vasopressor_mask_reason

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`;

CREATE TEMP TABLE review_ranked AS
SELECT
  *,

  ROW_NUMBER() OVER (
    PARTITION BY
      review_outcome,
      observation_cutoff_hours,
      dataset_split,
      review_case_type

    ORDER BY FARM_FINGERPRINT(
      CONCAT(
        'clinical_review_v2:',
        review_outcome,
        ':',
        CAST(stay_id AS STRING),
        ':',
        CAST(observation_cutoff_hours AS STRING)
      )
    )
  ) AS sample_rank

FROM review_candidates;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.clinical_review_sample_multisnapshot_v2`
AS
SELECT *
FROM review_ranked
WHERE sample_rank <= 5;

-- ============================================================
-- 5. CUTOFF COMPARISON
-- ============================================================

CREATE TEMP TABLE comparison_ready AS
SELECT
  outcomes.observation_cutoff_hours AS cutoff,
  COUNT(*) AS total_snapshots,
  COUNT(DISTINCT outcomes.subject_id) AS total_patients,

  COUNTIF(outcomes.aki_eligible)
    AS aki_eligible,
  COUNTIF(outcomes.ventilation_eligible)
    AS ventilation_eligible,
  COUNTIF(outcomes.vasopressor_eligible)
    AS vasopressor_eligible,

  SUM(outcomes.aki_label) AS aki_positive,
  SUM(outcomes.ventilation_label)
    AS ventilation_positive,
  SUM(outcomes.vasopressor_label)
    AS vasopressor_positive,

  SAFE_DIVIDE(
    SUM(outcomes.aki_label),
    SUM(outcomes.aki_observed_mask)
  ) AS aki_prevalence_among_observed,

  SAFE_DIVIDE(
    SUM(outcomes.ventilation_label),
    SUM(outcomes.ventilation_observed_mask)
  ) AS ventilation_prevalence_among_observed,

  SAFE_DIVIDE(
    SUM(outcomes.vasopressor_label),
    SUM(outcomes.vasopressor_observed_mask)
  ) AS vasopressor_prevalence_among_observed,

  COUNTIF(outcomes.administrative_complete_followup)
    AS complete_followup,

  SUM(outcomes.no_selected_event_label)
    AS fully_observed_no_selected_event,

  (
    SELECT COUNTIF(include_in_dense_model)
    FROM feature_dictionary_ready
  ) AS raw_dense_predictor_count

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`
  AS outcomes

GROUP BY outcomes.observation_cutoff_hours;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multisnapshot_comparison_v2`
AS
SELECT *
FROM comparison_ready
ORDER BY cutoff;

-- ============================================================
-- 6. NON-FINITE RAW PREDICTOR AUDIT
-- ============================================================

SET nonfinite_expression = (
  SELECT STRING_AGG(
    FORMAT(
      """
      COUNTIF(
        IS_NAN(`%s`)
        OR IS_INF(`%s`)
      )
      """,
      dictionary.feature_name,
      dictionary.feature_name
    ),
    ' + '
    ORDER BY dictionary.ordinal_position
  )

  FROM feature_dictionary_ready AS dictionary

  WHERE dictionary.include_in_dense_model IS TRUE
    AND dictionary.data_type = 'FLOAT64'
);

IF nonfinite_expression IS NOT NULL THEN
  EXECUTE IMMEDIATE FORMAT(
    """
    SELECT %s
    FROM
      `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.temporal_dataset_hourly_multilabel_v2`
    """,
    nonfinite_expression
  )
  INTO nonfinite_predictor_values;
END IF;

-- ============================================================
-- 7. FINAL AUDIT TABLE
-- ============================================================

CREATE TEMP TABLE final_audit_ready (
  check_name STRING,
  result_value INT64,
  expected_value INT64,
  status STRING
);

INSERT INTO final_audit_ready
SELECT
  'TOTAL_SNAPSHOT_ROWS',
  COUNT(*),
  180525,
  IF(COUNT(*) = 180525, 'PASS', 'FAIL')
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`;

INSERT INTO final_audit_ready
SELECT
  'TOTAL_HOURLY_ROWS',
  COUNT(*),
  2694786,
  IF(COUNT(*) = 2694786, 'PASS', 'FAIL')
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.temporal_dataset_hourly_multilabel_v2`;

INSERT INTO final_audit_ready
SELECT
  'DUPLICATE_HOURLY_ROWS',
  COALESCE(SUM(rows_per_key - 1), 0),
  0,
  IF(
    COALESCE(SUM(rows_per_key - 1), 0) = 0,
    'PASS',
    'FAIL'
  )
FROM (
  SELECT
    stay_id,
    observation_cutoff_hours,
    hour_index,
    COUNT(*) AS rows_per_key
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.temporal_dataset_hourly_multilabel_v2`
  GROUP BY
    stay_id,
    observation_cutoff_hours,
    hour_index
  HAVING COUNT(*) > 1
);

INSERT INTO final_audit_ready
SELECT
  'FUTURE_IRREGULAR_EVENTS',
  COUNTIF(event_time >= prediction_time),
  0,
  IF(
    COUNTIF(event_time >= prediction_time) = 0,
    'PASS',
    'FAIL'
  )
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.temporal_event_sequence_multilabel_v2`;

INSERT INTO final_audit_ready
SELECT
  'POSITIVE_BUT_UNOBSERVED_LABELS',

  COUNTIF(
    (aki_label = 1 AND aki_observed_mask != 1)
    OR (
      ventilation_label = 1
      AND ventilation_observed_mask != 1
    )
    OR (
      vasopressor_label = 1
      AND vasopressor_observed_mask != 1
    )
  ),

  0,

  IF(
    COUNTIF(
      (aki_label = 1 AND aki_observed_mask != 1)
      OR (
        ventilation_label = 1
        AND ventilation_observed_mask != 1
      )
      OR (
        vasopressor_label = 1
        AND vasopressor_observed_mask != 1
      )
    ) = 0,
    'PASS',
    'FAIL'
  )

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`;

INSERT INTO final_audit_ready
SELECT
  'POSITIVE_BUT_INELIGIBLE_LABELS',

  COUNTIF(
    (aki_label = 1 AND aki_eligible IS FALSE)
    OR (
      ventilation_label = 1
      AND ventilation_eligible IS FALSE
    )
    OR (
      vasopressor_label = 1
      AND vasopressor_eligible IS FALSE
    )
  ),

  0,

  IF(
    COUNTIF(
      (aki_label = 1 AND aki_eligible IS FALSE)
      OR (
        ventilation_label = 1
        AND ventilation_eligible IS FALSE
      )
      OR (
        vasopressor_label = 1
        AND vasopressor_eligible IS FALSE
      )
    ) = 0,
    'PASS',
    'FAIL'
  )

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`;

INSERT INTO final_audit_ready
SELECT
  'PATIENTS_CROSSING_SPLITS',
  COUNT(*),
  0,
  IF(COUNT(*) = 0, 'PASS', 'FAIL')
FROM (
  SELECT subject_id
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`
  GROUP BY subject_id
  HAVING COUNT(DISTINCT dataset_split) > 1
);

INSERT INTO final_audit_ready
VALUES (
  'RAW_NONFINITE_PREDICTOR_VALUES',
  nonfinite_predictor_values,
  0,
  IF(
    nonfinite_predictor_values = 0,
    'PASS',
    'FAIL'
  )
);

INSERT INTO final_audit_ready
SELECT
  'FULLY_OBSERVED_NO_EVENT_SNAPSHOT_ROWS',
  SUM(no_selected_event_label),
  NULL,
  'INFORMATION'
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.final_dataset_audit_multisnapshot_v2`
AS
SELECT *
FROM final_audit_ready;

ASSERT (
  SELECT COUNTIF(status = 'FAIL') = 0
  FROM final_audit_ready
) AS 'At least one critical final dataset audit failed.';

-- ============================================================
-- 8. REPORTS
-- ============================================================

SELECT
  check_name,
  result_value,
  expected_value,
  status
FROM final_audit_ready
ORDER BY check_name;

SELECT *
FROM comparison_ready
ORDER BY cutoff;

SELECT
  review_outcome,
  observation_cutoff_hours,
  dataset_split,
  review_case_type,
  COUNT(*) AS sampled_cases
FROM review_ranked
WHERE sample_rank <= 5
GROUP BY
  review_outcome,
  observation_cutoff_hours,
  dataset_split,
  review_case_type
ORDER BY
  review_outcome,
  observation_cutoff_hours,
  dataset_split,
  review_case_type;

SELECT
  COUNT(*) AS dictionary_rows,
  COUNTIF(include_in_dense_model)
    AS raw_dense_predictors,
  COUNTIF(transportable_core_feature)
    AS transportable_core_features
FROM feature_dictionary_ready;

SELECT
  'STEP 8 COMPLETED: BIGQUERY DATASET CONSTRUCTION FINISHED'
    AS status,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(),
    started_at,
    SECOND
  ) AS elapsed_seconds;
