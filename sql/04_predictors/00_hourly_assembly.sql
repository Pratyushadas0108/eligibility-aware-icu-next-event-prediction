-- ============================================================
-- STEP 6D
-- ASSEMBLE RAW HOURLY TEMPORAL DATASET
--
-- Creates:
--   temporal_dataset_hourly_multilabel_v2
--
-- Includes:
--   static predictors
--   historical state at prediction time
--   vital signs
--   corrected laboratory measurements
--   urine, GCS, oxygen and ventilator features
--   ventilation and vasoactive treatment features
--   hourly observation masks
--   time since last observation
--
-- Does not include:
--   outcome labels
--   target observation masks
--   eligibility variables
--   outcome-onset timestamps
--   discharge or mortality information
--
-- No learned preprocessing is performed here.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();

-- ------------------------------------------------------------
-- 1. CHECK REQUIRED INPUTS AND PROTECT DESTINATION
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 6
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'approved_cohort_multisnapshot_v2',
    'multilabel_outcomes_multisnapshot_v2',
    'hourly_grid_multilabel_v2',
    'hourly_vitals_multilabel_v2',
    'hourly_laboratory_multilabel_v2_1',
    'hourly_clinical_support_multilabel_v2'
  )
) AS 'One or more required Step 6 input tables are missing.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name = 'temporal_dataset_hourly_multilabel_v2'
) AS 'Destination already exists. Nothing was overwritten.';

-- ------------------------------------------------------------
-- 2. LABORATORY GROUP OBSERVATION TIMES
--
-- Measurements were already restricted to:
--   icu_intime <= event_time < latest prediction_time
--
-- These group-level times support irregular-observation gaps.
-- ------------------------------------------------------------

CREATE TEMP TABLE laboratory_group_hourly AS
SELECT
  stay_id,
  hour_index,

  MAX(IF(
    feature_group = 'chemistry',
    event_time,
    NULL
  )) AS chemistry_observation_time,

  MAX(IF(
    feature_group = 'cbc',
    event_time,
    NULL
  )) AS cbc_observation_time,

  MAX(IF(
    feature_group = 'coagulation',
    event_time,
    NULL
  )) AS coagulation_observation_time,

  MAX(IF(
    feature_group = 'arterial_bg',
    event_time,
    NULL
  )) AS arterial_bg_observation_time,

  MAX(IF(
    ENDS_WITH(feature_name, '_lactate'),
    event_time,
    NULL
  )) AS lactate_observation_time,

  COUNTIF(feature_group = 'chemistry')
    AS chemistry_measurement_count_group,

  COUNTIF(feature_group = 'cbc')
    AS cbc_measurement_count_group,

  COUNTIF(feature_group = 'coagulation')
    AS coagulation_measurement_count_group,

  COUNTIF(feature_group = 'arterial_bg')
    AS arterial_bg_measurement_count_group,

  COUNTIF(ENDS_WITH(feature_name, '_lactate'))
    AS lactate_measurement_count_group

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.laboratory_events_multisnapshot_v2_1`

GROUP BY stay_id, hour_index;

-- ------------------------------------------------------------
-- 3. CURRENT-HOUR OBSERVATION INFORMATION
--
-- Observation masks represent source availability.
-- They do not represent normal or abnormal physiology.
-- ------------------------------------------------------------

CREATE TEMP TABLE group_current AS
SELECT
  g.subject_id,
  g.hadm_id,
  g.stay_id,
  g.dataset_split,
  g.observation_cutoff_hours,
  g.hour_index,
  g.hour_start,
  g.hour_end,
  g.prediction_time,

  -- Current-hour last observation times
  v.last_vital_measurement_time
    AS vital_current_observation_time,

  lg.chemistry_observation_time
    AS chemistry_current_observation_time,

  lg.cbc_observation_time
    AS cbc_current_observation_time,

  lg.coagulation_observation_time
    AS coagulation_current_observation_time,

  lg.arterial_bg_observation_time
    AS arterial_bg_current_observation_time,

  lg.lactate_observation_time
    AS lactate_current_observation_time,

  s.last_urine_measurement_time
    AS urine_current_observation_time,

  s.last_gcs_measurement_time
    AS gcs_current_observation_time,

  s.last_oxygen_measurement_time
    AS oxygen_current_observation_time,

  (
    SELECT MAX(observation_time)
    FROM UNNEST([
      s.last_ventilator_measurement_time,
      s.last_ventilation_interval_start
    ]) AS observation_time
  ) AS ventilator_current_observation_time,

  s.last_vasoactive_interval_start
    AS vasoactive_current_observation_time,

  -- Current-hour masks
  IF(v.vital_measurement_count > 0, 1, 0)
    AS vital_observed_this_hour,

  IF(
    COALESCE(lg.chemistry_measurement_count_group, 0) > 0,
    1, 0
  ) AS chemistry_observed_this_hour,

  IF(
    COALESCE(lg.cbc_measurement_count_group, 0) > 0,
    1, 0
  ) AS cbc_observed_this_hour,

  IF(
    COALESCE(lg.coagulation_measurement_count_group, 0) > 0,
    1, 0
  ) AS coagulation_observed_this_hour,

  IF(
    COALESCE(lg.arterial_bg_measurement_count_group, 0) > 0,
    1, 0
  ) AS arterial_bg_observed_this_hour,

  IF(
    COALESCE(lg.lactate_measurement_count_group, 0) > 0,
    1, 0
  ) AS lactate_observed_this_hour,

  IF(s.urine_valid_count > 0, 1, 0)
    AS urine_observed_this_hour,

  IF(s.gcs_measurement_count > 0, 1, 0)
    AS gcs_observed_this_hour,

  IF(s.oxygen_measurement_count > 0, 1, 0)
    AS oxygen_observed_this_hour,

  IF(
    s.ventilator_measurement_count > 0
    OR s.ventilation_interval_count > 0,
    1, 0
  ) AS ventilator_observed_this_hour,

  IF(
    s.positive_vasopressor_interval_count > 0
    OR s.positive_inotrope_interval_count > 0,
    1, 0
  ) AS vasoactive_observed_this_hour

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
  AS g

JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_vitals_multilabel_v2`
  AS v
USING (
  subject_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  hour_index
)

JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_clinical_support_multilabel_v2`
  AS s
USING (
  subject_id,
  hadm_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  hour_index
)

LEFT JOIN laboratory_group_hourly AS lg
  USING (stay_id, hour_index);

ASSERT (
  SELECT COUNT(*) FROM group_current
) = (
  SELECT COUNT(*)
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
) AS 'Current-hour observation rows do not match the grid.';

-- ------------------------------------------------------------
-- 4. CUMULATIVE LAST-OBSERVATION TIMES
--
-- The window ends at the current hour.
-- It cannot inspect a later hourly row.
-- ------------------------------------------------------------

CREATE TEMP TABLE group_cumulative AS
SELECT
  *,

  MAX(vital_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS vital_last_observation_time,

  MAX(chemistry_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS chemistry_last_observation_time,

  MAX(cbc_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS cbc_last_observation_time,

  MAX(coagulation_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS coagulation_last_observation_time,

  MAX(arterial_bg_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS arterial_bg_last_observation_time,

  MAX(lactate_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS lactate_last_observation_time,

  MAX(urine_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS urine_last_observation_time,

  MAX(gcs_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS gcs_last_observation_time,

  MAX(oxygen_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS oxygen_last_observation_time,

  MAX(ventilator_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS ventilator_last_observation_time,

  MAX(vasoactive_current_observation_time) OVER (
    PARTITION BY stay_id, observation_cutoff_hours
    ORDER BY hour_index
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS vasoactive_last_observation_time

FROM group_current;

-- ------------------------------------------------------------
-- 5. CALCULATE TIME GAPS AND NEVER-OBSERVED MASKS
--
-- Raw gap remains NULL if a group was never observed.
-- A later TRAIN-only preprocessing step will replace this NULL
-- with a documented sentinel and retain the mask.
-- ------------------------------------------------------------

CREATE TEMP TABLE temporal_gaps AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  hour_index,

  vital_observed_this_hour,
  chemistry_observed_this_hour,
  cbc_observed_this_hour,
  coagulation_observed_this_hour,
  arterial_bg_observed_this_hour,
  lactate_observed_this_hour,
  urine_observed_this_hour,
  gcs_observed_this_hour,
  oxygen_observed_this_hour,
  ventilator_observed_this_hour,
  vasoactive_observed_this_hour,

  IF(vital_last_observation_time IS NULL, 0, 1)
    AS vital_ever_observed_mask,

  IF(chemistry_last_observation_time IS NULL, 0, 1)
    AS chemistry_ever_observed_mask,

  IF(cbc_last_observation_time IS NULL, 0, 1)
    AS cbc_ever_observed_mask,

  IF(coagulation_last_observation_time IS NULL, 0, 1)
    AS coagulation_ever_observed_mask,

  IF(arterial_bg_last_observation_time IS NULL, 0, 1)
    AS arterial_bg_ever_observed_mask,

  IF(lactate_last_observation_time IS NULL, 0, 1)
    AS lactate_ever_observed_mask,

  IF(urine_last_observation_time IS NULL, 0, 1)
    AS urine_ever_observed_mask,

  IF(gcs_last_observation_time IS NULL, 0, 1)
    AS gcs_ever_observed_mask,

  IF(oxygen_last_observation_time IS NULL, 0, 1)
    AS oxygen_ever_observed_mask,

  IF(ventilator_last_observation_time IS NULL, 0, 1)
    AS ventilator_ever_observed_mask,

  IF(vasoactive_last_observation_time IS NULL, 0, 1)
    AS vasoactive_ever_observed_mask,

  DATETIME_DIFF(
    hour_end,
    vital_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_vital_measurement,

  DATETIME_DIFF(
    hour_end,
    chemistry_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_chemistry_measurement,

  DATETIME_DIFF(
    hour_end,
    cbc_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_cbc_measurement,

  DATETIME_DIFF(
    hour_end,
    coagulation_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_coagulation_measurement,

  DATETIME_DIFF(
    hour_end,
    arterial_bg_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_arterial_bg_measurement,

  DATETIME_DIFF(
    hour_end,
    lactate_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_lactate_measurement,

  DATETIME_DIFF(
    hour_end,
    urine_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_urine_measurement,

  DATETIME_DIFF(
    hour_end,
    gcs_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_gcs_measurement,

  DATETIME_DIFF(
    hour_end,
    oxygen_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_oxygen_measurement,

  DATETIME_DIFF(
    hour_end,
    ventilator_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_ventilator_measurement,

  DATETIME_DIFF(
    hour_end,
    vasoactive_last_observation_time,
    SECOND
  ) / 3600.0 AS hours_since_last_vasoactive_measurement,

  vital_last_observation_time,
  chemistry_last_observation_time,
  cbc_last_observation_time,
  coagulation_last_observation_time,
  arterial_bg_last_observation_time,
  lactate_last_observation_time,
  urine_last_observation_time,
  gcs_last_observation_time,
  oxygen_last_observation_time,
  ventilator_last_observation_time,
  vasoactive_last_observation_time

FROM group_cumulative;

-- ------------------------------------------------------------
-- 6. ASSEMBLE FEATURE-ONLY TEMPORAL TABLE
--
-- Learned preprocessing will explicitly exclude all timestamps.
-- Source timestamps are retained now for leakage auditing.
-- ------------------------------------------------------------

CREATE TEMP TABLE final_hourly AS
SELECT
  grid.subject_id,
  grid.hadm_id,
  grid.stay_id,
  grid.dataset_split,
  grid.observation_cutoff_hours,
  grid.hour_index,
  grid.hour_start,
  grid.hour_end,
  grid.icu_intime,
  grid.prediction_time,

  -- Static predictors
  cohort.admission_age,
  cohort.gender,
  cohort.admission_type,
  cohort.first_careunit,

  -- Permitted historical-state predictors
  CAST(
    outcomes.aki_present_before_prediction AS INT64
  ) AS aki_present_before_prediction,

  CAST(
    outcomes.ventilation_present_before_prediction AS INT64
  ) AS ventilation_present_before_prediction,

  CAST(
    outcomes.vasopressor_present_before_prediction AS INT64
  ) AS vasopressor_present_before_prediction,

  -- Vital predictors
  vitals.* EXCEPT (
    subject_id,
    stay_id,
    dataset_split,
    observation_cutoff_hours,
    hour_index,
    first_source_charttime,
    last_source_charttime,
    last_vital_measurement_time
  ),

  -- Corrected laboratory predictors
  labs.* EXCEPT (
    subject_id,
    stay_id,
    dataset_split,
    observation_cutoff_hours,
    hour_index,
    first_source_charttime,
    last_source_charttime
  ),

  -- Other clinical and treatment predictors
  support.* EXCEPT (
    subject_id,
    hadm_id,
    stay_id,
    dataset_split,
    observation_cutoff_hours,
    hour_index
  ),

  -- Irregular-observation features
  gaps.* EXCEPT (
    subject_id,
    hadm_id,
    stay_id,
    dataset_split,
    observation_cutoff_hours,
    hour_index
  )

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
  AS grid

JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.approved_cohort_multisnapshot_v2`
  AS cohort
USING (subject_id, hadm_id, stay_id)

JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2`
  AS outcomes
USING (subject_id, hadm_id, stay_id, dataset_split, observation_cutoff_hours)

JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_vitals_multilabel_v2`
  AS vitals
USING (
  subject_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  hour_index
)

JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_laboratory_multilabel_v2_1`
  AS labs
USING (
  subject_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  hour_index
)

JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_clinical_support_multilabel_v2`
  AS support
USING (
  subject_id,
  hadm_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  hour_index
)

JOIN temporal_gaps AS gaps
USING (
  subject_id,
  hadm_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  hour_index
);

-- ------------------------------------------------------------
-- 7. STRUCTURAL VALIDATION
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) FROM final_hourly
) = (
  SELECT COUNT(*)
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
) AS 'Final temporal table row count differs from the hourly grid.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT
      stay_id,
      observation_cutoff_hours,
      hour_index
    FROM final_hourly
    GROUP BY
      stay_id,
      observation_cutoff_hours,
      hour_index
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate stay/cutoff/hour rows were produced.';

ASSERT (
  SELECT COUNTIF(
    hour_start < icu_intime
    OR hour_end > prediction_time
    OR hour_start >= hour_end
  ) = 0
  FROM final_hourly
) AS 'An hourly predictor interval is invalid.';

ASSERT (
  SELECT COUNTIF(
    vital_last_observation_time >= prediction_time
    OR chemistry_last_observation_time >= prediction_time
    OR cbc_last_observation_time >= prediction_time
    OR coagulation_last_observation_time >= prediction_time
    OR arterial_bg_last_observation_time >= prediction_time
    OR lactate_last_observation_time >= prediction_time
    OR urine_last_observation_time >= prediction_time
    OR gcs_last_observation_time >= prediction_time
    OR oxygen_last_observation_time >= prediction_time
    OR ventilator_last_observation_time >= prediction_time
    OR vasoactive_last_observation_time >= prediction_time
  ) = 0
  FROM final_hourly
) AS 'A retained predictor observation occurs at or after prediction time.';

ASSERT (
  SELECT COUNTIF(
    hours_since_last_vital_measurement < 0
    OR hours_since_last_chemistry_measurement < 0
    OR hours_since_last_cbc_measurement < 0
    OR hours_since_last_coagulation_measurement < 0
    OR hours_since_last_arterial_bg_measurement < 0
    OR hours_since_last_lactate_measurement < 0
    OR hours_since_last_urine_measurement < 0
    OR hours_since_last_gcs_measurement < 0
    OR hours_since_last_oxygen_measurement < 0
    OR hours_since_last_ventilator_measurement < 0
    OR hours_since_last_vasoactive_measurement < 0
  ) = 0
  FROM final_hourly
) AS 'A negative time-since-measurement value was found.';

-- ------------------------------------------------------------
-- 8. SAVE FINAL RAW HOURLY FEATURE TABLE
-- ------------------------------------------------------------

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.temporal_dataset_hourly_multilabel_v2`
CLUSTER BY
  stay_id,
  observation_cutoff_hours,
  hour_index
AS
SELECT *
FROM final_hourly;

-- ------------------------------------------------------------
-- 9. FORBIDDEN COLUMN CHECK
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 0
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
  WHERE table_name = 'temporal_dataset_hourly_multilabel_v2'
    AND column_name IN (
      'aki_label',
      'ventilation_label',
      'vasopressor_label',
      'aki_observed_mask',
      'ventilation_observed_mask',
      'vasopressor_observed_mask',
      'aki_eligible',
      'ventilation_eligible',
      'vasopressor_eligible',
      'aki_onset_time',
      'ventilation_onset_time',
      'vasopressor_onset_time',
      'hospital_deathtime',
      'hospital_dischtime',
      'icu_outtime',
      'administrative_followup_end',
      'next_selected_event_type',
      'next_selected_event_time'
    )
) AS 'A forbidden outcome or follow-up column entered the temporal predictors.';

-- ------------------------------------------------------------
-- REPORT 1: FINAL TEMPORAL STRUCTURE
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(DISTINCT subject_id) AS patients,
  COUNT(DISTINCT stay_id) AS stays,
  COUNT(*) AS hourly_rows,
  COUNT(DISTINCT stay_id) * observation_cutoff_hours
    AS expected_hourly_rows,
  MIN(hour_index) AS minimum_hour,
  MAX(hour_index) AS maximum_hour
FROM final_hourly
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ------------------------------------------------------------
-- REPORT 2: NEVER-OBSERVED COUNTS AT FINAL SNAPSHOT HOUR
--
-- This reports patients who had never been observed for each
-- group by the end of their observation window.
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(*) AS snapshots,

  COUNTIF(vital_ever_observed_mask = 0)
    AS never_observed_vitals,

  COUNTIF(chemistry_ever_observed_mask = 0)
    AS never_observed_chemistry,

  COUNTIF(cbc_ever_observed_mask = 0)
    AS never_observed_cbc,

  COUNTIF(coagulation_ever_observed_mask = 0)
    AS never_observed_coagulation,

  COUNTIF(arterial_bg_ever_observed_mask = 0)
    AS never_observed_arterial_bg,

  COUNTIF(lactate_ever_observed_mask = 0)
    AS never_observed_lactate,

  COUNTIF(urine_ever_observed_mask = 0)
    AS never_observed_urine,

  COUNTIF(gcs_ever_observed_mask = 0)
    AS never_observed_gcs,

  COUNTIF(oxygen_ever_observed_mask = 0)
    AS never_observed_oxygen,

  COUNTIF(ventilator_ever_observed_mask = 0)
    AS never_observed_ventilator,

  COUNTIF(vasoactive_ever_observed_mask = 0)
    AS never_observed_vasoactive

FROM final_hourly
WHERE hour_index = observation_cutoff_hours - 1
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ------------------------------------------------------------
-- REPORT 3: TABLE SIZE AND COLUMN COUNT
-- ------------------------------------------------------------

SELECT
 t.table_id AS table_name,
  t.row_count,
  ROUND(t.size_bytes / POW(1024, 3), 3) AS logical_size_gb,
  (
    SELECT COUNT(*)
    FROM
      `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
      AS c
    WHERE c.table_name = t.table_id
  ) AS total_columns

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.__TABLES__`
  AS t

WHERE t.table_id = 'temporal_dataset_hourly_multilabel_v2';

-- ------------------------------------------------------------
-- COMPLETION
-- ------------------------------------------------------------

SELECT
  'STEP 6D COMPLETED' AS status,
  COUNT(*) AS hourly_rows,
  COUNT(DISTINCT stay_id) AS unique_stays,
  'Feature-only table created; labels remain separate.'
    AS note,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(),
    started_at,
    SECOND
  ) AS elapsed_seconds
FROM final_hourly;
