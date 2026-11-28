-- ============================================================
-- STEP 7B
-- IRREGULAR CLINICAL EVENT SEQUENCE
--
-- Creates:
--   temporal_event_sequence_multilabel_v2
--
-- Each row represents one measurement, treatment start,
-- treatment state or categorical observation.
--
-- Event window:
--   [ICU intime, prediction_time)
--
-- Events are repeated across cutoffs only when they legitimately
-- belong to more than one snapshot.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();

-- ------------------------------------------------------------
-- 1. CHECK INPUTS AND PROTECT DESTINATION
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 5
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'prediction_snapshots_multilabel_v2',
    'laboratory_events_multisnapshot_v2_1',
    'ventilation_evidence_multisnapshot_v2',
    'vasoactive_evidence_multisnapshot_v2',
    'multilabel_outcomes_multisnapshot_v2_1'
  )
) AS 'One or more required inputs are missing.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name = 'temporal_event_sequence_multilabel_v2'
) AS 'Destination already exists. Nothing was overwritten.';

-- ------------------------------------------------------------
-- 2. ONE MAXIMUM OBSERVATION BOUND PER STAY
-- ------------------------------------------------------------

CREATE TEMP TABLE event_bounds AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  MIN(icu_intime) AS icu_intime,
  MAX(prediction_time) AS latest_prediction_time
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.prediction_snapshots_multilabel_v2`
GROUP BY
  subject_id,
  hadm_id,
  stay_id;

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT stay_id)
  FROM event_bounds
) AS 'Duplicate event bounds were found.';

-- ============================================================
-- 3. VITAL-SIGN EVENTS
-- ============================================================

CREATE TEMP TABLE vital_events_long AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  bounds.stay_id,
  CAST(vitals.charttime AS DATETIME) AS event_time,
  CAST(NULL AS DATETIME) AS event_end_time,
  'VITAL_SIGN' AS event_type,
  measurement.feature_name,
  measurement.numeric_value,
  CAST(NULL AS STRING) AS categorical_value,
  measurement.unit,
  'physionet-data.mimiciv_3_1_derived.vitalsign'
    AS source_table,
  CAST(vitals.charttime AS DATETIME) AS source_event_time,
  FALSE AS event_time_clipped_to_icu_start

FROM
  `physionet-data.mimiciv_3_1_derived.vitalsign`
  AS vitals

JOIN event_bounds AS bounds
  ON vitals.subject_id = bounds.subject_id
 AND vitals.stay_id = bounds.stay_id
 AND CAST(vitals.charttime AS DATETIME) >= bounds.icu_intime
 AND CAST(vitals.charttime AS DATETIME)
       < bounds.latest_prediction_time

CROSS JOIN UNNEST([
  STRUCT(
    'heart_rate' AS feature_name,
    CAST(vitals.heart_rate AS FLOAT64) AS numeric_value,
    'beats/min' AS unit
  ),
  STRUCT(
    'systolic_blood_pressure',
    CAST(vitals.sbp AS FLOAT64),
    'mmHg'
  ),
  STRUCT(
    'diastolic_blood_pressure',
    CAST(vitals.dbp AS FLOAT64),
    'mmHg'
  ),
  STRUCT(
    'mean_arterial_pressure',
    CAST(vitals.mbp AS FLOAT64),
    'mmHg'
  ),
  STRUCT(
    'respiratory_rate',
    CAST(vitals.resp_rate AS FLOAT64),
    'breaths/min'
  ),
  STRUCT(
    'temperature',
    CAST(vitals.temperature AS FLOAT64),
    'degrees_C'
  ),
  STRUCT(
    'oxygen_saturation',
    CAST(vitals.spo2 AS FLOAT64),
    'percent'
  ),
  STRUCT(
    'bedside_glucose',
    CAST(vitals.glucose AS FLOAT64),
    'mg/dL'
  )
]) AS measurement

WHERE measurement.numeric_value IS NOT NULL;

-- ============================================================
-- 4. LABORATORY EVENTS
-- ============================================================

CREATE TEMP TABLE laboratory_events_long AS
SELECT
  labs.subject_id,
  labs.hadm_id,
  labs.stay_id,
  labs.event_time,
  CAST(NULL AS DATETIME) AS event_end_time,

  CASE
    WHEN labs.feature_group = 'chemistry'
      THEN 'LAB_CHEMISTRY'
    WHEN labs.feature_group = 'cbc'
      THEN 'LAB_CBC'
    WHEN labs.feature_group = 'coagulation'
      THEN 'LAB_COAGULATION'
    WHEN labs.feature_group = 'arterial_bg'
      THEN 'BLOOD_GAS_ARTERIAL'
    WHEN labs.feature_group = 'venous_bg'
      THEN 'BLOOD_GAS_VENOUS'
    WHEN labs.feature_group = 'central_venous_bg'
      THEN 'BLOOD_GAS_CENTRAL_VENOUS'
    WHEN labs.feature_group = 'mixed_bg'
      THEN 'BLOOD_GAS_MIXED'
    ELSE 'BLOOD_GAS_OTHER'
  END AS event_type,

  labs.feature_name,
  labs.numeric_value,
  CAST(NULL AS STRING) AS categorical_value,

  CASE
    WHEN labs.feature_name = 'albumin'
      THEN 'g/dL'
    WHEN labs.feature_name = 'aniongap'
      THEN 'mEq/L'
    WHEN labs.feature_name IN (
      'bicarbonate',
      'sodium',
      'potassium',
      'chloride'
    )
      THEN 'mEq/L'
    WHEN labs.feature_name IN (
      'bun',
      'calcium',
      'creatinine',
      'chemistry_glucose'
    )
      THEN 'mg/dL'
    WHEN labs.feature_name = 'hematocrit'
      THEN 'percent'
    WHEN labs.feature_name = 'hemoglobin'
      THEN 'g/dL'
    WHEN labs.feature_name = 'platelet'
      THEN 'K/uL'
    WHEN labs.feature_name = 'rbc'
      THEN 'M/uL'
    WHEN labs.feature_name = 'rdw'
      THEN 'percent'
    WHEN labs.feature_name = 'wbc'
      THEN 'K/uL'
    WHEN labs.feature_name = 'fibrinogen'
      THEN 'mg/dL'
    WHEN labs.feature_name = 'inr'
      THEN 'ratio'
    WHEN labs.feature_name IN ('pt', 'ptt')
      THEN 'seconds'
    WHEN ENDS_WITH(labs.feature_name, '_ph')
      THEN 'unitless'
    WHEN ENDS_WITH(labs.feature_name, '_po2')
      OR ENDS_WITH(labs.feature_name, '_pco2')
      OR labs.feature_name = 'arterial_pf_ratio'
      THEN 'mmHg'
    WHEN ENDS_WITH(labs.feature_name, '_fio2')
      OR ENDS_WITH(
        labs.feature_name,
        '_fio2_chartevents'
      )
      THEN 'percent'
    WHEN ENDS_WITH(labs.feature_name, '_base_excess')
      THEN 'mEq/L'
    WHEN ENDS_WITH(labs.feature_name, '_bicarbonate')
      THEN 'mmol/L'
    WHEN ENDS_WITH(labs.feature_name, '_lactate')
      THEN 'mmol/L'
    WHEN ENDS_WITH(labs.feature_name, '_glucose')
      THEN 'mg/dL'
    ELSE 'source_defined_or_variable'
  END AS unit,

  labs.source_table,
  labs.event_time AS source_event_time,
  FALSE AS event_time_clipped_to_icu_start

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.laboratory_events_multisnapshot_v2_1`
  AS labs;

-- ============================================================
-- 5. URINE OUTPUT EVENTS
-- ============================================================

CREATE TEMP TABLE urine_events_long AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  bounds.stay_id,
  CAST(urine.charttime AS DATETIME) AS event_time,
  CAST(NULL AS DATETIME) AS event_end_time,
  'URINE_OUTPUT' AS event_type,
  'urine_output' AS feature_name,
  CAST(urine.urineoutput AS FLOAT64) AS numeric_value,
  CAST(NULL AS STRING) AS categorical_value,
  'mL' AS unit,
  'physionet-data.mimiciv_3_1_derived.urine_output'
    AS source_table,
  CAST(urine.charttime AS DATETIME) AS source_event_time,
  FALSE AS event_time_clipped_to_icu_start

FROM
  `physionet-data.mimiciv_3_1_derived.urine_output`
  AS urine

JOIN event_bounds AS bounds
  ON urine.stay_id = bounds.stay_id
 AND CAST(urine.charttime AS DATETIME) >= bounds.icu_intime
 AND CAST(urine.charttime AS DATETIME)
       < bounds.latest_prediction_time

WHERE urine.urineoutput IS NOT NULL
  AND CAST(urine.urineoutput AS FLOAT64) >= 0;

-- ============================================================
-- 6. GCS EVENTS
-- ============================================================

CREATE TEMP TABLE gcs_events_long AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  bounds.stay_id,
  CAST(gcs.charttime AS DATETIME) AS event_time,
  CAST(NULL AS DATETIME) AS event_end_time,
  'GCS' AS event_type,
  measurement.feature_name,
  measurement.numeric_value,
  CAST(NULL AS STRING) AS categorical_value,
  'score' AS unit,
  'physionet-data.mimiciv_3_1_derived.gcs'
    AS source_table,
  CAST(gcs.charttime AS DATETIME) AS source_event_time,
  FALSE AS event_time_clipped_to_icu_start

FROM
  `physionet-data.mimiciv_3_1_derived.gcs`
  AS gcs

JOIN event_bounds AS bounds
  ON gcs.subject_id = bounds.subject_id
 AND gcs.stay_id = bounds.stay_id
 AND CAST(gcs.charttime AS DATETIME) >= bounds.icu_intime
 AND CAST(gcs.charttime AS DATETIME)
       < bounds.latest_prediction_time

CROSS JOIN UNNEST([
  STRUCT(
    'gcs_total' AS feature_name,
    CAST(gcs.gcs AS FLOAT64) AS numeric_value
  ),
  STRUCT(
    'gcs_motor',
    CAST(gcs.gcs_motor AS FLOAT64)
  ),
  STRUCT(
    'gcs_verbal',
    CAST(gcs.gcs_verbal AS FLOAT64)
  ),
  STRUCT(
    'gcs_eyes',
    CAST(gcs.gcs_eyes AS FLOAT64)
  ),
  STRUCT(
    'gcs_unable',
    CAST(
      CASE
        WHEN LOWER(CAST(gcs.gcs_unable AS STRING))
          IN ('1', 'true', 't', 'yes', 'y')
          THEN 1
        ELSE 0
      END
      AS FLOAT64
    )
  )
]) AS measurement

WHERE measurement.numeric_value IS NOT NULL;

-- ============================================================
-- 7. OXYGEN DELIVERY EVENTS
-- ============================================================

CREATE TEMP TABLE oxygen_numeric_events AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  bounds.stay_id,
  CAST(oxygen.charttime AS DATETIME) AS event_time,
  CAST(NULL AS DATETIME) AS event_end_time,
  'OXYGEN_THERAPY' AS event_type,
  measurement.feature_name,
  measurement.numeric_value,
  CAST(NULL AS STRING) AS categorical_value,
  'L/min' AS unit,
  'physionet-data.mimiciv_3_1_derived.oxygen_delivery'
    AS source_table,
  CAST(oxygen.charttime AS DATETIME) AS source_event_time,
  FALSE AS event_time_clipped_to_icu_start

FROM
  `physionet-data.mimiciv_3_1_derived.oxygen_delivery`
  AS oxygen

JOIN event_bounds AS bounds
  ON oxygen.subject_id = bounds.subject_id
 AND oxygen.stay_id = bounds.stay_id
 AND CAST(oxygen.charttime AS DATETIME) >= bounds.icu_intime
 AND CAST(oxygen.charttime AS DATETIME)
       < bounds.latest_prediction_time

CROSS JOIN UNNEST([
  STRUCT(
    'oxygen_flow' AS feature_name,
    CAST(oxygen.o2_flow AS FLOAT64) AS numeric_value
  ),
  STRUCT(
    'oxygen_flow_additional',
    CAST(oxygen.o2_flow_additional AS FLOAT64)
  )
]) AS measurement

WHERE measurement.numeric_value IS NOT NULL;

CREATE TEMP TABLE oxygen_categorical_events AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  bounds.stay_id,
  CAST(oxygen.charttime AS DATETIME) AS event_time,
  CAST(NULL AS DATETIME) AS event_end_time,
  'OXYGEN_THERAPY' AS event_type,
  device.feature_name,
  CAST(NULL AS FLOAT64) AS numeric_value,
  NULLIF(TRIM(device.categorical_value), '')
    AS categorical_value,
  CAST(NULL AS STRING) AS unit,
  'physionet-data.mimiciv_3_1_derived.oxygen_delivery'
    AS source_table,
  CAST(oxygen.charttime AS DATETIME) AS source_event_time,
  FALSE AS event_time_clipped_to_icu_start

FROM
  `physionet-data.mimiciv_3_1_derived.oxygen_delivery`
  AS oxygen

JOIN event_bounds AS bounds
  ON oxygen.subject_id = bounds.subject_id
 AND oxygen.stay_id = bounds.stay_id
 AND CAST(oxygen.charttime AS DATETIME) >= bounds.icu_intime
 AND CAST(oxygen.charttime AS DATETIME)
       < bounds.latest_prediction_time

CROSS JOIN UNNEST([
  STRUCT(
    'oxygen_device_1' AS feature_name,
    oxygen.o2_delivery_device_1 AS categorical_value
  ),
  STRUCT(
    'oxygen_device_2',
    oxygen.o2_delivery_device_2
  ),
  STRUCT(
    'oxygen_device_3',
    oxygen.o2_delivery_device_3
  ),
  STRUCT(
    'oxygen_device_4',
    oxygen.o2_delivery_device_4
  )
]) AS device

WHERE NULLIF(TRIM(device.categorical_value), '') IS NOT NULL;

-- ============================================================
-- 8. VENTILATOR-SETTING EVENTS
-- ============================================================

CREATE TEMP TABLE ventilator_numeric_events AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  bounds.stay_id,
  CAST(vent.charttime AS DATETIME) AS event_time,
  CAST(NULL AS DATETIME) AS event_end_time,
  'VENTILATOR_SETTING' AS event_type,
  measurement.feature_name,
  measurement.numeric_value,
  CAST(NULL AS STRING) AS categorical_value,
  measurement.unit,
  'physionet-data.mimiciv_3_1_derived.ventilator_setting'
    AS source_table,
  CAST(vent.charttime AS DATETIME) AS source_event_time,
  FALSE AS event_time_clipped_to_icu_start

FROM
  `physionet-data.mimiciv_3_1_derived.ventilator_setting`
  AS vent

JOIN event_bounds AS bounds
  ON vent.subject_id = bounds.subject_id
 AND vent.stay_id = bounds.stay_id
 AND CAST(vent.charttime AS DATETIME) >= bounds.icu_intime
 AND CAST(vent.charttime AS DATETIME)
       < bounds.latest_prediction_time

CROSS JOIN UNNEST([
  STRUCT(
    'ventilator_rr_set' AS feature_name,
    CAST(vent.respiratory_rate_set AS FLOAT64)
      AS numeric_value,
    'breaths/min' AS unit
  ),
  STRUCT(
    'ventilator_rr_total',
    CAST(vent.respiratory_rate_total AS FLOAT64),
    'breaths/min'
  ),
  STRUCT(
    'ventilator_rr_spontaneous',
    CAST(vent.respiratory_rate_spontaneous AS FLOAT64),
    'breaths/min'
  ),
  STRUCT(
    'minute_volume',
    CAST(vent.minute_volume AS FLOAT64),
    'L/min'
  ),
  STRUCT(
    'tidal_volume_set',
    CAST(vent.tidal_volume_set AS FLOAT64),
    'mL'
  ),
  STRUCT(
    'tidal_volume_observed',
    CAST(vent.tidal_volume_observed AS FLOAT64),
    'mL'
  ),
  STRUCT(
    'tidal_volume_spontaneous',
    CAST(vent.tidal_volume_spontaneous AS FLOAT64),
    'mL'
  ),
  STRUCT(
    'plateau_pressure',
    CAST(vent.plateau_pressure AS FLOAT64),
    'cmH2O'
  ),
  STRUCT(
    'peep',
    CAST(vent.peep AS FLOAT64),
    'cmH2O'
  ),
  STRUCT(
    'ventilator_fio2',
    CAST(vent.fio2 AS FLOAT64),
    'percent'
  ),
  STRUCT(
    'ventilator_flow_rate',
    CAST(vent.flow_rate AS FLOAT64),
    'L/min'
  )
]) AS measurement

WHERE measurement.numeric_value IS NOT NULL;

CREATE TEMP TABLE ventilator_categorical_events AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  bounds.stay_id,
  CAST(vent.charttime AS DATETIME) AS event_time,
  CAST(NULL AS DATETIME) AS event_end_time,
  'VENTILATOR_SETTING' AS event_type,
  category.feature_name,
  CAST(NULL AS FLOAT64) AS numeric_value,
  NULLIF(TRIM(category.categorical_value), '')
    AS categorical_value,
  CAST(NULL AS STRING) AS unit,
  'physionet-data.mimiciv_3_1_derived.ventilator_setting'
    AS source_table,
  CAST(vent.charttime AS DATETIME) AS source_event_time,
  FALSE AS event_time_clipped_to_icu_start

FROM
  `physionet-data.mimiciv_3_1_derived.ventilator_setting`
  AS vent

JOIN event_bounds AS bounds
  ON vent.subject_id = bounds.subject_id
 AND vent.stay_id = bounds.stay_id
 AND CAST(vent.charttime AS DATETIME) >= bounds.icu_intime
 AND CAST(vent.charttime AS DATETIME)
       < bounds.latest_prediction_time

CROSS JOIN UNNEST([
  STRUCT(
    'ventilator_mode' AS feature_name,
    vent.ventilator_mode AS categorical_value
  ),
  STRUCT(
    'hamilton_mode',
    vent.ventilator_mode_hamilton
  ),
  STRUCT(
    'ventilator_type',
    vent.ventilator_type
  )
]) AS category

WHERE NULLIF(TRIM(category.categorical_value), '') IS NOT NULL;

-- ============================================================
-- 9. VENTILATION-STATE EVENTS
--
-- Intervals beginning before ICU admission are clipped to ICU
-- admission and explicitly flagged.
-- ============================================================

CREATE TEMP TABLE ventilation_state_events AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  evidence.stay_id,

  GREATEST(
    evidence.start_time,
    bounds.icu_intime
  ) AS event_time,

  LEAST(
    evidence.end_time,
    bounds.latest_prediction_time
  ) AS event_end_time,

  'VENTILATION_STATE' AS event_type,
  'ventilation_status' AS feature_name,
  CAST(NULL AS FLOAT64) AS numeric_value,
  evidence.ventilation_status AS categorical_value,
  CAST(NULL AS STRING) AS unit,
  evidence.source_table,
  evidence.start_time AS source_event_time,

  evidence.start_time < bounds.icu_intime
    AS event_time_clipped_to_icu_start

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.ventilation_evidence_multisnapshot_v2`
  AS evidence

JOIN event_bounds AS bounds
  USING (stay_id)

WHERE evidence.interval_quality = 'VALID_INTERVAL'
  AND evidence.end_time > bounds.icu_intime
  AND evidence.start_time < bounds.latest_prediction_time;

-- ============================================================
-- 10. VASOACTIVE-TREATMENT EVENTS
-- ============================================================

CREATE TEMP TABLE vasoactive_events AS
SELECT
  bounds.subject_id,
  bounds.hadm_id,
  evidence.stay_id,

  GREATEST(
    evidence.start_time,
    bounds.icu_intime
  ) AS event_time,

  LEAST(
    evidence.end_time,
    bounds.latest_prediction_time
  ) AS event_end_time,

  'VASOACTIVE_TREATMENT' AS event_type,
  CONCAT(evidence.drug, '_rate') AS feature_name,
  CAST(evidence.vaso_rate AS FLOAT64) AS numeric_value,
  evidence.drug AS categorical_value,

  CASE
    WHEN evidence.drug = 'vasopressin'
      THEN 'units/hour'
    ELSE 'mcg/kg/min'
  END AS unit,

  evidence.source_table,
  evidence.start_time AS source_event_time,

  evidence.start_time < bounds.icu_intime
    AS event_time_clipped_to_icu_start

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.vasoactive_evidence_multisnapshot_v2`
  AS evidence

JOIN event_bounds AS bounds
  USING (stay_id)

WHERE evidence.candidate_positive_infusion IS TRUE
  AND evidence.end_time > bounds.icu_intime
  AND evidence.start_time < bounds.latest_prediction_time;

-- ============================================================
-- 11. COMBINE PHYSICAL-STAY EVENTS
-- ============================================================

CREATE TEMP TABLE all_stay_events AS
SELECT * FROM vital_events_long
UNION ALL
SELECT * FROM laboratory_events_long
UNION ALL
SELECT * FROM urine_events_long
UNION ALL
SELECT * FROM gcs_events_long
UNION ALL
SELECT * FROM oxygen_numeric_events
UNION ALL
SELECT * FROM oxygen_categorical_events
UNION ALL
SELECT * FROM ventilator_numeric_events
UNION ALL
SELECT * FROM ventilator_categorical_events
UNION ALL
SELECT * FROM ventilation_state_events
UNION ALL
SELECT * FROM vasoactive_events;

ASSERT (
  SELECT COUNT(*) > 0
  FROM all_stay_events
) AS 'No irregular events were produced.';

ASSERT (
  SELECT COUNTIF(
    event_time IS NULL
    OR event_time >= event_end_time
  ) = 0
  FROM all_stay_events
  WHERE event_end_time IS NOT NULL
) AS 'An interval event has an invalid duration.';

ASSERT (
  SELECT COUNTIF(
    numeric_value IS NOT NULL
    AND (
      IS_NAN(numeric_value)
      OR IS_INF(numeric_value)
    )
  ) = 0
  FROM all_stay_events
) AS 'A non-finite irregular event value was found.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM all_stay_events AS event
  JOIN event_bounds AS bounds
    USING (stay_id)
  WHERE event.event_time < bounds.icu_intime
    OR event.event_time >= bounds.latest_prediction_time
) AS 'An irregular event lies outside the maximum observation window.';

SELECT
  'Physical-stay events created' AS stage,
  COUNT(*) AS event_rows_before_snapshot_expansion,
  COUNT(DISTINCT stay_id) AS stays_with_events,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(),
    started_at,
    SECOND
  ) AS elapsed_seconds
FROM all_stay_events;

-- ============================================================
-- 12. ATTACH SNAPSHOT MEMBERSHIP
--
-- Event inclusion remains half-open:
--   event_time < prediction_time
-- ============================================================

CREATE TEMP TABLE snapshot_events AS
SELECT
  snapshots.subject_id,
  snapshots.hadm_id,
  snapshots.stay_id,
  snapshots.dataset_split,
  snapshots.observation_cutoff_hours,
  snapshots.prediction_time,

  events.event_time,
  events.event_end_time,

  DATETIME_DIFF(
    events.event_time,
    snapshots.icu_intime,
    SECOND
  ) / 3600.0 AS hours_since_icu_admission,

  events.event_type,
  events.feature_name,
  events.numeric_value,
  events.categorical_value,
  events.unit,
  events.source_table,
  events.source_event_time,
  events.event_time_clipped_to_icu_start

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.prediction_snapshots_multilabel_v2`
  AS snapshots

JOIN all_stay_events AS events
  ON snapshots.stay_id = events.stay_id
 AND snapshots.subject_id = events.subject_id
 AND events.event_time >= snapshots.icu_intime
 AND events.event_time < snapshots.prediction_time;

ASSERT (
  SELECT COUNTIF(
    event_time >= prediction_time
    OR hours_since_icu_admission < 0
    OR hours_since_icu_admission
       >= observation_cutoff_hours
  ) = 0
  FROM snapshot_events
) AS 'A future event entered a snapshot sequence.';

-- ============================================================
-- 13. EVENT TIME GAPS
-- ============================================================

CREATE TEMP TABLE event_gaps AS
SELECT
  *,

  DATETIME_DIFF(
    event_time,

    LAG(event_time) OVER (
      PARTITION BY
        stay_id,
        observation_cutoff_hours,
        feature_name

      ORDER BY
        event_time,
        event_type,
        feature_name,
        COALESCE(categorical_value, ''),
        COALESCE(numeric_value, 0.0)
    ),

    SECOND
  ) / 3600.0 AS hours_since_previous_same_feature,

  DATETIME_DIFF(
    event_time,

    LAG(event_time) OVER (
      PARTITION BY
        stay_id,
        observation_cutoff_hours

      ORDER BY
        event_time,
        event_type,
        feature_name,
        COALESCE(categorical_value, ''),
        COALESCE(numeric_value, 0.0)
    ),

    SECOND
  ) / 3600.0 AS hours_since_previous_any_event

FROM snapshot_events;

ASSERT (
  SELECT COUNTIF(
    hours_since_previous_same_feature < 0
    OR hours_since_previous_any_event < 0
  ) = 0
  FROM event_gaps
) AS 'A negative event time gap was found.';

-- ============================================================
-- 14. SAVE IRREGULAR EVENT TABLE
-- ============================================================

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.temporal_event_sequence_multilabel_v2`

CLUSTER BY
  stay_id,
  observation_cutoff_hours,
  event_type,
  feature_name

AS
SELECT *
FROM event_gaps;

-- ------------------------------------------------------------
-- REPORT 1: EVENT COVERAGE
-- ------------------------------------------------------------

SELECT
  event_type,
  COUNT(*) AS snapshot_event_rows,
  COUNT(DISTINCT stay_id) AS stays,
  COUNT(DISTINCT feature_name) AS features,
  COUNTIF(numeric_value IS NOT NULL)
    AS numeric_rows,
  COUNTIF(categorical_value IS NOT NULL)
    AS categorical_rows

FROM event_gaps
GROUP BY event_type
ORDER BY snapshot_event_rows DESC;

-- ------------------------------------------------------------
-- REPORT 2: SNAPSHOT EVENT-SEQUENCE LENGTHS
-- ------------------------------------------------------------

WITH sequence_lengths AS (
  SELECT
    observation_cutoff_hours,
    dataset_split,
    stay_id,
    COUNT(*) AS event_rows
  FROM event_gaps
  GROUP BY
    observation_cutoff_hours,
    dataset_split,
    stay_id
)

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(*) AS stays_with_events,
  MIN(event_rows) AS minimum_events,
  APPROX_QUANTILES(event_rows, 100)[OFFSET(25)]
    AS percentile_25_events,
  APPROX_QUANTILES(event_rows, 100)[OFFSET(50)]
    AS median_events,
  APPROX_QUANTILES(event_rows, 100)[OFFSET(75)]
    AS percentile_75_events,
  APPROX_QUANTILES(event_rows, 100)[OFFSET(95)]
    AS percentile_95_events,
  MAX(event_rows) AS maximum_events

FROM sequence_lengths
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ------------------------------------------------------------
-- REPORT 3: LEAKAGE AUDIT
-- ------------------------------------------------------------

SELECT
  COUNTIF(event_time >= prediction_time)
    AS events_at_or_after_prediction,

  COUNTIF(hours_since_icu_admission < 0)
    AS events_before_icu_admission,

  COUNTIF(
    hours_since_icu_admission
    >= observation_cutoff_hours
  ) AS events_outside_snapshot,

  COUNTIF(
    hours_since_previous_same_feature < 0
  ) AS negative_same_feature_gaps,

  COUNTIF(
    hours_since_previous_any_event < 0
  ) AS negative_any_event_gaps

FROM event_gaps;

-- ------------------------------------------------------------
-- REPORT 4: SAVED TABLE SIZE
-- ------------------------------------------------------------

SELECT
  table_id AS table_name,
  row_count,
  ROUND(size_bytes / POW(1024, 3), 3)
    AS logical_size_gb
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.__TABLES__`
WHERE table_id =
  'temporal_event_sequence_multilabel_v2';

-- ------------------------------------------------------------
-- COMPLETION
-- ------------------------------------------------------------

SELECT
  'STEP 7B COMPLETED: IRREGULAR EVENT TABLE SAVED'
    AS status,
  COUNT(*) AS snapshot_event_rows,
  COUNT(DISTINCT stay_id) AS unique_stays,
  COUNT(DISTINCT feature_name) AS event_features,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(),
    started_at,
    SECOND
  ) AS elapsed_seconds
FROM event_gaps;
