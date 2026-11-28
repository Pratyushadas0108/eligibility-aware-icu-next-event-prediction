-- ============================================================
-- STEP 6C
-- URINE, GCS, OXYGEN, VENTILATION AND VASOACTIVE FEATURES
--
-- Creates:
--   hourly_clinical_support_multilabel_v2
--
-- All source events are restricted to the observation window.
-- Hourly intervals use [hour_start, hour_end).
--
-- Treatment interval overlap:
--   treatment_end > hour_start
--   treatment_start < hour_end
--
-- No imputation, forward filling or scaling is performed.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();

-- ------------------------------------------------------------
-- 1. CHECK INPUTS AND PROTECT OUTPUT
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 4
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'prediction_snapshots_multilabel_v2',
    'hourly_grid_multilabel_v2',
    'ventilation_evidence_multisnapshot_v2',
    'vasoactive_evidence_multisnapshot_v2'
  )
) AS 'One or more required input tables are missing.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name = 'hourly_clinical_support_multilabel_v2'
) AS 'Destination already exists. Nothing was overwritten.';

-- ------------------------------------------------------------
-- 2. CREATE ONE OBSERVATION BOUND PER STAY
-- ------------------------------------------------------------

CREATE TEMP TABLE stay_bounds AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  MIN(icu_intime) AS icu_intime,
  MAX(prediction_time) AS latest_prediction_time,
  MAX(observation_cutoff_hours) AS maximum_cutoff_hours
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.prediction_snapshots_multilabel_v2`
GROUP BY
  subject_id,
  hadm_id,
  stay_id;

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT stay_id)
  FROM stay_bounds
) AS 'Duplicate ICU stay bounds were found.';

-- Create each physical stay/hour only once.
-- Snapshot-specific repetition happens only at the final join.

CREATE TEMP TABLE base_hours AS
SELECT
  b.subject_id,
  b.hadm_id,
  b.stay_id,
  hour_index,

  DATETIME_ADD(
    b.icu_intime,
    INTERVAL hour_index HOUR
  ) AS hour_start,

  DATETIME_ADD(
    b.icu_intime,
    INTERVAL (hour_index + 1) HOUR
  ) AS hour_end

FROM stay_bounds AS b
CROSS JOIN UNNEST(
  GENERATE_ARRAY(0, b.maximum_cutoff_hours - 1)
) AS hour_index;

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT stay_id, hour_index
    FROM base_hours
    GROUP BY stay_id, hour_index
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate base stay/hour rows were found.';

-- ============================================================
-- 3. URINE OUTPUT
-- ============================================================

CREATE TEMP TABLE urine_events AS
SELECT
  b.subject_id,
  b.hadm_id,
  b.stay_id,
  CAST(u.charttime AS DATETIME) AS event_time,

  DIV(
    DATETIME_DIFF(
      CAST(u.charttime AS DATETIME),
      b.icu_intime,
      MICROSECOND
    ),
    3600000000
  ) AS hour_index,

  CAST(u.urineoutput AS FLOAT64) AS urine_output_ml,

  CASE
    WHEN u.urineoutput IS NULL THEN 'MISSING_VALUE'
    WHEN CAST(u.urineoutput AS FLOAT64) < 0
      THEN 'NEGATIVE_VALUE_EXCLUDED_FROM_TOTAL'
    ELSE 'VALID_NONNEGATIVE_VALUE'
  END AS record_quality

FROM `physionet-data.mimiciv_3_1_derived.urine_output` AS u

JOIN stay_bounds AS b
  ON u.stay_id = b.stay_id
 AND CAST(u.charttime AS DATETIME) >= b.icu_intime
 AND CAST(u.charttime AS DATETIME) < b.latest_prediction_time;

ASSERT (
  SELECT COUNTIF(
    urine_output_ml IS NOT NULL
    AND (
      IS_NAN(urine_output_ml)
      OR IS_INF(urine_output_ml)
    )
  ) = 0
  FROM urine_events
) AS 'Non-finite urine-output values were found.';

CREATE TEMP TABLE urine_hourly AS
SELECT
  stay_id,
  hour_index,

  SUM(
    IF(
      record_quality = 'VALID_NONNEGATIVE_VALUE',
      urine_output_ml,
      NULL
    )
  ) AS urine_output_total_ml,

  COUNTIF(
    record_quality = 'VALID_NONNEGATIVE_VALUE'
  ) AS urine_valid_count,

  COUNTIF(
    record_quality = 'NEGATIVE_VALUE_EXCLUDED_FROM_TOTAL'
  ) AS urine_negative_count,

  MIN(IF(
    record_quality = 'VALID_NONNEGATIVE_VALUE',
    event_time,
    NULL
  )) AS first_urine_measurement_time,

  MAX(IF(
    record_quality = 'VALID_NONNEGATIVE_VALUE',
    event_time,
    NULL
  )) AS last_urine_measurement_time

FROM urine_events
GROUP BY stay_id, hour_index;

-- ============================================================
-- 4. GLASGOW COMA SCALE
-- ============================================================

CREATE TEMP TABLE gcs_events AS
SELECT
  b.subject_id,
  b.hadm_id,
  b.stay_id,
  CAST(g.charttime AS DATETIME) AS event_time,

  DIV(
    DATETIME_DIFF(
      CAST(g.charttime AS DATETIME),
      b.icu_intime,
      MICROSECOND
    ),
    3600000000
  ) AS hour_index,

  CAST(g.gcs AS FLOAT64) AS gcs_total,
  CAST(g.gcs_motor AS FLOAT64) AS gcs_motor,
  CAST(g.gcs_verbal AS FLOAT64) AS gcs_verbal,
  CAST(g.gcs_eyes AS FLOAT64) AS gcs_eyes,

  CASE
    WHEN LOWER(CAST(g.gcs_unable AS STRING))
      IN ('1', 'true', 't', 'yes', 'y')
      THEN 1
    ELSE 0
  END AS gcs_unable_flag

FROM `physionet-data.mimiciv_3_1_derived.gcs` AS g

JOIN stay_bounds AS b
  ON g.stay_id = b.stay_id
 AND g.subject_id = b.subject_id
 AND CAST(g.charttime AS DATETIME) >= b.icu_intime
 AND CAST(g.charttime AS DATETIME) < b.latest_prediction_time;

ASSERT (
  SELECT COUNT(*) = 0
  FROM gcs_events AS g
  CROSS JOIN UNNEST([
    g.gcs_total,
    g.gcs_motor,
    g.gcs_verbal,
    g.gcs_eyes
  ]) AS value
  WHERE value IS NOT NULL
    AND (IS_NAN(value) OR IS_INF(value))
) AS 'Non-finite GCS values were found.';

CREATE TEMP TABLE gcs_hourly_core AS
SELECT
  stay_id,
  hour_index,

  MIN(gcs_total) AS gcs_total_min,
  MAX(gcs_unable_flag) AS gcs_unable_flag,
  COUNTIF(
    gcs_total IS NOT NULL
    OR gcs_motor IS NOT NULL
    OR gcs_verbal IS NOT NULL
    OR gcs_eyes IS NOT NULL
  ) AS gcs_measurement_count,

  MIN(event_time) AS first_gcs_measurement_time,
  MAX(event_time) AS last_gcs_measurement_time,

  ARRAY_AGG(
    IF(
      gcs_total IS NOT NULL
      OR gcs_motor IS NOT NULL
      OR gcs_verbal IS NOT NULL
      OR gcs_eyes IS NOT NULL,

      STRUCT(
        event_time,
        gcs_total,
        gcs_motor,
        gcs_verbal,
        gcs_eyes
      ),
      NULL
    )
    IGNORE NULLS
    ORDER BY event_time DESC
    LIMIT 1
  )[SAFE_OFFSET(0)] AS last_gcs

FROM gcs_events
GROUP BY stay_id, hour_index;

CREATE TEMP TABLE gcs_hourly AS
SELECT
  stay_id,
  hour_index,
  gcs_total_min,
  last_gcs.gcs_total AS gcs_total_last,
  last_gcs.gcs_motor AS gcs_motor_last,
  last_gcs.gcs_verbal AS gcs_verbal_last,
  last_gcs.gcs_eyes AS gcs_eyes_last,
  gcs_unable_flag,
  gcs_measurement_count,
  first_gcs_measurement_time,
  last_gcs_measurement_time
FROM gcs_hourly_core;

-- ============================================================
-- 5. OXYGEN DELIVERY
-- ============================================================

CREATE TEMP TABLE oxygen_events AS
SELECT
  b.subject_id,
  b.hadm_id,
  b.stay_id,
  CAST(o.charttime AS DATETIME) AS event_time,

  DIV(
    DATETIME_DIFF(
      CAST(o.charttime AS DATETIME),
      b.icu_intime,
      MICROSECOND
    ),
    3600000000
  ) AS hour_index,

  CAST(o.o2_flow AS FLOAT64) AS oxygen_flow,
  CAST(o.o2_flow_additional AS FLOAT64)
    AS oxygen_flow_additional,

  NULLIF(TRIM(o.o2_delivery_device_1), '')
    AS oxygen_device_1,
  NULLIF(TRIM(o.o2_delivery_device_2), '')
    AS oxygen_device_2,
  NULLIF(TRIM(o.o2_delivery_device_3), '')
    AS oxygen_device_3,
  NULLIF(TRIM(o.o2_delivery_device_4), '')
    AS oxygen_device_4,

  LOWER(
    CONCAT(
      COALESCE(o.o2_delivery_device_1, ''), ' ',
      COALESCE(o.o2_delivery_device_2, ''), ' ',
      COALESCE(o.o2_delivery_device_3, ''), ' ',
      COALESCE(o.o2_delivery_device_4, '')
    )
  ) AS combined_device_text

FROM `physionet-data.mimiciv_3_1_derived.oxygen_delivery` AS o

JOIN stay_bounds AS b
  ON o.stay_id = b.stay_id
 AND o.subject_id = b.subject_id
 AND CAST(o.charttime AS DATETIME) >= b.icu_intime
 AND CAST(o.charttime AS DATETIME) < b.latest_prediction_time;

ASSERT (
  SELECT COUNT(*) = 0
  FROM oxygen_events AS o
  CROSS JOIN UNNEST([
    o.oxygen_flow,
    o.oxygen_flow_additional
  ]) AS value
  WHERE value IS NOT NULL
    AND (IS_NAN(value) OR IS_INF(value))
) AS 'Non-finite oxygen-flow values were found.';

CREATE TEMP TABLE oxygen_hourly_core AS
SELECT
  stay_id,
  hour_index,

  MAX(oxygen_flow) AS oxygen_flow_max,
  MAX(oxygen_flow_additional)
    AS oxygen_flow_additional_max,

  MAX(IF(
    REGEXP_CONTAINS(
      combined_device_text,
      r'high[ -]?flow|hfnc'
    ),
    1,
    0
  )) AS high_flow_flag,

  MAX(IF(
    REGEXP_CONTAINS(
      combined_device_text,
      r'bipap|bi-pap|cpap|non.?invasive'
    ),
    1,
    0
  )) AS niv_device_flag,

  MAX(IF(
    REGEXP_CONTAINS(
      combined_device_text,
      r'endotracheal|tracheostomy|trach|(^| )ett( |$)'
    ),
    1,
    0
  )) AS invasive_airway_device_flag,

  COUNTIF(
    oxygen_flow IS NOT NULL
    OR oxygen_flow_additional IS NOT NULL
    OR oxygen_device_1 IS NOT NULL
    OR oxygen_device_2 IS NOT NULL
    OR oxygen_device_3 IS NOT NULL
    OR oxygen_device_4 IS NOT NULL
  ) AS oxygen_measurement_count,

  MIN(event_time) AS first_oxygen_measurement_time,
  MAX(event_time) AS last_oxygen_measurement_time,

  ARRAY_AGG(
    IF(
      oxygen_device_1 IS NOT NULL
      OR oxygen_device_2 IS NOT NULL
      OR oxygen_device_3 IS NOT NULL
      OR oxygen_device_4 IS NOT NULL,

      STRUCT(
        event_time,
        oxygen_device_1,
        oxygen_device_2,
        oxygen_device_3,
        oxygen_device_4
      ),
      NULL
    )
    IGNORE NULLS
    ORDER BY event_time DESC
    LIMIT 1
  )[SAFE_OFFSET(0)] AS last_device

FROM oxygen_events
GROUP BY stay_id, hour_index;

CREATE TEMP TABLE oxygen_hourly AS
SELECT
  stay_id,
  hour_index,
  oxygen_flow_max,
  oxygen_flow_additional_max,

  COALESCE(
    last_device.oxygen_device_1,
    last_device.oxygen_device_2,
    last_device.oxygen_device_3,
    last_device.oxygen_device_4
  ) AS oxygen_primary_device_last,

  last_device.oxygen_device_2
    AS oxygen_secondary_device_last,

  high_flow_flag,
  niv_device_flag,
  invasive_airway_device_flag,
  oxygen_measurement_count,
  first_oxygen_measurement_time,
  last_oxygen_measurement_time
FROM oxygen_hourly_core;

-- ============================================================
-- 6. VENTILATOR SETTINGS
-- ============================================================

CREATE TEMP TABLE ventilator_setting_events AS
SELECT
  b.subject_id,
  b.hadm_id,
  b.stay_id,
  CAST(v.charttime AS DATETIME) AS event_time,

  DIV(
    DATETIME_DIFF(
      CAST(v.charttime AS DATETIME),
      b.icu_intime,
      MICROSECOND
    ),
    3600000000
  ) AS hour_index,

  CAST(v.respiratory_rate_set AS FLOAT64)
    AS respiratory_rate_set,
  CAST(v.respiratory_rate_total AS FLOAT64)
    AS respiratory_rate_total,
  CAST(v.respiratory_rate_spontaneous AS FLOAT64)
    AS respiratory_rate_spontaneous,
  CAST(v.minute_volume AS FLOAT64)
    AS minute_volume,
  CAST(v.tidal_volume_set AS FLOAT64)
    AS tidal_volume_set,
  CAST(v.tidal_volume_observed AS FLOAT64)
    AS tidal_volume_observed,
  CAST(v.tidal_volume_spontaneous AS FLOAT64)
    AS tidal_volume_spontaneous,
  CAST(v.plateau_pressure AS FLOAT64)
    AS plateau_pressure,
  CAST(v.peep AS FLOAT64) AS peep,
  CAST(v.fio2 AS FLOAT64) AS ventilator_fio2,
  CAST(v.flow_rate AS FLOAT64) AS flow_rate,

  NULLIF(TRIM(v.ventilator_mode), '')
    AS ventilator_mode,
  NULLIF(TRIM(v.ventilator_mode_hamilton), '')
    AS hamilton_mode,
  NULLIF(TRIM(v.ventilator_type), '')
    AS ventilator_type

FROM
  `physionet-data.mimiciv_3_1_derived.ventilator_setting`
  AS v

JOIN stay_bounds AS b
  ON v.stay_id = b.stay_id
 AND v.subject_id = b.subject_id
 AND CAST(v.charttime AS DATETIME) >= b.icu_intime
 AND CAST(v.charttime AS DATETIME) < b.latest_prediction_time;

ASSERT (
  SELECT COUNT(*) = 0
  FROM ventilator_setting_events AS v
  CROSS JOIN UNNEST([
    v.respiratory_rate_set,
    v.respiratory_rate_total,
    v.respiratory_rate_spontaneous,
    v.minute_volume,
    v.tidal_volume_set,
    v.tidal_volume_observed,
    v.tidal_volume_spontaneous,
    v.plateau_pressure,
    v.peep,
    v.ventilator_fio2,
    v.flow_rate
  ]) AS value
  WHERE value IS NOT NULL
    AND (IS_NAN(value) OR IS_INF(value))
) AS 'Non-finite ventilator-setting values were found.';

CREATE TEMP TABLE ventilator_setting_hourly_core AS
SELECT
  stay_id,
  hour_index,

  AVG(respiratory_rate_set)
    AS ventilator_rr_set_mean,
  AVG(respiratory_rate_total)
    AS ventilator_rr_total_mean,
  AVG(respiratory_rate_spontaneous)
    AS ventilator_rr_spontaneous_mean,
  AVG(minute_volume) AS minute_volume_mean,
  AVG(tidal_volume_set) AS tidal_volume_set_mean,
  AVG(tidal_volume_observed)
    AS tidal_volume_observed_mean,
  AVG(tidal_volume_spontaneous)
    AS tidal_volume_spontaneous_mean,
  AVG(plateau_pressure) AS plateau_pressure_mean,
  AVG(peep) AS peep_mean,
  AVG(ventilator_fio2) AS ventilator_fio2_mean,
  AVG(flow_rate) AS ventilator_flow_rate_mean,

  COUNTIF(
    respiratory_rate_set IS NOT NULL
    OR respiratory_rate_total IS NOT NULL
    OR respiratory_rate_spontaneous IS NOT NULL
    OR minute_volume IS NOT NULL
    OR tidal_volume_set IS NOT NULL
    OR tidal_volume_observed IS NOT NULL
    OR tidal_volume_spontaneous IS NOT NULL
    OR plateau_pressure IS NOT NULL
    OR peep IS NOT NULL
    OR ventilator_fio2 IS NOT NULL
    OR flow_rate IS NOT NULL
    OR ventilator_mode IS NOT NULL
    OR hamilton_mode IS NOT NULL
    OR ventilator_type IS NOT NULL
  ) AS ventilator_measurement_count,

  MIN(event_time) AS first_ventilator_measurement_time,
  MAX(event_time) AS last_ventilator_measurement_time,

  ARRAY_AGG(
    IF(
      ventilator_mode IS NOT NULL
      OR hamilton_mode IS NOT NULL
      OR ventilator_type IS NOT NULL,

      STRUCT(
        event_time,
        ventilator_mode,
        hamilton_mode,
        ventilator_type
      ),
      NULL
    )
    IGNORE NULLS
    ORDER BY event_time DESC
    LIMIT 1
  )[SAFE_OFFSET(0)] AS last_mode

FROM ventilator_setting_events
GROUP BY stay_id, hour_index;

CREATE TEMP TABLE ventilator_setting_hourly AS
SELECT
  stay_id,
  hour_index,
  ventilator_rr_set_mean,
  ventilator_rr_total_mean,
  ventilator_rr_spontaneous_mean,
  minute_volume_mean,
  tidal_volume_set_mean,
  tidal_volume_observed_mean,
  tidal_volume_spontaneous_mean,
  plateau_pressure_mean,
  peep_mean,
  ventilator_fio2_mean,
  ventilator_flow_rate_mean,
  last_mode.ventilator_mode AS ventilator_mode_last,
  last_mode.hamilton_mode AS hamilton_mode_last,
  last_mode.ventilator_type AS ventilator_type_last,
  ventilator_measurement_count,
  first_ventilator_measurement_time,
  last_ventilator_measurement_time
FROM ventilator_setting_hourly_core;

-- ============================================================
-- 7. VENTILATION INTERVALS
-- ============================================================

CREATE TEMP TABLE ventilation_intervals AS
SELECT
  e.stay_id,
  e.start_time,
  e.end_time,
  e.ventilation_status
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.ventilation_evidence_multisnapshot_v2`
  AS e
JOIN stay_bounds AS b
  USING (stay_id)
WHERE e.interval_quality = 'VALID_INTERVAL'
  AND e.end_time > b.icu_intime
  AND e.start_time < b.latest_prediction_time;

CREATE TEMP TABLE ventilation_hourly_core AS
SELECT
  h.stay_id,
  h.hour_index,

  MAX(IF(
    v.ventilation_status = 'InvasiveVent',
    1, 0
  )) AS invasive_ventilation_active_flag,

  MAX(IF(
    v.ventilation_status = 'Tracheostomy',
    1, 0
  )) AS tracheostomy_active_flag,

  MAX(IF(
    v.ventilation_status = 'NonInvasiveVent',
    1, 0
  )) AS noninvasive_ventilation_active_flag,

  MAX(IF(
    v.ventilation_status = 'HFNC',
    1, 0
  )) AS hfnc_active_flag,

  MAX(IF(
    v.ventilation_status = 'SupplementalOxygen',
    1, 0
  )) AS supplemental_oxygen_active_flag,

  COUNTIF(v.start_time IS NOT NULL)
    AS ventilation_interval_count,

  ARRAY_AGG(
    IF(
      v.start_time IS NOT NULL,
      STRUCT(
        v.start_time,
        v.ventilation_status
      ),
      NULL
    )
    IGNORE NULLS
    ORDER BY v.start_time DESC
    LIMIT 1
  )[SAFE_OFFSET(0)] AS latest_interval

FROM base_hours AS h
LEFT JOIN ventilation_intervals AS v
  ON h.stay_id = v.stay_id
 AND v.end_time > h.hour_start
 AND v.start_time < h.hour_end
GROUP BY h.stay_id, h.hour_index;

CREATE TEMP TABLE ventilation_hourly AS
SELECT
  stay_id,
  hour_index,
  invasive_ventilation_active_flag,
  tracheostomy_active_flag,
  noninvasive_ventilation_active_flag,
  hfnc_active_flag,
  supplemental_oxygen_active_flag,
  ventilation_interval_count,
  latest_interval.ventilation_status
    AS ventilation_status_last,
  latest_interval.start_time
    AS last_ventilation_interval_start
FROM ventilation_hourly_core;

-- ============================================================
-- 8. VASOACTIVE TREATMENT INTERVALS
--
-- Five drugs define the vasopressor outcome.
-- Dobutamine and milrinone remain treatment predictors.
--
-- The exact raw-record audit showed:
--   one exact medication row per interval,
--   positive finite rates,
--   no rewritten/cancelled/invalid records.
--
-- Paused records retain the preceding positive-rate interval.
-- ============================================================

CREATE TEMP TABLE vasoactive_intervals AS
SELECT
  e.stay_id,
  e.drug,
  e.start_time,
  e.end_time,
  CAST(e.vaso_rate AS FLOAT64) AS vaso_rate
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.vasoactive_evidence_multisnapshot_v2`
  AS e
JOIN stay_bounds AS b
  USING (stay_id)
WHERE e.candidate_positive_infusion IS TRUE
  AND e.end_time > b.icu_intime
  AND e.start_time < b.latest_prediction_time;

CREATE TEMP TABLE vasoactive_hourly AS
SELECT
  h.stay_id,
  h.hour_index,

  COALESCE(MAX(IF(
    v.drug = 'norepinephrine',
    v.vaso_rate,
    NULL
  )), 0.0) AS norepinephrine_max_rate,

  COALESCE(MAX(IF(
    v.drug = 'epinephrine',
    v.vaso_rate,
    NULL
  )), 0.0) AS epinephrine_max_rate,

  COALESCE(MAX(IF(
    v.drug = 'phenylephrine',
    v.vaso_rate,
    NULL
  )), 0.0) AS phenylephrine_max_rate,

  COALESCE(MAX(IF(
    v.drug = 'vasopressin',
    v.vaso_rate,
    NULL
  )), 0.0) AS vasopressin_max_rate,

  COALESCE(MAX(IF(
    v.drug = 'dopamine',
    v.vaso_rate,
    NULL
  )), 0.0) AS dopamine_max_rate,

  COALESCE(MAX(IF(
    v.drug = 'dobutamine',
    v.vaso_rate,
    NULL
  )), 0.0) AS dobutamine_max_rate,

  COALESCE(MAX(IF(
    v.drug = 'milrinone',
    v.vaso_rate,
    NULL
  )), 0.0) AS milrinone_max_rate,

  COUNTIF(
    v.drug IN (
      'norepinephrine',
      'epinephrine',
      'phenylephrine',
      'vasopressin',
      'dopamine'
    )
  ) AS positive_vasopressor_interval_count,

  COUNTIF(
    v.drug IN (
      'dobutamine',
      'milrinone'
    )
  ) AS positive_inotrope_interval_count,

  MAX(IF(
    v.drug IN (
      'norepinephrine',
      'epinephrine',
      'phenylephrine',
      'vasopressin',
      'dopamine'
    ),
    1, 0
  )) AS vasopressor_active_flag,

  MAX(IF(
    v.drug IN (
      'dobutamine',
      'milrinone'
    ),
    1, 0
  )) AS inotrope_active_flag,

  MAX(v.start_time) AS last_vasoactive_interval_start

FROM base_hours AS h
LEFT JOIN vasoactive_intervals AS v
  ON h.stay_id = v.stay_id
 AND v.end_time > h.hour_start
 AND v.start_time < h.hour_end
GROUP BY h.stay_id, h.hour_index;

-- ============================================================
-- 9. ASSEMBLE ONE ROW PER PHYSICAL STAY/HOUR
-- ============================================================

CREATE TEMP TABLE support_base AS
SELECT
  h.subject_id,
  h.hadm_id,
  h.stay_id,
  h.hour_index,

  -- Urine
  u.urine_output_total_ml,
  COALESCE(u.urine_valid_count, 0)
    AS urine_valid_count,
  COALESCE(u.urine_negative_count, 0)
    AS urine_negative_count,
  u.first_urine_measurement_time,
  u.last_urine_measurement_time,

  -- GCS
  g.gcs_total_min,
  g.gcs_total_last,
  g.gcs_motor_last,
  g.gcs_verbal_last,
  g.gcs_eyes_last,
  COALESCE(g.gcs_unable_flag, 0)
    AS gcs_unable_flag,
  COALESCE(g.gcs_measurement_count, 0)
    AS gcs_measurement_count,
  g.first_gcs_measurement_time,
  g.last_gcs_measurement_time,

  -- Oxygen
  o.oxygen_flow_max,
  o.oxygen_flow_additional_max,
  o.oxygen_primary_device_last,
  o.oxygen_secondary_device_last,
  COALESCE(o.high_flow_flag, 0)
    AS high_flow_flag,
  COALESCE(o.niv_device_flag, 0)
    AS niv_device_flag,
  COALESCE(o.invasive_airway_device_flag, 0)
    AS invasive_airway_device_flag,
  COALESCE(o.oxygen_measurement_count, 0)
    AS oxygen_measurement_count,
  o.first_oxygen_measurement_time,
  o.last_oxygen_measurement_time,

  -- Ventilator settings
  vs.ventilator_rr_set_mean,
  vs.ventilator_rr_total_mean,
  vs.ventilator_rr_spontaneous_mean,
  vs.minute_volume_mean,
  vs.tidal_volume_set_mean,
  vs.tidal_volume_observed_mean,
  vs.tidal_volume_spontaneous_mean,
  vs.plateau_pressure_mean,
  vs.peep_mean,
  vs.ventilator_fio2_mean,
  vs.ventilator_flow_rate_mean,
  vs.ventilator_mode_last,
  vs.hamilton_mode_last,
  vs.ventilator_type_last,
  COALESCE(vs.ventilator_measurement_count, 0)
    AS ventilator_measurement_count,
  vs.first_ventilator_measurement_time,
  vs.last_ventilator_measurement_time,

  -- Ventilation state
  vh.invasive_ventilation_active_flag,
  vh.tracheostomy_active_flag,
  vh.noninvasive_ventilation_active_flag,
  vh.hfnc_active_flag,
  vh.supplemental_oxygen_active_flag,
  vh.ventilation_status_last,
  vh.ventilation_interval_count,
  vh.last_ventilation_interval_start,

  -- Vasoactive treatment
  va.norepinephrine_max_rate,
  va.epinephrine_max_rate,
  va.phenylephrine_max_rate,
  va.vasopressin_max_rate,
  va.dopamine_max_rate,
  va.dobutamine_max_rate,
  va.milrinone_max_rate,
  va.positive_vasopressor_interval_count,
  va.positive_inotrope_interval_count,
  va.vasopressor_active_flag,
  va.inotrope_active_flag,
  va.last_vasoactive_interval_start

FROM base_hours AS h

LEFT JOIN urine_hourly AS u
  USING (stay_id, hour_index)

LEFT JOIN gcs_hourly AS g
  USING (stay_id, hour_index)

LEFT JOIN oxygen_hourly AS o
  USING (stay_id, hour_index)

LEFT JOIN ventilator_setting_hourly AS vs
  USING (stay_id, hour_index)

LEFT JOIN ventilation_hourly AS vh
  USING (stay_id, hour_index)

LEFT JOIN vasoactive_hourly AS va
  USING (stay_id, hour_index);

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT CONCAT(
    CAST(stay_id AS STRING),
    ':',
    CAST(hour_index AS STRING)
  ))
  FROM support_base
) AS 'Duplicate physical stay/hour rows were produced.';

-- ============================================================
-- 10. EXPAND TO 12H, 15H AND 18H SNAPSHOTS
-- ============================================================

CREATE TEMP TABLE support_ready AS
SELECT
  grid.subject_id,
  grid.hadm_id,
  grid.stay_id,
  grid.dataset_split,
  grid.observation_cutoff_hours,
  grid.hour_index,

  base.* EXCEPT (
    subject_id,
    hadm_id,
    stay_id,
    hour_index
  )

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
  AS grid

JOIN support_base AS base
  USING (
    subject_id,
    hadm_id,
    stay_id,
    hour_index
  );

ASSERT (
  SELECT COUNT(*) FROM support_ready
) = (
  SELECT COUNT(*)
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
) AS 'Clinical-support output does not match the hourly grid.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT
      stay_id,
      observation_cutoff_hours,
      hour_index
    FROM support_ready
    GROUP BY
      stay_id,
      observation_cutoff_hours,
      hour_index
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate snapshot/hour rows were produced.';

-- ------------------------------------------------------------
-- 11. CHECK CHARTED-MEASUREMENT BOUNDARIES
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 0
  FROM support_ready AS s
  JOIN
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
    AS g
    USING (
      stay_id,
      observation_cutoff_hours,
      hour_index
    )
  WHERE
    s.last_urine_measurement_time >= g.hour_end
    OR s.last_gcs_measurement_time >= g.hour_end
    OR s.last_oxygen_measurement_time >= g.hour_end
    OR s.last_ventilator_measurement_time >= g.hour_end
    OR s.last_urine_measurement_time >= g.prediction_time
    OR s.last_gcs_measurement_time >= g.prediction_time
    OR s.last_oxygen_measurement_time >= g.prediction_time
    OR s.last_ventilator_measurement_time >= g.prediction_time
) AS 'A charted clinical measurement crossed its allowed time boundary.';

-- ------------------------------------------------------------
-- 12. SAVE
-- ------------------------------------------------------------

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_clinical_support_multilabel_v2`
CLUSTER BY
  stay_id,
  observation_cutoff_hours,
  hour_index
AS
SELECT *
FROM support_ready;

-- ------------------------------------------------------------
-- REPORT 1: SOURCE COVERAGE
-- ------------------------------------------------------------

SELECT
  source_group,
  event_or_interval_rows,
  stays
FROM (
  SELECT
    'URINE_OUTPUT' AS source_group,
    COUNT(*) AS event_or_interval_rows,
    COUNT(DISTINCT stay_id) AS stays
  FROM urine_events

  UNION ALL

  SELECT
    'GCS',
    COUNT(*),
    COUNT(DISTINCT stay_id)
  FROM gcs_events

  UNION ALL

  SELECT
    'OXYGEN_DELIVERY',
    COUNT(*),
    COUNT(DISTINCT stay_id)
  FROM oxygen_events

  UNION ALL

  SELECT
    'VENTILATOR_SETTING',
    COUNT(*),
    COUNT(DISTINCT stay_id)
  FROM ventilator_setting_events

  UNION ALL

  SELECT
    'VENTILATION_INTERVAL',
    COUNT(*),
    COUNT(DISTINCT stay_id)
  FROM ventilation_intervals

  UNION ALL

  SELECT
    'VASOACTIVE_INTERVAL',
    COUNT(*),
    COUNT(DISTINCT stay_id)
  FROM vasoactive_intervals
)
ORDER BY source_group;

-- ------------------------------------------------------------
-- REPORT 2: HOURLY COVERAGE
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(*) AS hourly_rows,

  COUNTIF(urine_valid_count > 0)
    AS hours_with_valid_urine,
  COUNTIF(urine_negative_count > 0)
    AS hours_with_negative_urine_record,

  COUNTIF(gcs_measurement_count > 0)
    AS hours_with_gcs,

  COUNTIF(oxygen_measurement_count > 0)
    AS hours_with_oxygen_information,

  COUNTIF(ventilator_measurement_count > 0)
    AS hours_with_ventilator_settings,

  COUNTIF(invasive_ventilation_active_flag = 1)
    AS hours_with_invasive_ventilation,

  COUNTIF(noninvasive_ventilation_active_flag = 1)
    AS hours_with_noninvasive_ventilation,

  COUNTIF(vasopressor_active_flag = 1)
    AS hours_with_vasopressor,

  COUNTIF(inotrope_active_flag = 1)
    AS hours_with_inotrope

FROM support_ready
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ------------------------------------------------------------
-- REPORT 3: INTERVAL-BOUNDARY CHECK
-- ------------------------------------------------------------

SELECT
  COUNTIF(
    last_ventilation_interval_start >= g.prediction_time
  ) AS ventilation_starts_at_or_after_prediction,

  COUNTIF(
    last_vasoactive_interval_start >= g.prediction_time
  ) AS vasoactive_starts_at_or_after_prediction

FROM support_ready AS s
JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
  AS g
USING (
  stay_id,
  observation_cutoff_hours,
  hour_index
);

-- ------------------------------------------------------------
-- COMPLETION
-- ------------------------------------------------------------

SELECT
  'STEP 6C COMPLETED' AS status,
  COUNT(*) AS hourly_rows,
  COUNT(DISTINCT stay_id) AS unique_stays,
  'No imputation, scaling or label changes performed.' AS note,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(),
    started_at,
    SECOND
  ) AS elapsed_seconds
FROM support_ready;