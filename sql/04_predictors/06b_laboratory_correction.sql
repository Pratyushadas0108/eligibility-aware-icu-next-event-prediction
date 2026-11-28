-- ============================================================
-- STEP 6B REPAIR: BLOOD-GAS SPECIMEN CLASSIFICATION
--
-- Creates:
--   laboratory_events_multisnapshot_v2_1
--   hourly_laboratory_multilabel_v2_1
--
-- Uses corrected handling:
--   ART.            -> arterial
--   VEN.            -> venous
--   CENTRAL VENOUS. -> central_venous
--   MIX.            -> mixed
--   all other/null  -> other_bg
--
-- No outcome labels are changed.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();
DECLARE feature_sql STRING;

CREATE TEMP FUNCTION specimen_prefix(specimen STRING)
RETURNS STRING
AS (
  CASE REGEXP_REPLACE(
    UPPER(TRIM(COALESCE(specimen, ''))),
    r'[^A-Z]',
    ''
  )
    WHEN 'ART' THEN 'arterial'
    WHEN 'VEN' THEN 'venous'
    WHEN 'CENTRALVENOUS' THEN 'central_venous'
    WHEN 'MIX' THEN 'mixed'
    ELSE 'other_bg'
  END
);

-- ------------------------------------------------------------
-- 1. CHECK INPUTS AND PROTECT OUTPUTS
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 3
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'laboratory_events_multisnapshot_v2',
    'hourly_grid_multilabel_v2',
    'prediction_snapshots_multilabel_v2'
  )
) AS 'Required input table is missing.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'laboratory_events_multisnapshot_v2_1',
    'hourly_laboratory_multilabel_v2_1'
  )
) AS 'A corrected output table already exists. Stop and inspect it.';

CREATE TEMP TABLE repair_bounds AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  MIN(icu_intime) AS icu_intime,
  MAX(prediction_time) AS latest_prediction_time
FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.prediction_snapshots_multilabel_v2`
GROUP BY subject_id, hadm_id, stay_id;

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT stay_id)
  FROM repair_bounds
) AS 'Duplicate ICU stay bounds found.';

-- ------------------------------------------------------------
-- 2. RELABEL SAVED LABORATORY EVENTS
--
-- Chemistry, CBC and coagulation remain unchanged.
-- Blood gases are moved from the incorrect other_bg grouping
-- to their correct specimen-based groups.
-- P/F ratio is rebuilt from source below.
-- ------------------------------------------------------------

CREATE TEMP TABLE repaired_existing AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  event_time,
  hour_index,

  CASE
    WHEN source_table = 'physionet-data.mimiciv_3_1_derived.bg'
      THEN CONCAT(specimen_prefix(specimen_type), '_bg')
    ELSE feature_group
  END AS feature_group,

  CASE
    WHEN source_table = 'physionet-data.mimiciv_3_1_derived.bg'
      THEN CONCAT(
        specimen_prefix(specimen_type),
        '_',
        REGEXP_REPLACE(
          feature_name,
          r'^(arterial|venous|other_bg)_',
          ''
        )
      )
    ELSE feature_name
  END AS feature_name,

  numeric_value,
  source_specimen_id,
  specimen_type,
  source_table

FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.laboratory_events_multisnapshot_v2`

WHERE NOT (
  source_table = 'physionet-data.mimiciv_3_1_derived.bg'
  AND ENDS_WITH(feature_name, '_pf_ratio')
);

-- ------------------------------------------------------------
-- 3. RECOVER ARTERIAL P/F RATIOS
--
-- Original Step 6B excluded these because ART. did not match ART.
-- ------------------------------------------------------------

CREATE TEMP TABLE recovered_pf AS
SELECT
  b.subject_id,
  b.hadm_id,
  b.stay_id,
  CAST(bg.charttime AS DATETIME) AS event_time,

  DIV(
    DATETIME_DIFF(
      CAST(bg.charttime AS DATETIME),
      b.icu_intime,
      MICROSECOND
    ),
    3600000000
  ) AS hour_index,

  'arterial_bg' AS feature_group,
  'arterial_pf_ratio' AS feature_name,
  CAST(bg.pao2fio2ratio AS FLOAT64) AS numeric_value,
  CAST(NULL AS STRING) AS source_specimen_id,
  bg.specimen AS specimen_type,
  'physionet-data.mimiciv_3_1_derived.bg' AS source_table

FROM `physionet-data.mimiciv_3_1_derived.bg` AS bg

JOIN repair_bounds AS b
  ON bg.subject_id = b.subject_id
 AND bg.hadm_id = b.hadm_id
 AND CAST(bg.charttime AS DATETIME) >= b.icu_intime
 AND CAST(bg.charttime AS DATETIME) < b.latest_prediction_time

WHERE specimen_prefix(bg.specimen) = 'arterial'
  AND bg.pao2fio2ratio IS NOT NULL;

CREATE TEMP TABLE corrected_events AS
SELECT * FROM repaired_existing

UNION ALL

SELECT * FROM recovered_pf;

-- ------------------------------------------------------------
-- 4. FIXED MEASUREMENT FEATURE CATALOG
--
-- 21 chemistry/CBC/coagulation features
-- 45 blood-gas features across five specimen groups
-- 1 arterial P/F ratio
-- Total = 67 measurement features
-- ------------------------------------------------------------

CREATE TEMP TABLE corrected_catalog AS
SELECT feature_name
FROM UNNEST([
  'albumin',
  'aniongap',
  'bicarbonate',
  'bun',
  'calcium',
  'chloride',
  'creatinine',
  'chemistry_glucose',
  'sodium',
  'potassium',
  'hematocrit',
  'hemoglobin',
  'platelet',
  'rbc',
  'rdw',
  'wbc',
  'd_dimer',
  'fibrinogen',
  'inr',
  'pt',
  'ptt'
]) AS feature_name

UNION ALL

SELECT CONCAT(specimen_group, '_', measurement)
FROM UNNEST([
  'arterial',
  'venous',
  'central_venous',
  'mixed',
  'other_bg'
]) AS specimen_group
CROSS JOIN UNNEST([
  'ph',
  'po2',
  'pco2',
  'fio2',
  'fio2_chartevents',
  'base_excess',
  'bicarbonate',
  'lactate',
  'glucose'
]) AS measurement

UNION ALL

SELECT 'arterial_pf_ratio';

ASSERT (
  SELECT
    COUNT(*) = 67
    AND COUNT(DISTINCT feature_name) = 67
  FROM corrected_catalog
) AS 'Corrected laboratory feature catalog is invalid.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM corrected_events AS e
  LEFT JOIN corrected_catalog AS c
    USING (feature_name)
  WHERE c.feature_name IS NULL
) AS 'An event has an unexpected feature name.';

ASSERT (
  SELECT COUNTIF(
    numeric_value IS NULL
    OR IS_NAN(numeric_value)
    OR IS_INF(numeric_value)
  ) = 0
  FROM corrected_events
) AS 'Null or non-finite laboratory values found.';

ASSERT (
  SELECT COUNTIF(feature_name = 'arterial_ph') > 0
    AND COUNTIF(feature_name = 'venous_ph') > 0
    AND COUNTIF(feature_name = 'arterial_pf_ratio') > 0
  FROM corrected_events
) AS 'Expected arterial, venous or arterial P/F values are absent.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM corrected_events AS e
  LEFT JOIN repair_bounds AS b
    USING (stay_id)
  WHERE
    b.stay_id IS NULL
    OR e.event_time IS NULL
    OR e.event_time < b.icu_intime
    OR e.event_time >= b.latest_prediction_time
    OR e.hour_index != DIV(
      DATETIME_DIFF(
        e.event_time,
        b.icu_intime,
        MICROSECOND
      ),
      3600000000
    )
) AS 'Laboratory event falls outside its permitted predictor window.';

SELECT
  'Specimen classification repaired' AS stage,
  (SELECT COUNT(*) FROM repaired_existing) AS reused_measurements,
  (SELECT COUNT(*) FROM recovered_pf) AS recovered_arterial_pf_measurements,
  (SELECT COUNT(*) FROM corrected_events) AS total_measurements,
  TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), started_at, SECOND)
    AS elapsed_seconds;

-- ------------------------------------------------------------
-- 5. AGGREGATE EACH STAY/HOUR/FEATURE
-- ------------------------------------------------------------

CREATE TEMP TABLE corrected_hourly_long AS
SELECT
  stay_id,
  hour_index,
  feature_name,
  AVG(numeric_value) AS hourly_mean,
  COUNT(*) AS measurement_count,
  MIN(event_time) AS first_measurement_time,
  MAX(event_time) AS last_measurement_time
FROM corrected_events
GROUP BY stay_id, hour_index, feature_name;

SET feature_sql = (
  SELECT STRING_AGG(
    FORMAT(
      """
      MAX(IF(feature_name = '%s', hourly_mean, NULL))
        AS `%s_mean`,
      COALESCE(
        MAX(IF(feature_name = '%s', measurement_count, NULL)),
        0
      ) AS `%s_measurement_count`,
      MAX(IF(feature_name = '%s', last_measurement_time, NULL))
        AS `%s_last_measurement_time`
      """,
      feature_name, feature_name,
      feature_name, feature_name,
      feature_name, feature_name
    ),
    ',\n'
    ORDER BY feature_name
  )
  FROM corrected_catalog
);

EXECUTE IMMEDIATE FORMAT(
  """
  CREATE TEMP TABLE corrected_wide AS
  SELECT
    stay_id,
    hour_index,
    MIN(first_measurement_time) AS first_source_charttime,
    MAX(last_measurement_time) AS last_source_charttime,
    %s
  FROM corrected_hourly_long
  GROUP BY stay_id, hour_index
  """,
  feature_sql
);

-- ------------------------------------------------------------
-- 6. EXPAND HOURLY FEATURES TO SNAPSHOTS
-- ------------------------------------------------------------

SET feature_sql = (
  SELECT STRING_AGG(
    FORMAT(
      """
      w.`%s_mean`,
      COALESCE(w.`%s_measurement_count`, 0)
        AS `%s_measurement_count`,
      w.`%s_last_measurement_time`
      """,
      feature_name,
      feature_name, feature_name,
      feature_name
    ),
    ',\n'
    ORDER BY feature_name
  )
  FROM corrected_catalog
);

EXECUTE IMMEDIATE FORMAT(
  """
  CREATE TEMP TABLE corrected_hourly AS
  SELECT
    g.subject_id,
    g.stay_id,
    g.dataset_split,
    g.observation_cutoff_hours,
    g.hour_index,
    w.first_source_charttime,
    w.last_source_charttime,
    %s
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2` AS g
  LEFT JOIN corrected_wide AS w
    ON g.stay_id = w.stay_id
   AND g.hour_index = w.hour_index
  """,
  feature_sql
);

-- ------------------------------------------------------------
-- 7. VALIDATE HOURLY OUTPUT
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) FROM corrected_hourly
) = (
  SELECT COUNT(*)
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
) AS 'Corrected laboratory rows do not match the hourly grid.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT
      stay_id,
      observation_cutoff_hours,
      hour_index
    FROM corrected_hourly
    GROUP BY stay_id, observation_cutoff_hours, hour_index
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate corrected laboratory rows found.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM corrected_hourly AS l
  JOIN `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2` AS g
    USING (stay_id, observation_cutoff_hours, hour_index)
  WHERE
    l.first_source_charttime < g.hour_start
    OR l.last_source_charttime >= g.hour_end
    OR l.last_source_charttime >= g.prediction_time
) AS 'Corrected laboratory measurement crossed an hourly boundary.';

-- ------------------------------------------------------------
-- 8. SAVE CORRECTED OUTPUTS
-- ------------------------------------------------------------

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.laboratory_events_multisnapshot_v2_1`
CLUSTER BY stay_id, feature_name, event_time
AS
SELECT *
FROM corrected_events;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_laboratory_multilabel_v2_1`
CLUSTER BY stay_id, observation_cutoff_hours, hour_index
AS
SELECT *
FROM corrected_hourly;

-- ------------------------------------------------------------
-- REPORT 1: CORRECTED SPECIMEN GROUPS
-- ------------------------------------------------------------

SELECT
  COALESCE(specimen_type, '__NULL__') AS raw_specimen_type,
  feature_group,
  COUNT(*) AS numeric_measurement_rows,
  COUNT(DISTINCT stay_id) AS stays
FROM corrected_events
WHERE source_table = 'physionet-data.mimiciv_3_1_derived.bg'
GROUP BY specimen_type, feature_group
ORDER BY numeric_measurement_rows DESC;

-- ------------------------------------------------------------
-- REPORT 2: HOURLY BLOOD-GAS AVAILABILITY
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(*) AS hourly_rows,
  COUNTIF(arterial_ph_mean IS NOT NULL) AS hours_with_arterial_ph,
  COUNTIF(venous_ph_mean IS NOT NULL) AS hours_with_venous_ph,
  COUNTIF(central_venous_ph_mean IS NOT NULL)
    AS hours_with_central_venous_ph,
  COUNTIF(mixed_ph_mean IS NOT NULL) AS hours_with_mixed_ph,
  COUNTIF(other_bg_ph_mean IS NOT NULL) AS hours_with_other_ph,
  COUNTIF(arterial_pf_ratio_mean IS NOT NULL)
    AS hours_with_arterial_pf_ratio
FROM corrected_hourly
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ------------------------------------------------------------
-- REPORT 3: IDENTICAL MEASUREMENT CHECK
-- Empty output means no identical groups were detected.
-- ------------------------------------------------------------

SELECT
  source_table,
  COUNT(*) AS identical_measurement_groups,
  SUM(group_rows - 1) AS additional_identical_rows
FROM (
  SELECT
    source_table,
    stay_id,
    event_time,
    feature_name,
    numeric_value,
    source_specimen_id,
    specimen_type,
    COUNT(*) AS group_rows
  FROM corrected_events
  GROUP BY
    source_table,
    stay_id,
    event_time,
    feature_name,
    numeric_value,
    source_specimen_id,
    specimen_type
  HAVING COUNT(*) > 1
)
GROUP BY source_table
ORDER BY source_table;

SELECT
  'STEP 6B REPAIR COMPLETED' AS status,
  (SELECT COUNT(*) FROM corrected_hourly) AS hourly_rows,
  (SELECT COUNT(*) FROM corrected_catalog) AS measurement_features,
  'Use _v2_1 laboratory tables in all future steps.' AS note,
  TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), started_at, SECOND)
    AS elapsed_seconds;