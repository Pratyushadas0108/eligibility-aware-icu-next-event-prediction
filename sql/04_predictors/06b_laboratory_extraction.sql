-- ============================================================
-- STEP 6B: LABORATORY EVENT AND HOURLY FEATURE EXTRACTION
--
-- Sources:
--   chemistry
--   complete_blood_count
--   coagulation
--   bg
--
-- Clinical-time restriction:
--   icu_intime <= charttime < prediction_time
--
-- IMPORTANT:
-- These derived sources expose clinical charttime.
-- Result availability/storetime is not verified in this step.
--
-- Laboratory linkage requires matching subject_id and hadm_id.
-- Rows without a matching admission are not assigned by guess.
--
-- No existing permanent tables are modified.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();
DECLARE aggregation_sql STRING;

-- ------------------------------------------------------------
-- 1. PREREQUISITES AND DESTINATION PROTECTION
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 2
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'prediction_snapshots_multilabel_v2',
    'hourly_grid_multilabel_v2'
  )
) AS 'Required snapshot or hourly grid table is missing.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'laboratory_events_multisnapshot_v2',
    'hourly_laboratory_multilabel_v2'
  )
) AS 'A laboratory output already exists. Nothing was overwritten.';

CREATE TEMP TABLE lab_bounds AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  MIN(icu_intime) AS icu_intime,
  MAX(prediction_time) AS latest_prediction_time
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.prediction_snapshots_multilabel_v2`
GROUP BY subject_id, hadm_id, stay_id;

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT stay_id)
  FROM lab_bounds
) AS 'Laboratory extraction bounds contain duplicate ICU stays.';

-- ------------------------------------------------------------
-- 2. DEFINE A FIXED FEATURE CATALOG
--
-- The catalog is independent of TRAIN/VALIDATION/TEST values.
-- It also preserves columns that have no measurements.
--
-- Blood-gas grouping:
-- ART -> arterial
-- VEN -> venous
-- Everything else -> other/unspecified, preserving raw specimen.
-- ------------------------------------------------------------

CREATE TEMP TABLE lab_feature_catalog AS
SELECT
  'chemistry' AS feature_group,
  feature_name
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
  'potassium'
]) AS feature_name

UNION ALL

SELECT 'cbc', feature_name
FROM UNNEST([
  'hematocrit',
  'hemoglobin',
  'platelet',
  'rbc',
  'rdw',
  'wbc'
]) AS feature_name

UNION ALL

SELECT 'coagulation', feature_name
FROM UNNEST([
  'd_dimer',
  'fibrinogen',
  'inr',
  'pt',
  'ptt'
]) AS feature_name

UNION ALL

SELECT
  CONCAT(blood_type, '_bg'),
  CONCAT(blood_type, '_', measurement)
FROM UNNEST([
  'arterial',
  'venous',
  'other_bg'
]) AS blood_type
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

-- P/F ratio is retained only for arterial specimens.
SELECT 'arterial_bg', 'arterial_pf_ratio';

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT feature_name)
  FROM lab_feature_catalog
) AS 'Duplicate laboratory feature names were defined.';

-- ------------------------------------------------------------
-- 3. EXTRACT OBSERVATION-WINDOW MEASUREMENTS
--
-- Every source appears once in this UNION ALL.
-- Each numeric measurement becomes one long-format event.
--
-- numeric_value is the source value; no unit conversion,
-- plausibility clipping or outlier removal is applied.
-- ------------------------------------------------------------

CREATE TEMP TABLE laboratory_events_ready AS
WITH extracted AS (

  -- CHEMISTRY
  SELECT
    b.subject_id,
    b.hadm_id,
    b.stay_id,
    b.icu_intime,
    CAST(c.charttime AS DATETIME) AS event_time,
    'chemistry' AS feature_group,
    m.feature_name,
    m.numeric_value,
    CAST(c.specimen_id AS STRING) AS source_specimen_id,
    CAST(NULL AS STRING) AS specimen_type,
    'physionet-data.mimiciv_3_1_derived.chemistry'
      AS source_table

  FROM `physionet-data.mimiciv_3_1_derived.chemistry` AS c
  JOIN lab_bounds AS b
    ON c.subject_id = b.subject_id
   AND c.hadm_id = b.hadm_id
   AND CAST(c.charttime AS DATETIME) >= b.icu_intime
   AND CAST(c.charttime AS DATETIME) < b.latest_prediction_time

  CROSS JOIN UNNEST([
    STRUCT('albumin' AS feature_name,
           CAST(c.albumin AS FLOAT64) AS numeric_value),
    STRUCT('aniongap', CAST(c.aniongap AS FLOAT64)),
    STRUCT('bicarbonate', CAST(c.bicarbonate AS FLOAT64)),
    STRUCT('bun', CAST(c.bun AS FLOAT64)),
    STRUCT('calcium', CAST(c.calcium AS FLOAT64)),
    STRUCT('chloride', CAST(c.chloride AS FLOAT64)),
    STRUCT('creatinine', CAST(c.creatinine AS FLOAT64)),
    STRUCT('chemistry_glucose', CAST(c.glucose AS FLOAT64)),
    STRUCT('sodium', CAST(c.sodium AS FLOAT64)),
    STRUCT('potassium', CAST(c.potassium AS FLOAT64))
  ]) AS m

  UNION ALL

  -- COMPLETE BLOOD COUNT
  SELECT
    b.subject_id,
    b.hadm_id,
    b.stay_id,
    b.icu_intime,
    CAST(c.charttime AS DATETIME),
    'cbc',
    m.feature_name,
    m.numeric_value,
    CAST(c.specimen_id AS STRING),
    CAST(NULL AS STRING),
    'physionet-data.mimiciv_3_1_derived.complete_blood_count'

  FROM
    `physionet-data.mimiciv_3_1_derived.complete_blood_count` AS c
  JOIN lab_bounds AS b
    ON c.subject_id = b.subject_id
   AND c.hadm_id = b.hadm_id
   AND CAST(c.charttime AS DATETIME) >= b.icu_intime
   AND CAST(c.charttime AS DATETIME) < b.latest_prediction_time

  CROSS JOIN UNNEST([
    STRUCT('hematocrit' AS feature_name,
           CAST(c.hematocrit AS FLOAT64) AS numeric_value),
    STRUCT('hemoglobin', CAST(c.hemoglobin AS FLOAT64)),
    STRUCT('platelet', CAST(c.platelet AS FLOAT64)),
    STRUCT('rbc', CAST(c.rbc AS FLOAT64)),
    STRUCT('rdw', CAST(c.rdw AS FLOAT64)),
    STRUCT('wbc', CAST(c.wbc AS FLOAT64))
  ]) AS m

  UNION ALL

  -- COAGULATION
  SELECT
    b.subject_id,
    b.hadm_id,
    b.stay_id,
    b.icu_intime,
    CAST(c.charttime AS DATETIME),
    'coagulation',
    m.feature_name,
    m.numeric_value,
    CAST(c.specimen_id AS STRING),
    CAST(NULL AS STRING),
    'physionet-data.mimiciv_3_1_derived.coagulation'

  FROM `physionet-data.mimiciv_3_1_derived.coagulation` AS c
  JOIN lab_bounds AS b
    ON c.subject_id = b.subject_id
   AND c.hadm_id = b.hadm_id
   AND CAST(c.charttime AS DATETIME) >= b.icu_intime
   AND CAST(c.charttime AS DATETIME) < b.latest_prediction_time

  CROSS JOIN UNNEST([
    STRUCT('d_dimer' AS feature_name,
           CAST(c.d_dimer AS FLOAT64) AS numeric_value),
    STRUCT('fibrinogen', CAST(c.fibrinogen AS FLOAT64)),
    STRUCT('inr', CAST(c.inr AS FLOAT64)),
    STRUCT('pt', CAST(c.pt AS FLOAT64)),
    STRUCT('ptt', CAST(c.ptt AS FLOAT64))
  ]) AS m

  UNION ALL

  -- BLOOD GAS
  SELECT
    b.subject_id,
    b.hadm_id,
    b.stay_id,
    b.icu_intime,
    CAST(c.charttime AS DATETIME),

    CASE UPPER(TRIM(c.specimen))
      WHEN 'ART' THEN 'arterial_bg'
      WHEN 'VEN' THEN 'venous_bg'
      ELSE 'other_bg_bg'
    END,

    CONCAT(
      CASE UPPER(TRIM(c.specimen))
        WHEN 'ART' THEN 'arterial'
        WHEN 'VEN' THEN 'venous'
        ELSE 'other_bg'
      END,
      '_',
      m.measurement
    ),

    m.numeric_value,
    CAST(NULL AS STRING),
    c.specimen,
    'physionet-data.mimiciv_3_1_derived.bg'

  FROM `physionet-data.mimiciv_3_1_derived.bg` AS c
  JOIN lab_bounds AS b
    ON c.subject_id = b.subject_id
   AND c.hadm_id = b.hadm_id
   AND CAST(c.charttime AS DATETIME) >= b.icu_intime
   AND CAST(c.charttime AS DATETIME) < b.latest_prediction_time

  CROSS JOIN UNNEST([
    STRUCT('ph' AS measurement,
           CAST(c.ph AS FLOAT64) AS numeric_value),
    STRUCT('po2', CAST(c.po2 AS FLOAT64)),
    STRUCT('pco2', CAST(c.pco2 AS FLOAT64)),
    STRUCT('fio2', CAST(c.fio2 AS FLOAT64)),
    STRUCT('fio2_chartevents', CAST(c.fio2_chartevents AS FLOAT64)),
    STRUCT('base_excess', CAST(c.baseexcess AS FLOAT64)),
    STRUCT('bicarbonate', CAST(c.bicarbonate AS FLOAT64)),
    STRUCT('lactate', CAST(c.lactate AS FLOAT64)),
    STRUCT('glucose', CAST(c.glucose AS FLOAT64)),
    STRUCT('pf_ratio', CAST(c.pao2fio2ratio AS FLOAT64))
  ]) AS m

  WHERE
    m.measurement != 'pf_ratio'
    OR UPPER(TRIM(c.specimen)) = 'ART'
)

SELECT
  subject_id,
  hadm_id,
  stay_id,
  event_time,

  DIV(
    DATETIME_DIFF(event_time, icu_intime, MICROSECOND),
    3600000000
  ) AS hour_index,

  feature_group,
  feature_name,
  numeric_value,
  source_specimen_id,
  specimen_type,
  source_table

FROM extracted
WHERE numeric_value IS NOT NULL;

-- ------------------------------------------------------------
-- 4. EVENT VALIDATION
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) > 0
  FROM laboratory_events_ready
) AS 'No laboratory measurements matched the observation windows.';

ASSERT (
  SELECT COUNTIF(
    IS_NAN(numeric_value)
    OR IS_INF(numeric_value)
  ) = 0
  FROM laboratory_events_ready
) AS 'Non-finite laboratory values were found.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM laboratory_events_ready AS e
  LEFT JOIN lab_feature_catalog AS f
    USING (feature_name)
  WHERE f.feature_name IS NULL
) AS 'An extracted measurement is missing from the feature catalog.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM laboratory_events_ready AS e
  JOIN lab_bounds AS b
    USING (stay_id)
  WHERE
    e.event_time < b.icu_intime
    OR e.event_time >= b.latest_prediction_time
    OR e.hour_index < 0
    OR e.hour_index >= 18
) AS 'A laboratory event is outside its permitted observation window.';

SELECT
  'Laboratory event extraction completed' AS stage,
  COUNT(*) AS numeric_measurement_rows,
  COUNT(DISTINCT stay_id) AS stays_with_laboratory_measurements,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(), started_at, SECOND
  ) AS elapsed_seconds
FROM laboratory_events_ready;

-- ------------------------------------------------------------
-- 5. AGGREGATE EACH STAY/HOUR/FEATURE ONCE
--
-- Counts represent non-null source measurement rows.
-- Multiple measurements in an hour contribute to the mean.
-- Duplicate source measurements are reported later, not
-- silently removed.
-- ------------------------------------------------------------

CREATE TEMP TABLE laboratory_hourly_long AS
SELECT
  stay_id,
  hour_index,
  feature_name,

  AVG(numeric_value) AS hourly_mean,
  COUNT(*) AS measurement_count,
  MIN(event_time) AS first_measurement_time,
  MAX(event_time) AS last_measurement_time

FROM laboratory_events_ready
GROUP BY stay_id, hour_index, feature_name;

-- ------------------------------------------------------------
-- 6. BUILD CONSISTENT WIDE HOURLY FEATURES
--
-- For every catalog feature, create:
--   feature_mean
--   feature_measurement_count
--   feature_last_measurement_time
--
-- Last-measurement timestamps are audit metadata. They will
-- later support time-gap calculation, not direct model input.
-- ------------------------------------------------------------

SET aggregation_sql = (
  SELECT STRING_AGG(
    FORMAT(
      """
      MAX(IF(l.feature_name = '%s', l.hourly_mean, NULL))
        AS `%s_mean`,
      COALESCE(
        MAX(IF(l.feature_name = '%s', l.measurement_count, NULL)),
        0
      ) AS `%s_measurement_count`,
      MAX(IF(l.feature_name = '%s', l.last_measurement_time, NULL))
        AS `%s_last_measurement_time`
      """,
      feature_name, feature_name,
      feature_name, feature_name,
      feature_name, feature_name
    ),
    ',\n'
    ORDER BY feature_name
  )
  FROM lab_feature_catalog
);

EXECUTE IMMEDIATE FORMAT(
  """
  CREATE TEMP TABLE laboratory_wide AS
  SELECT
    l.stay_id,
    l.hour_index,
    MIN(l.first_measurement_time) AS first_source_charttime,
    MAX(l.last_measurement_time) AS last_source_charttime,
    %s
  FROM laboratory_hourly_long AS l
  GROUP BY l.stay_id, l.hour_index
  """,
  aggregation_sql
);

-- Build the final snapshot table directly from the catalog
-- so measurement counts become zero even for hours with no labs.

SET aggregation_sql = (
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
  FROM lab_feature_catalog
);

EXECUTE IMMEDIATE FORMAT(
  """
  CREATE TEMP TABLE laboratory_ready AS
  SELECT
    g.subject_id,
    g.stay_id,
    g.dataset_split,
    g.observation_cutoff_hours,
    g.hour_index,
    w.first_source_charttime,
    w.last_source_charttime,
    %s
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
    AS g
  LEFT JOIN laboratory_wide AS w
    ON g.stay_id = w.stay_id
   AND g.hour_index = w.hour_index
  """,
  aggregation_sql
);

-- ------------------------------------------------------------
-- 7. VALIDATE SNAPSHOT EXPANSION AND TIME BOUNDARIES
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) FROM laboratory_ready
) = (
  SELECT COUNT(*)
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
) AS 'Laboratory output row count differs from the hourly grid.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT
      stay_id,
      observation_cutoff_hours,
      hour_index
    FROM laboratory_ready
    GROUP BY stay_id, observation_cutoff_hours, hour_index
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate stay/cutoff/hour laboratory rows were found.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM laboratory_ready AS l
  JOIN
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
    AS g
    USING (stay_id, observation_cutoff_hours, hour_index)
  WHERE
    l.first_source_charttime < g.hour_start
    OR l.last_source_charttime >= g.hour_end
    OR l.last_source_charttime >= g.prediction_time
) AS 'A laboratory measurement crossed an hourly or prediction boundary.';

-- ------------------------------------------------------------
-- 8. SAVE BOTH OUTPUTS
--
-- The event table stores each extracted measurement once.
-- A later step will attach individual snapshot membership.
-- ------------------------------------------------------------

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.laboratory_events_multisnapshot_v2`
CLUSTER BY stay_id, feature_name, event_time
AS
SELECT *
FROM laboratory_events_ready;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_laboratory_multilabel_v2`
CLUSTER BY stay_id, observation_cutoff_hours, hour_index
AS
SELECT *
FROM laboratory_ready;

-- ------------------------------------------------------------
-- REPORT 1: SOURCE COVERAGE
-- ------------------------------------------------------------

SELECT
  feature_group,
  COUNT(*) AS numeric_measurement_rows,
  COUNT(DISTINCT stay_id) AS stays,
  COUNT(DISTINCT feature_name) AS features_with_measurements
FROM laboratory_events_ready
GROUP BY feature_group
ORDER BY feature_group;

-- ------------------------------------------------------------
-- REPORT 2: BLOOD-GAS SPECIMEN CATEGORIES
--
-- Counts are numeric measurements, not unique specimens.
-- Raw specimen strings are preserved for interpretation.
-- ------------------------------------------------------------

SELECT
  COALESCE(specimen_type, '__NULL__') AS raw_specimen_type,
  feature_group,
  COUNT(*) AS numeric_measurement_rows,
  COUNT(DISTINCT stay_id) AS stays
FROM laboratory_events_ready
WHERE source_table = 'physionet-data.mimiciv_3_1_derived.bg'
GROUP BY specimen_type, feature_group
ORDER BY numeric_measurement_rows DESC;

-- ------------------------------------------------------------
-- REPORT 3: HOURLY OUTPUT COVERAGE
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(DISTINCT stay_id) AS stays,
  COUNT(*) AS hourly_rows,

  COUNTIF(last_source_charttime IS NULL)
    AS hours_without_selected_laboratory_measurements,

  COUNTIF(creatinine_mean IS NULL) AS missing_creatinine,
  COUNTIF(hemoglobin_mean IS NULL) AS missing_hemoglobin,
  COUNTIF(inr_mean IS NULL) AS missing_inr,
  COUNTIF(arterial_ph_mean IS NULL) AS missing_arterial_ph,
  COUNTIF(venous_ph_mean IS NULL) AS missing_venous_ph

FROM laboratory_ready
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ------------------------------------------------------------
-- REPORT 4: POTENTIAL DUPLICATE MEASUREMENTS
--
-- Identical records may reflect duplication or separate source
-- records. This report does not automatically remove them.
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
  FROM laboratory_events_ready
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

-- ------------------------------------------------------------
-- 9. COMPLETION
-- ------------------------------------------------------------

SELECT
  'STEP 6B COMPLETED: LABORATORY EVENTS AND HOURLY FEATURES SAVED'
    AS status,

  (SELECT COUNT(*) FROM laboratory_ready) AS hourly_rows,
  (SELECT COUNT(*) FROM lab_feature_catalog)
    AS laboratory_measurement_features,

  'No imputation, scaling or outcome-label changes.'
    AS note,

  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(), started_at, SECOND
  ) AS elapsed_seconds;