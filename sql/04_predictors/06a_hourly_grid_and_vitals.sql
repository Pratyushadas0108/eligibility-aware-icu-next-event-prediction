-- ============================================================
-- STEP 6A: HOURLY GRID AND VITAL-SIGN FEATURES
--
-- Creates:
--   hourly_grid_multilabel_v2
--   hourly_vitals_multilabel_v2
--
-- Existing cohort, labels and evidence remain unchanged.
--
-- Predictor intervals:
--   [hour_start, hour_end)
--   All measurements must occur before prediction_time.
--
-- This step uses clinical charttime.
-- It does not yet verify when a measurement became available
-- in the electronic record (storetime).
--
-- No imputation, forward filling or scaling is applied here.
-- Missing measurements remain NULL.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();

-- ------------------------------------------------------------
-- 1. CHECK PREREQUISITES AND PROTECT DESTINATIONS
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 1
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name = 'prediction_snapshots_multilabel_v2'
) AS 'The saved prediction snapshot table is missing.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'hourly_grid_multilabel_v2',
    'hourly_vitals_multilabel_v2'
  )
) AS 'An output table already exists. Stop and inspect it; nothing was overwritten.';

-- Select only metadata required to construct observation windows.
-- Do not carry outcome labels, mortality or discharge fields into
-- the predictor construction table.

CREATE TEMP TABLE snapshots AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  dataset_split,
  observation_cutoff_hours,
  icu_intime,
  prediction_time
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.prediction_snapshots_multilabel_v2`;

ASSERT (
  SELECT COUNT(*) > 0
  FROM snapshots
) AS 'The snapshot table is empty.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT stay_id, observation_cutoff_hours
    FROM snapshots
    GROUP BY stay_id, observation_cutoff_hours
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate stay/cutoff snapshots were found.';

ASSERT (
  SELECT COUNTIF(
    subject_id IS NULL
    OR hadm_id IS NULL
    OR stay_id IS NULL
    OR dataset_split IS NULL
    OR dataset_split NOT IN ('TRAIN', 'VALIDATION', 'TEST')
    OR observation_cutoff_hours IS NULL
    OR observation_cutoff_hours NOT IN (12, 15, 18)
    OR icu_intime IS NULL
    OR prediction_time IS NULL
    OR prediction_time != DATETIME_ADD(
      icu_intime,
      INTERVAL observation_cutoff_hours HOUR
    )
  ) = 0
  FROM snapshots
) AS 'Invalid snapshot identifiers, split or prediction times.';

-- ------------------------------------------------------------
-- 2. GENERATE THE HOURLY GRID
-- ------------------------------------------------------------

CREATE TEMP TABLE grid_ready AS
SELECT
  s.subject_id,
  s.hadm_id,
  s.stay_id,
  s.dataset_split,
  s.observation_cutoff_hours,
  h AS hour_index,

  DATETIME_ADD(
    s.icu_intime,
    INTERVAL h HOUR
  ) AS hour_start,

  DATETIME_ADD(
    s.icu_intime,
    INTERVAL (h + 1) HOUR
  ) AS hour_end,

  s.icu_intime,
  s.prediction_time

FROM snapshots AS s
CROSS JOIN UNNEST(
  GENERATE_ARRAY(0, s.observation_cutoff_hours - 1)
) AS h;

ASSERT (
  SELECT COUNT(*) FROM grid_ready
) = (
  SELECT SUM(observation_cutoff_hours) FROM snapshots
) AS 'Hourly grid count does not match the expected number of hours.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT
      stay_id,
      observation_cutoff_hours
    FROM grid_ready
    GROUP BY stay_id, observation_cutoff_hours
    HAVING
      COUNT(*) != observation_cutoff_hours
      OR MIN(hour_index) != 0
      OR MAX(hour_index) != observation_cutoff_hours - 1
      OR COUNT(DISTINCT hour_index) != observation_cutoff_hours
  )
) AS 'One or more snapshots have missing or duplicate hours.';

ASSERT (
  SELECT COUNTIF(
    hour_start < icu_intime
    OR hour_end > prediction_time
    OR hour_start >= hour_end
  ) = 0
  FROM grid_ready
) AS 'An hourly interval extends outside its predictor window.';

-- ------------------------------------------------------------
-- 3. CREATE ONE OBSERVATION BOUND PER STAY
--
-- Read vitals only up to the latest retained snapshot.
-- Aggregate each stay/hour once, then reuse across snapshots.
-- ------------------------------------------------------------

CREATE TEMP TABLE stay_bounds AS
SELECT
  subject_id,
  stay_id,
  MIN(icu_intime) AS icu_intime,
  MAX(prediction_time) AS latest_prediction_time
FROM snapshots
GROUP BY subject_id, stay_id;

CREATE TEMP TABLE vital_events AS
SELECT
  b.subject_id,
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

  v.heart_rate,
  v.sbp,
  v.dbp,
  v.mbp,
  v.resp_rate,
  v.temperature,
  v.spo2,
  v.glucose

FROM `physionet-data.mimiciv_3_1_derived.vitalsign` AS v
JOIN stay_bounds AS b
  ON v.stay_id = b.stay_id
 AND v.subject_id = b.subject_id
 AND CAST(v.charttime AS DATETIME) >= b.icu_intime
 AND CAST(v.charttime AS DATETIME) < b.latest_prediction_time;

-- Check numerical integrity without silently deleting values.
-- Clinical plausibility and unit checks are separate checks.

ASSERT (
  SELECT COUNT(*) = 0
  FROM vital_events AS v
  CROSS JOIN UNNEST([
    CAST(v.heart_rate AS FLOAT64),
    CAST(v.sbp AS FLOAT64),
    CAST(v.dbp AS FLOAT64),
    CAST(v.mbp AS FLOAT64),
    CAST(v.resp_rate AS FLOAT64),
    CAST(v.temperature AS FLOAT64),
    CAST(v.spo2 AS FLOAT64),
    CAST(v.glucose AS FLOAT64)
  ]) AS value
  WHERE IS_NAN(value) OR IS_INF(value)
) AS 'Non-finite source vital values were found.';

SELECT
  'Vital events loaded once' AS stage,
  COUNT(*) AS source_event_rows,
  COUNT(DISTINCT stay_id) AS stays_with_vital_events,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(), started_at, SECOND
  ) AS elapsed_seconds
FROM vital_events;

-- ------------------------------------------------------------
-- 4. AGGREGATE EACH STAY/HOUR ONCE
--
-- Measurement counts refer to non-null measurements.
-- vital_measurement_count counts source rows containing at
-- least one selected measurement.
-- ------------------------------------------------------------

CREATE TEMP TABLE vital_hourly AS
SELECT
  stay_id,
  hour_index,

  AVG(heart_rate) AS heart_rate_mean,
  MIN(heart_rate) AS heart_rate_min,
  MAX(heart_rate) AS heart_rate_max,
  AVG(sbp) AS sbp_mean,
  AVG(dbp) AS dbp_mean,
  AVG(mbp) AS mbp_mean,
  AVG(resp_rate) AS resp_rate_mean,
  AVG(temperature) AS temperature_mean,
  AVG(spo2) AS spo2_mean,
  AVG(glucose) AS bedside_glucose_mean,

  COUNT(heart_rate) AS heart_rate_measurement_count,
  COUNT(sbp) AS sbp_measurement_count,
  COUNT(dbp) AS dbp_measurement_count,
  COUNT(mbp) AS mbp_measurement_count,
  COUNT(resp_rate) AS resp_rate_measurement_count,
  COUNT(temperature) AS temperature_measurement_count,
  COUNT(spo2) AS spo2_measurement_count,
  COUNT(glucose) AS bedside_glucose_measurement_count,

  COUNTIF(
    heart_rate IS NOT NULL
    OR sbp IS NOT NULL
    OR dbp IS NOT NULL
    OR mbp IS NOT NULL
    OR resp_rate IS NOT NULL
    OR temperature IS NOT NULL
    OR spo2 IS NOT NULL
    OR glucose IS NOT NULL
  ) AS vital_measurement_count,

  MIN(event_time) AS first_source_charttime,
  MAX(event_time) AS last_source_charttime,

  MAX(IF(
    heart_rate IS NOT NULL
    OR sbp IS NOT NULL
    OR dbp IS NOT NULL
    OR mbp IS NOT NULL
    OR resp_rate IS NOT NULL
    OR temperature IS NOT NULL
    OR spo2 IS NOT NULL
    OR glucose IS NOT NULL,
    event_time,
    NULL
  )) AS last_vital_measurement_time

FROM vital_events
GROUP BY stay_id, hour_index;

-- ------------------------------------------------------------
-- 5. ATTACH HOURLY FEATURES TO ALL SNAPSHOTS
--
-- Zero measurement count means no recorded measurement.
-- It does not mean a biological value of zero.
-- Source timestamps are audit metadata, not model predictors.
-- ------------------------------------------------------------

CREATE TEMP TABLE vitals_ready AS
SELECT
  g.subject_id,
  g.stay_id,
  g.dataset_split,
  g.observation_cutoff_hours,
  g.hour_index,

  v.heart_rate_mean,
  v.heart_rate_min,
  v.heart_rate_max,
  v.sbp_mean,
  v.dbp_mean,
  v.mbp_mean,
  v.resp_rate_mean,
  v.temperature_mean,
  v.spo2_mean,
  v.bedside_glucose_mean,

  COALESCE(v.heart_rate_measurement_count, 0)
    AS heart_rate_measurement_count,
  COALESCE(v.sbp_measurement_count, 0)
    AS sbp_measurement_count,
  COALESCE(v.dbp_measurement_count, 0)
    AS dbp_measurement_count,
  COALESCE(v.mbp_measurement_count, 0)
    AS mbp_measurement_count,
  COALESCE(v.resp_rate_measurement_count, 0)
    AS resp_rate_measurement_count,
  COALESCE(v.temperature_measurement_count, 0)
    AS temperature_measurement_count,
  COALESCE(v.spo2_measurement_count, 0)
    AS spo2_measurement_count,
  COALESCE(v.bedside_glucose_measurement_count, 0)
    AS bedside_glucose_measurement_count,
  COALESCE(v.vital_measurement_count, 0)
    AS vital_measurement_count,

  v.first_source_charttime,
  v.last_source_charttime,
  v.last_vital_measurement_time

FROM grid_ready AS g
LEFT JOIN vital_hourly AS v
  ON g.stay_id = v.stay_id
 AND g.hour_index = v.hour_index;

ASSERT (
  SELECT COUNT(*) FROM vitals_ready
) = (
  SELECT COUNT(*) FROM grid_ready
) AS 'Joining vital features changed the hourly row count.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM vitals_ready AS v
  JOIN grid_ready AS g
    USING (stay_id, observation_cutoff_hours, hour_index)
  WHERE
    v.first_source_charttime < g.hour_start
    OR v.last_source_charttime >= g.hour_end
    OR v.last_source_charttime >= g.prediction_time
) AS 'A vital measurement falls outside its permitted hourly window.';

-- ------------------------------------------------------------
-- 6. SAVE VALIDATED OUTPUTS
--
-- CREATE TABLE without OR REPLACE protects existing outputs.
-- If saving is interrupted between these statements, inspect
-- the existing outputs before rerunning.
-- ------------------------------------------------------------

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_grid_multilabel_v2`
CLUSTER BY stay_id, observation_cutoff_hours, hour_index
AS
SELECT *
FROM grid_ready;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.hourly_vitals_multilabel_v2`
CLUSTER BY stay_id, observation_cutoff_hours, hour_index
AS
SELECT *
FROM vitals_ready;

-- ------------------------------------------------------------
-- REPORT 1: SEQUENCE COUNTS
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(DISTINCT stay_id) AS stays,
  COUNT(*) AS hourly_rows,
  COUNT(DISTINCT stay_id) * observation_cutoff_hours
    AS expected_hourly_rows,
  MIN(hour_index) AS minimum_hour_index,
  MAX(hour_index) AS maximum_hour_index
FROM grid_ready
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ------------------------------------------------------------
-- REPORT 2: RAW HOURLY MISSINGNESS
--
-- Descriptive audit only: no feature-selection decisions
-- or preprocessing parameters are fitted here.
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(*) AS hourly_rows,

  COUNTIF(vital_measurement_count = 0)
    AS hours_without_selected_vital_measurements,

  COUNTIF(heart_rate_mean IS NULL) AS missing_heart_rate,
  COUNTIF(sbp_mean IS NULL) AS missing_sbp,
  COUNTIF(dbp_mean IS NULL) AS missing_dbp,
  COUNTIF(mbp_mean IS NULL) AS missing_mbp,
  COUNTIF(resp_rate_mean IS NULL) AS missing_resp_rate,
  COUNTIF(temperature_mean IS NULL) AS missing_temperature,
  COUNTIF(spo2_mean IS NULL) AS missing_spo2,
  COUNTIF(bedside_glucose_mean IS NULL)
    AS missing_bedside_glucose

FROM vitals_ready
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

SELECT
  'STEP 6A COMPLETED: HOURLY GRID AND VITALS SAVED' AS status,
  (SELECT COUNT(*) FROM grid_ready) AS total_hourly_rows,
  'No labels changed; no imputation or scaling applied.' AS note,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(), started_at, SECOND
  ) AS elapsed_seconds;