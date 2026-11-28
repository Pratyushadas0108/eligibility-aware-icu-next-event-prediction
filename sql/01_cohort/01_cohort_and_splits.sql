-- ============================================================
-- STEP 3: NEW V2 COHORT, PATIENT SPLITS AND SNAPSHOT GRID
-- Run the entire script in BigQuery, processing location US.
--
-- All clinical timestamps are represented as DATETIME.
-- Future discharge/death fields are AUDIT METADATA ONLY.
-- No outcome labels or predictor arrays are constructed here.
-- ============================================================

DECLARE observation_cutoffs ARRAY<INT64> DEFAULT [12, 15, 18];
DECLARE prediction_horizon_hours INT64 DEFAULT 24;
DECLARE split_seed STRING DEFAULT 'mimic_multisnapshot_v2_seed_2026';

-- Destructive rebuilds are deliberately unsupported in this cell.
DECLARE ALLOW_REBUILD BOOL DEFAULT FALSE;

ASSERT ALLOW_REBUILD = FALSE
AS 'This cell does not support destructive rebuilds. Use new versioned names.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'approved_cohort_multisnapshot_v2',
    'patient_splits_multisnapshot_v2',
    'prediction_snapshots_multilabel_v2',
    'cohort_selection_audit_v2'
  )
) AS 'A destination already exists. Nothing was overwritten. Inspect existing outputs before continuing.';

SELECT
  cutoff AS observation_cutoff_hours,
  prediction_horizon_hours,
  '[ICU intime, prediction_time)' AS predictor_window,
  '[prediction_time, prediction_time + 24 hours)' AS outcome_window
FROM UNNEST(observation_cutoffs) AS cutoff
ORDER BY cutoff;

-- ============================================================
-- 1. LOAD ONLY THE SMALL COHORT/DEMOGRAPHIC SOURCE TABLES
-- ============================================================

CREATE TEMP TABLE icu_source AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  CAST(intime AS DATETIME) AS icu_intime,
  CAST(outtime AS DATETIME) AS icu_outtime,
  first_careunit
FROM `physionet-data.mimiciv_3_1_icu.icustays`;

CREATE TEMP TABLE admission_source AS
SELECT
  subject_id,
  hadm_id,
  CAST(admittime AS DATETIME) AS hospital_admittime,
  CAST(dischtime AS DATETIME) AS hospital_dischtime,
  CAST(deathtime AS DATETIME) AS hospital_deathtime,
  hospital_expire_flag,
  admission_type
FROM `physionet-data.mimiciv_3_1_hosp.admissions`;

CREATE TEMP TABLE age_source AS
SELECT
  subject_id,
  hadm_id,
  age AS admission_age
FROM `physionet-data.mimiciv_3_1_derived.age`;

CREATE TEMP TABLE patient_source AS
SELECT
  subject_id,
  gender
FROM `physionet-data.mimiciv_3_1_hosp.patients`;

-- Protect against accidental multiplication during joins.
ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT stay_id)
  FROM icu_source
) AS 'ICU source contains duplicate or missing stay_id values.';

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT hadm_id)
  FROM admission_source
) AS 'Admission source contains duplicate or missing hadm_id values.';

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT hadm_id)
  FROM age_source
) AS 'Age source is not unique by hadm_id.';

ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT subject_id)
  FROM patient_source
) AS 'Patient source is not unique by subject_id.';

ASSERT (
  SELECT COUNTIF(subject_id IS NULL OR icu_intime IS NULL) = 0
  FROM icu_source
) AS 'Missing patient ID or ICU admission time prevents reliable first-stay selection.';

-- ============================================================
-- 2. SELECT FIRST ICU STAY BEFORE ANY LOS/OUTCOME FILTER
-- ============================================================

CREATE TEMP TABLE first_icu AS
SELECT *
FROM icu_source
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY subject_id
  ORDER BY icu_intime, stay_id
) = 1;

CREATE TEMP TABLE joined_first_icu AS
SELECT
  i.*,
  a.admission_age,
  p.gender,
  h.admission_type,
  h.hospital_admittime,
  h.hospital_dischtime,
  h.hospital_deathtime,
  h.hospital_expire_flag,
  h.hadm_id IS NOT NULL AS admission_record_found,
  p.subject_id IS NOT NULL AS patient_record_found
FROM first_icu AS i
LEFT JOIN age_source AS a
  ON i.subject_id = a.subject_id
 AND i.hadm_id = a.hadm_id
LEFT JOIN admission_source AS h
  ON i.subject_id = h.subject_id
 AND i.hadm_id = h.hadm_id
LEFT JOIN patient_source AS p
  ON i.subject_id = p.subject_id;

-- Assign a single, ordered exclusion reason for the flow report.
CREATE TEMP TABLE screened_first_icu AS
SELECT
  *,
  CASE
    WHEN NOT admission_record_found OR NOT patient_record_found
      THEN 'MISSING_SOURCE_LINK'
    WHEN admission_age IS NULL
      THEN 'MISSING_AGE'
    WHEN admission_age < 18
      THEN 'AGE_BELOW_18'
    WHEN icu_outtime IS NULL
      THEN 'MISSING_ICU_OUTTIME'
    WHEN hospital_admittime IS NULL OR hospital_dischtime IS NULL
      THEN 'MISSING_HOSPITAL_TIMING'
    WHEN icu_outtime <= icu_intime
      OR hospital_dischtime <= hospital_admittime
      OR hospital_dischtime <= icu_intime
      OR hospital_admittime > icu_intime
      OR hospital_deathtime < hospital_admittime
      THEN 'INVALID_TIMING'
    WHEN hospital_expire_flag = 1 AND hospital_deathtime IS NULL
      THEN 'DEATH_RECORDED_WITHOUT_EXACT_TIME'
    WHEN hospital_deathtime <= DATETIME_ADD(
      icu_intime, INTERVAL 12 HOUR
    )
      THEN 'DEATH_AT_OR_BEFORE_12H'
    WHEN icu_outtime <= DATETIME_ADD(
      icu_intime, INTERVAL 12 HOUR
    )
      THEN 'ICU_EXIT_AT_OR_BEFORE_12H'
    WHEN hospital_dischtime <= DATETIME_ADD(
      icu_intime, INTERVAL 12 HOUR
    )
      THEN 'HOSPITAL_EXIT_AT_OR_BEFORE_12H'
    ELSE 'INCLUDED'
  END AS selection_status
FROM joined_first_icu;

CREATE TEMP TABLE cohort_ready AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  admission_age,
  gender,
  admission_type,
  first_careunit,
  icu_intime,
  icu_outtime,
  hospital_admittime,
  hospital_dischtime,
  hospital_deathtime,
  hospital_expire_flag,

  -- Administrative follow-up limit for this ICU episode.
  -- This alone does NOT establish outcome surveillance.
  LEAST(
    icu_outtime,
    hospital_dischtime,
    COALESCE(hospital_deathtime, hospital_dischtime)
  ) AS administrative_followup_end,

  'FIRST_ICU_PER_PATIENT_ADULT_PRESENT_AT_12H' AS cohort_rule,
  'mimiciv_3_1' AS source_version,
  CURRENT_TIMESTAMP() AS created_at
FROM screened_first_icu
WHERE selection_status = 'INCLUDED';

ASSERT (
  SELECT COUNT(*) > 0 FROM cohort_ready
) AS 'No patients passed cohort selection.';

ASSERT (
  SELECT
    COUNT(*) = COUNT(DISTINCT subject_id)
    AND COUNT(*) = COUNT(DISTINCT stay_id)
  FROM cohort_ready
) AS 'Cohort is not one ICU stay per patient.';

-- ============================================================
-- 3. FIX PATIENT SPLITS WITHOUT USING OUTCOMES
-- ============================================================

CREATE TEMP TABLE splits_ready AS
WITH hashed AS (
  SELECT
    subject_id,
    stay_id,

    -- Nested MOD avoids ABS overflow for signed INT64 hashes.
    MOD(
      MOD(
        FARM_FINGERPRINT(
          CONCAT(split_seed, ':', CAST(subject_id AS STRING))
        ),
        10000
      ) + 10000,
      10000
    ) AS split_bucket
  FROM cohort_ready
)
SELECT
  subject_id,
  stay_id,
  split_bucket,
  CASE
    WHEN split_bucket < 7000 THEN 'TRAIN'
    WHEN split_bucket < 8500 THEN 'VALIDATION'
    ELSE 'TEST'
  END AS dataset_split,
  split_seed AS split_seed
FROM hashed;

-- ============================================================
-- 4. EXPAND INTO 12H, 15H AND 18H SNAPSHOTS
-- ============================================================

CREATE TEMP TABLE snapshot_candidates AS
SELECT
  c.*,
  s.dataset_split,
  cutoff AS observation_cutoff_hours,
  DATETIME_ADD(
    c.icu_intime, INTERVAL cutoff HOUR
  ) AS prediction_time
FROM cohort_ready AS c
JOIN splits_ready AS s
  USING (subject_id, stay_id)
CROSS JOIN UNNEST(observation_cutoffs) AS cutoff;

CREATE TEMP TABLE snapshots_ready AS
WITH eligible_snapshots AS (
  SELECT
    *,
    DATETIME_ADD(
      prediction_time,
      INTERVAL prediction_horizon_hours HOUR
    ) AS horizon_end
  FROM snapshot_candidates

  -- Must still be in the ICU and hospital, and not known dead.
  -- A future death does NOT remove an otherwise eligible snapshot.
  WHERE icu_outtime > prediction_time
    AND hospital_dischtime > prediction_time
    AND (
      hospital_deathtime IS NULL
      OR hospital_deathtime > prediction_time
    )
)
SELECT
  *,
  administrative_followup_end >= horizon_end
    AS administrative_complete_followup,

  administrative_followup_end < horizon_end
    AS administratively_censored_before_horizon,

  CASE
    WHEN administrative_followup_end >= horizon_end
      THEN 'HORIZON_REACHED'
    WHEN hospital_deathtime IS NOT NULL
      AND administrative_followup_end = hospital_deathtime
      THEN 'DEATH'
    WHEN administrative_followup_end = hospital_dischtime
      THEN 'HOSPITAL_EXIT'
    ELSE 'ICU_EXIT'
  END AS administrative_followup_end_reason,

  hospital_deathtime IS NOT NULL
    AND hospital_deathtime > prediction_time
    AND hospital_deathtime < horizon_end
    AS death_during_prediction_horizon

FROM eligible_snapshots;

-- ============================================================
-- 5. VALIDATE BEFORE SAVING PERMANENT TABLES
-- ============================================================

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT stay_id, observation_cutoff_hours
    FROM snapshots_ready
    GROUP BY stay_id, observation_cutoff_hours
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate stay/snapshot pairs found.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT subject_id
    FROM snapshots_ready
    GROUP BY subject_id
    HAVING COUNT(DISTINCT dataset_split) > 1
  )
) AS 'A patient crosses dataset splits.';

ASSERT (
  SELECT COUNTIF(
    dataset_split IS NULL
    OR prediction_time >= icu_outtime
    OR prediction_time >= hospital_dischtime
    OR (
      hospital_deathtime IS NOT NULL
      AND prediction_time >= hospital_deathtime
    )
  ) = 0
  FROM snapshots_ready
) AS 'Invalid snapshot eligibility or missing split.';

ASSERT (
  SELECT COUNTIF(observation_cutoff_hours = 12)
  FROM snapshots_ready
) = (
  SELECT COUNT(*) FROM cohort_ready
) AS 'Every cohort patient must have a 12-hour snapshot.';

ASSERT (
  SELECT COUNTIF(admission_age < 18) = 0
  FROM cohort_ready
) AS 'A pediatric patient entered the cohort.';

-- ============================================================
-- 6. SAVE NEW TABLES: NO REPLACE, DROP OR DELETE
-- ============================================================

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.approved_cohort_multisnapshot_v2`
CLUSTER BY subject_id, stay_id
AS SELECT * FROM cohort_ready;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.patient_splits_multisnapshot_v2`
CLUSTER BY dataset_split, subject_id
AS SELECT * FROM splits_ready;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.prediction_snapshots_multilabel_v2`
CLUSTER BY observation_cutoff_hours, dataset_split, stay_id
AS SELECT * FROM snapshots_ready;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.cohort_selection_audit_v2`
AS
SELECT
  selection_status,
  COUNT(*) AS patients,
  CURRENT_TIMESTAMP() AS created_at
FROM screened_first_icu
GROUP BY selection_status;

-- ============================================================
-- 7. REPORTS
-- ============================================================

SELECT
  selection_status,
  COUNT(*) AS patients
FROM screened_first_icu
GROUP BY selection_status
ORDER BY selection_status;

SELECT
  COUNT(*) AS cohort_rows,
  COUNT(DISTINCT subject_id) AS unique_patients,
  COUNT(DISTINCT stay_id) AS unique_stays,
  COUNT(*) - COUNT(DISTINCT subject_id) AS duplicate_patients,
  COUNT(*) - COUNT(DISTINCT stay_id) AS duplicate_stays
FROM cohort_ready;

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(*) AS patients,
  COUNT(DISTINCT stay_id) AS unique_stays,
  COUNTIF(administrative_complete_followup)
    AS full_administrative_followup,
  COUNTIF(administratively_censored_before_horizon)
    AS censored_before_horizon,
  COUNTIF(death_during_prediction_horizon)
    AS deaths_during_horizon,
  COUNT(*) * observation_cutoff_hours AS expected_hourly_rows
FROM snapshots_ready
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

SELECT
  'COHORT AND SNAPSHOTS CREATED SUCCESSFULLY' AS status,
  'No clinical predictors or outcome labels constructed yet' AS note;