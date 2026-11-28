-- ============================================================
-- STEP 5A: SAVE REUSABLE OUTCOME EVIDENCE
--
-- No labels or negative-observation masks are finalized here.
-- No existing table is overwritten or deleted.
--
-- Source records before ICU admission are retained where the
-- derived source links them to the selected stay.
--
-- Records at/after hour 42 are unnecessary for these horizons.
-- Death/discharge filtering is applied later per snapshot.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();

ASSERT (
  SELECT COUNT(*) = 0
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'aki_evidence_multisnapshot_v2',
    'ventilation_evidence_multisnapshot_v2',
    'vasoactive_evidence_multisnapshot_v2'
  )
) AS 'An evidence destination already exists. Nothing was overwritten.';

CREATE TEMP TABLE cohort_bounds AS
SELECT
  subject_id,
  hadm_id,
  stay_id,
  icu_intime,
  administrative_followup_end,
  DATETIME_ADD(icu_intime, INTERVAL 42 HOUR) AS maximum_horizon_end
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.approved_cohort_multisnapshot_v2`;

ASSERT (
  SELECT
    COUNT(*) > 0
    AND COUNT(*) = COUNT(DISTINCT stay_id)
  FROM cohort_bounds
) AS 'Cohort is empty or contains duplicate stays.';

-- ============================================================
-- 1. AKI EVIDENCE
--
-- Missing-time rows cannot support onset or surveillance and
-- are omitted. The preceding audit found no positives in them.
-- NULL component stages remain NULL, never biological zeros.
-- ============================================================

CREATE TEMP TABLE aki_ready AS
SELECT
  c.subject_id,
  c.hadm_id,
  k.stay_id,
  CAST(k.charttime AS DATETIME) AS event_time,

  k.aki_stage,
  k.aki_stage_creat,
  k.aki_stage_uo,
  k.aki_stage_crrt,

  k.creat,
  k.creat_low_past_48hr,
  k.creat_low_past_7day,
  k.uo_rt_6hr,
  k.uo_rt_12hr,
  k.uo_rt_24hr,

  k.aki_stage_creat IS NOT NULL AS creatinine_component_available,
  k.aki_stage_uo IS NOT NULL AS urine_component_available,
  k.aki_stage_crrt IS NOT NULL AS crrt_component_available,

  COALESCE(k.aki_stage > 0, FALSE) AS positive_stage,

  COALESCE(
    k.aki_stage = 0
    AND k.aki_stage_creat IS NULL
    AND k.aki_stage_uo IS NULL
    AND k.aki_stage_crrt IS NULL,
    FALSE
  ) AS unsupported_zero,

  -- Descriptive component combination at this record.
  -- Onset basis will be taken from the FIRST qualifying record.
  CASE
    WHEN COALESCE(k.aki_stage, 0) = 0
      THEN 'NO_POSITIVE_COMBINED_STAGE'
    ELSE CONCAT(
      IF(COALESCE(k.aki_stage_creat, 0) > 0, 'CREATININE', ''),
      IF(
        COALESCE(k.aki_stage_uo, 0) > 0,
        IF(
          COALESCE(k.aki_stage_creat, 0) > 0,
          '+URINE_OUTPUT',
          'URINE_OUTPUT'
        ),
        ''
      ),
      IF(
        COALESCE(k.aki_stage_crrt, 0) > 0,
        IF(
          COALESCE(k.aki_stage_creat, 0) > 0
          OR COALESCE(k.aki_stage_uo, 0) > 0,
          '+CRRT',
          'CRRT'
        ),
        ''
      )
    )
  END AS component_basis,

  CAST(k.charttime AS DATETIME) < c.icu_intime
    AS before_icu_admission,

  CAST(k.charttime AS DATETIME) >= c.administrative_followup_end
    AS at_or_after_administrative_followup_end,

  'physionet-data.mimiciv_3_1_derived.kdigo_stages'
    AS source_table

FROM `physionet-data.mimiciv_3_1_derived.kdigo_stages` AS k
JOIN cohort_bounds AS c
  USING (stay_id)
WHERE k.charttime IS NOT NULL
  AND CAST(k.charttime AS DATETIME) < c.maximum_horizon_end;

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT stay_id, event_time
    FROM aki_ready
    GROUP BY stay_id, event_time
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate AKI stay/time records found.';

ASSERT (
  SELECT COUNTIF(
    positive_stage
    AND NOT (
      COALESCE(aki_stage_creat, 0) > 0
      OR COALESCE(aki_stage_uo, 0) > 0
      OR COALESCE(aki_stage_crrt, 0) > 0
    )
  ) = 0
  FROM aki_ready
) AS 'A positive AKI stage lacks positive component evidence.';

SELECT
  'AKI evidence prepared' AS stage,
  TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), started_at, SECOND)
    AS elapsed_seconds;

-- ============================================================
-- 2. VENTILATION EVIDENCE
--
-- Keep all categories for provenance and later eligibility checks.
-- Tracheostomy is retained separately, not silently recoded.
-- ============================================================

CREATE TEMP TABLE ventilation_ready AS
SELECT
  c.subject_id,
  c.hadm_id,
  v.stay_id,
  CAST(v.starttime AS DATETIME) AS start_time,
  CAST(v.endtime AS DATETIME) AS end_time,
  v.ventilation_status,

  COALESCE(
    v.ventilation_status = 'InvasiveVent',
    FALSE
  ) AS invasive_vent_category,

  COALESCE(
    v.ventilation_status = 'Tracheostomy',
    FALSE
  ) AS tracheostomy_category,

  CASE
    WHEN v.starttime IS NULL THEN 'MISSING_START'
    WHEN v.endtime IS NULL THEN 'MISSING_END'
    WHEN v.endtime <= v.starttime THEN 'NONPOSITIVE_DURATION'
    WHEN v.ventilation_status IS NULL THEN 'MISSING_STATUS'
    ELSE 'VALID_INTERVAL'
  END AS interval_quality,

  CAST(v.starttime AS DATETIME) < c.icu_intime
    AS starts_before_icu_admission,

  CAST(v.starttime AS DATETIME) >= c.administrative_followup_end
    AS starts_at_or_after_administrative_followup_end,

  'physionet-data.mimiciv_3_1_derived.ventilation'
    AS source_table

FROM `physionet-data.mimiciv_3_1_derived.ventilation` AS v
JOIN cohort_bounds AS c
  USING (stay_id)
WHERE v.starttime IS NULL
   OR CAST(v.starttime AS DATETIME) < c.maximum_horizon_end;

SELECT
  'Ventilation evidence prepared' AS stage,
  TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), started_at, SECOND)
    AS elapsed_seconds;

-- ============================================================
-- 3. VASOACTIVE EVIDENCE
--
-- Retain all seven drugs as evidence.
-- This does NOT declare all seven to be vasopressor targets.
--
-- The known negative phenylephrine record is retained with an
-- exclusion flag for traceability. It cannot qualify as an event.
--
-- Positive rate is required for the candidate infusion flag.
-- Cancellation/paused-status provenance is not established by
-- these derived columns and must not be assumed from this flag.
-- ============================================================

CREATE TEMP TABLE vasoactive_ready AS
WITH all_drugs AS (
  SELECT
    'norepinephrine' AS drug,
    stay_id, linkorderid, starttime, endtime,
    vaso_rate, vaso_amount
  FROM `physionet-data.mimiciv_3_1_derived.norepinephrine`

  UNION ALL

  SELECT
    'epinephrine',
    stay_id, linkorderid, starttime, endtime,
    vaso_rate, vaso_amount
  FROM `physionet-data.mimiciv_3_1_derived.epinephrine`

  UNION ALL

  SELECT
    'phenylephrine',
    stay_id, linkorderid, starttime, endtime,
    vaso_rate, vaso_amount
  FROM `physionet-data.mimiciv_3_1_derived.phenylephrine`

  UNION ALL

  SELECT
    'vasopressin',
    stay_id, linkorderid, starttime, endtime,
    vaso_rate, vaso_amount
  FROM `physionet-data.mimiciv_3_1_derived.vasopressin`

  UNION ALL

  SELECT
    'dopamine',
    stay_id, linkorderid, starttime, endtime,
    vaso_rate, vaso_amount
  FROM `physionet-data.mimiciv_3_1_derived.dopamine`

  UNION ALL

  SELECT
    'dobutamine',
    stay_id, linkorderid, starttime, endtime,
    vaso_rate, vaso_amount
  FROM `physionet-data.mimiciv_3_1_derived.dobutamine`

  UNION ALL

  SELECT
    'milrinone',
    stay_id, linkorderid, starttime, endtime,
    vaso_rate, vaso_amount
  FROM `physionet-data.mimiciv_3_1_derived.milrinone`
),

classified AS (
  SELECT
    c.subject_id,
    c.hadm_id,
    d.stay_id,
    d.drug,
    d.linkorderid,
    CAST(d.starttime AS DATETIME) AS start_time,
    CAST(d.endtime AS DATETIME) AS end_time,
    d.vaso_rate,
    d.vaso_amount,

    CASE
      WHEN d.starttime IS NULL THEN 'MISSING_START'
      WHEN d.endtime IS NULL THEN 'MISSING_END'
      WHEN d.endtime <= d.starttime THEN 'NONPOSITIVE_DURATION'
      WHEN IS_NAN(d.vaso_rate) OR IS_INF(d.vaso_rate)
        OR IS_NAN(d.vaso_amount) OR IS_INF(d.vaso_amount)
        THEN 'NONFINITE_RATE_OR_AMOUNT'
      WHEN d.vaso_rate < 0 OR d.vaso_amount < 0
        THEN 'NEGATIVE_RATE_OR_AMOUNT'
      WHEN d.vaso_rate IS NULL THEN 'MISSING_RATE'
      WHEN d.vaso_rate = 0 THEN 'ZERO_RATE'
      ELSE 'POSITIVE_RATE_VALID_INTERVAL'
    END AS record_quality,

    CAST(d.starttime AS DATETIME) < c.icu_intime
      AS starts_before_icu_admission,

    CAST(d.starttime AS DATETIME) >= c.administrative_followup_end
      AS starts_at_or_after_administrative_followup_end,

    CONCAT(
      'physionet-data.mimiciv_3_1_derived.',
      d.drug
    ) AS source_table

  FROM all_drugs AS d
  JOIN cohort_bounds AS c
    USING (stay_id)
  WHERE d.starttime IS NULL
     OR CAST(d.starttime AS DATETIME) < c.maximum_horizon_end
)

SELECT
  *,
  record_quality = 'POSITIVE_RATE_VALID_INTERVAL'
    AS candidate_positive_infusion,
  'NOT_YET_VERIFIED_AGAINST_RAW_STATUS'
    AS administration_status_validation
FROM classified;

SELECT
  'Vasoactive evidence prepared' AS stage,
  TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), started_at, SECOND)
    AS elapsed_seconds;

-- ============================================================
-- 4. SAVE EVIDENCE
-- No CREATE OR REPLACE, DROP or DELETE.
-- ============================================================

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.aki_evidence_multisnapshot_v2`
CLUSTER BY stay_id, event_time
OPTIONS (
  description = 'Outcome evidence only. Includes future and historical records; not a predictor table. Unsupported zeros do not establish negative labels.'
)
AS
SELECT * FROM aki_ready;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.ventilation_evidence_multisnapshot_v2`
CLUSTER BY stay_id, start_time
OPTIONS (
  description = 'Ventilation source intervals for outcome construction. Categories preserved; no final eligibility or observability masks.'
)
AS
SELECT * FROM ventilation_ready;

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.vasoactive_evidence_multisnapshot_v2`
CLUSTER BY stay_id, drug, start_time
OPTIONS (
  description = 'Seven vasoactive drug sources with quality flags. Candidate infusion flag is not a finalized vasopressor label or raw-status validation.'
)
AS
SELECT * FROM vasoactive_ready;

-- ============================================================
-- 5. COMPACT REPORTS
-- ============================================================

SELECT
  'AKI' AS evidence_type,
  COUNT(*) AS evidence_rows,
  COUNT(DISTINCT stay_id) AS stays
FROM aki_ready

UNION ALL

SELECT
  'VENTILATION',
  COUNT(*),
  COUNT(DISTINCT stay_id)
FROM ventilation_ready

UNION ALL

SELECT
  'VASOACTIVE',
  COUNT(*),
  COUNT(DISTINCT stay_id)
FROM vasoactive_ready;

SELECT
  component_basis,
  COUNT(*) AS positive_records,
  COUNT(DISTINCT stay_id) AS stays
FROM aki_ready
WHERE positive_stage
GROUP BY component_basis
ORDER BY positive_records DESC;

SELECT
  ventilation_status,
  interval_quality,
  COUNT(*) AS interval_rows
FROM ventilation_ready
GROUP BY ventilation_status, interval_quality
ORDER BY ventilation_status, interval_quality;

SELECT
  drug,
  record_quality,
  COUNT(*) AS records,
  COUNT(DISTINCT stay_id) AS stays
FROM vasoactive_ready
GROUP BY drug, record_quality
ORDER BY drug, record_quality;

SELECT
  'STEP 5A COMPLETED: OUTCOME EVIDENCE SAVED' AS status,
  TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), started_at, SECOND)
    AS elapsed_seconds;