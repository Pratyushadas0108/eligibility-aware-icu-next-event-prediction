-- ============================================================
-- STEP 5B: MULTILABEL TARGET CONSTRUCTION — CORRECTED SCRIPT
--
-- Run this ENTIRE script in BigQuery, location US.
-- No replacements required.
--
-- Fix:
-- Original created_at is renamed to snapshot_created_at.
--
-- Existing source tables are never overwritten.
-- Targets remain provisional pending clinical/source validation.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();

ASSERT (
  SELECT COUNT(*) = 0
  FROM
    `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name = 'multilabel_outcomes_multisnapshot_v2'
) AS 'Destination already exists. Stop and inspect it; do not delete it.';

-- ============================================================
-- 1. SNAPSHOTS
-- Remove the original created_at name at the beginning.
-- ============================================================

CREATE TEMP TABLE snapshot_base AS
SELECT
  s.* EXCEPT (created_at),
  s.created_at AS snapshot_created_at,
  LEAST(
    s.horizon_end,
    s.administrative_followup_end
  ) AS outcome_surveillance_end
FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.prediction_snapshots_multilabel_v2`
  AS s;

ASSERT (
  SELECT COUNT(*) > 0
  FROM snapshot_base
) AS 'No snapshots found.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT stay_id, observation_cutoff_hours
    FROM snapshot_base
    GROUP BY stay_id, observation_cutoff_hours
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate snapshot keys found.';

-- ============================================================
-- 2. AKI EVIDENCE BY SNAPSHOT
--
-- The final-six-hour component rule is retained from the
-- previous script as a PROVISIONAL surveillance assumption.
-- It is not proof of complete creatinine/urine surveillance.
-- ============================================================

CREATE TEMP TABLE aki_aggregation AS
SELECT
  s.stay_id,
  s.observation_cutoff_hours,

  COUNTIF(
    e.positive_stage
    AND e.event_time < s.prediction_time
  ) > 0 AS aki_present_before_prediction,

  ARRAY_AGG(
    IF(
      e.positive_stage
      AND e.event_time >= s.prediction_time
      AND e.event_time < s.outcome_surveillance_end,
      STRUCT(
        e.event_time AS onset_time,
        e.aki_stage AS onset_stage,
        e.aki_stage_creat AS stage_creatinine,
        e.aki_stage_uo AS stage_urine_output,
        e.aki_stage_crrt AS stage_crrt,
        e.component_basis AS definition_basis,
        e.creat AS creatinine_value,
        e.creat_low_past_48hr AS creatinine_low_48h,
        e.creat_low_past_7day AS creatinine_low_7d,
        e.uo_rt_6hr AS urine_rate_6h,
        e.uo_rt_12hr AS urine_rate_12h,
        e.uo_rt_24hr AS urine_rate_24h
      ),
      NULL
    )
    IGNORE NULLS
    ORDER BY e.event_time
    LIMIT 1
  )[SAFE_OFFSET(0)] AS first_future_aki,

  COUNTIF(
    e.event_time >= DATETIME_SUB(s.horizon_end, INTERVAL 6 HOUR)
    AND e.event_time < s.horizon_end
    AND (
      e.creatinine_component_available
      OR e.urine_component_available
      OR e.crrt_component_available
    )
  ) > 0 AS aki_component_evidence_in_final_6h,

  COUNTIF(
    e.event_time >= s.prediction_time
    AND e.creatinine_component_available
  ) AS future_creatinine_component_rows,

  COUNTIF(
    e.event_time >= s.prediction_time
    AND e.urine_component_available
  ) AS future_urine_component_rows,

  COUNTIF(
    e.event_time >= s.prediction_time
    AND e.crrt_component_available
  ) AS future_crrt_component_rows

FROM snapshot_base AS s
LEFT JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.aki_evidence_multisnapshot_v2`
  AS e
  ON e.stay_id = s.stay_id
 AND e.event_time < s.outcome_surveillance_end
GROUP BY s.stay_id, s.observation_cutoff_hours;

-- ============================================================
-- 3. VENTILATION EVIDENCE BY SNAPSHOT
--
-- Preserve the previous provisional definition:
-- prior InvasiveVent/Tracheostomy => ineligible;
-- future InvasiveVent => candidate event.
-- ============================================================

CREATE TEMP TABLE ventilation_aggregation AS
SELECT
  s.stay_id,
  s.observation_cutoff_hours,

  COUNTIF(
    e.interval_quality = 'VALID_INTERVAL'
    AND (e.invasive_vent_category OR e.tracheostomy_category)
    AND e.start_time < s.prediction_time
  ) > 0 AS ventilation_present_before_prediction,

  ARRAY_AGG(
    IF(
      e.interval_quality = 'VALID_INTERVAL'
      AND e.invasive_vent_category
      AND e.start_time >= s.prediction_time
      AND e.start_time < s.outcome_surveillance_end,
      STRUCT(
        e.start_time AS onset_time,
        e.end_time AS interval_end_time
      ),
      NULL
    )
    IGNORE NULLS
    ORDER BY e.start_time, e.end_time
    LIMIT 1
  )[SAFE_OFFSET(0)] AS first_future_ventilation

FROM snapshot_base AS s
LEFT JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.ventilation_evidence_multisnapshot_v2`
  AS e
  ON e.stay_id = s.stay_id
 AND e.start_time < s.outcome_surveillance_end
GROUP BY s.stay_id, s.observation_cutoff_hours;

-- ============================================================
-- 4. VASOPRESSOR EVIDENCE BY SNAPSHOT
--
-- Positive rate/duration flags do not independently verify
-- raw cancellation or administration-status information.
-- ============================================================

CREATE TEMP TABLE vasopressor_aggregation AS
SELECT
  s.stay_id,
  s.observation_cutoff_hours,

  COUNTIF(
    e.candidate_positive_infusion
    AND e.start_time < s.prediction_time
  ) > 0 AS vasopressor_present_before_prediction,

  ARRAY_AGG(
    IF(
      e.candidate_positive_infusion
      AND e.start_time >= s.prediction_time
      AND e.start_time < s.outcome_surveillance_end,
      STRUCT(
        e.start_time AS onset_time,
        e.end_time AS interval_end_time,
        e.drug AS drug,
        e.vaso_rate AS rate,
        e.vaso_amount AS amount
      ),
      NULL
    )
    IGNORE NULLS
    ORDER BY e.start_time, e.drug, e.end_time
    LIMIT 1
  )[SAFE_OFFSET(0)] AS first_future_vasopressor

FROM snapshot_base AS s
LEFT JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.vasoactive_evidence_multisnapshot_v2`
  AS e
  ON e.stay_id = s.stay_id
 AND e.start_time < s.outcome_surveillance_end
 AND e.drug IN (
   'norepinephrine',
   'epinephrine',
   'phenylephrine',
   'vasopressin',
   'dopamine'
 )
GROUP BY s.stay_id, s.observation_cutoff_hours;

-- ============================================================
-- 5. COMBINE AND REMOVE FUTURE ONSETS FOR INELIGIBLE TARGETS
-- ============================================================

CREATE TEMP TABLE combined_evidence AS
SELECT
  s.*,
  a.aki_present_before_prediction,
  a.aki_component_evidence_in_final_6h,
  a.future_creatinine_component_rows,
  a.future_urine_component_rows,
  a.future_crrt_component_rows,

  IF(
    NOT a.aki_present_before_prediction,
    a.first_future_aki,
    NULL
  ) AS aki_event,

  v.ventilation_present_before_prediction,

  IF(
    NOT v.ventilation_present_before_prediction,
    v.first_future_ventilation,
    NULL
  ) AS ventilation_event,

  p.vasopressor_present_before_prediction,

  IF(
    NOT p.vasopressor_present_before_prediction,
    p.first_future_vasopressor,
    NULL
  ) AS vasopressor_event

FROM snapshot_base AS s
JOIN aki_aggregation AS a
  USING (stay_id, observation_cutoff_hours)
JOIN ventilation_aggregation AS v
  USING (stay_id, observation_cutoff_hours)
JOIN vasopressor_aggregation AS p
  USING (stay_id, observation_cutoff_hours);

CREATE TEMP TABLE flattened_evidence AS
SELECT
  * EXCEPT (aki_event, ventilation_event, vasopressor_event),

  aki_event.onset_time AS aki_onset_time,
  aki_event.onset_stage AS aki_onset_stage,
  aki_event.stage_creatinine AS aki_stage_creatinine,
  aki_event.stage_urine_output AS aki_stage_urine_output,
  aki_event.stage_crrt AS aki_stage_crrt,
  aki_event.definition_basis AS aki_definition_basis,
  aki_event.creatinine_value AS aki_onset_creatinine,
  aki_event.creatinine_low_48h AS aki_onset_creatinine_low_48h,
  aki_event.creatinine_low_7d AS aki_onset_creatinine_low_7d,
  aki_event.urine_rate_6h AS aki_onset_urine_rate_6h,
  aki_event.urine_rate_12h AS aki_onset_urine_rate_12h,
  aki_event.urine_rate_24h AS aki_onset_urine_rate_24h,

  ventilation_event.onset_time AS ventilation_onset_time,
  ventilation_event.interval_end_time AS ventilation_interval_end_time,

  vasopressor_event.onset_time AS vasopressor_onset_time,
  vasopressor_event.interval_end_time AS vasopressor_interval_end_time,
  vasopressor_event.drug AS vasopressor_onset_drug,
  vasopressor_event.rate AS vasopressor_onset_rate,
  vasopressor_event.amount AS vasopressor_onset_amount

FROM combined_evidence;

-- ============================================================
-- 6. THREE INDEPENDENT LABELS AND MASKS
-- ============================================================

CREATE TEMP TABLE label_core AS
SELECT
  *,

  NOT aki_present_before_prediction AS aki_eligible,
  NOT ventilation_present_before_prediction AS ventilation_eligible,
  NOT vasopressor_present_before_prediction AS vasopressor_eligible,

  IF(aki_onset_time IS NOT NULL, 1, 0) AS aki_label,
  IF(ventilation_onset_time IS NOT NULL, 1, 0) AS ventilation_label,
  IF(vasopressor_onset_time IS NOT NULL, 1, 0) AS vasopressor_label,

  IF(
    NOT aki_present_before_prediction
    AND (
      aki_onset_time IS NOT NULL
      OR (
        administrative_complete_followup
        AND aki_component_evidence_in_final_6h
      )
    ),
    1, 0
  ) AS aki_observed_mask,

  IF(
    NOT ventilation_present_before_prediction
    AND (
      ventilation_onset_time IS NOT NULL
      OR administrative_complete_followup
    ),
    1, 0
  ) AS ventilation_observed_mask,

  IF(
    NOT vasopressor_present_before_prediction
    AND (
      vasopressor_onset_time IS NOT NULL
      OR administrative_complete_followup
    ),
    1, 0
  ) AS vasopressor_observed_mask

FROM flattened_evidence;

-- ============================================================
-- 7. TIMING, BUFFERED AKI AND MASK REASONS
-- ============================================================

CREATE TEMP TABLE label_details AS
SELECT
  *,

  DATETIME_DIFF(
    aki_onset_time, prediction_time, SECOND
  ) / 3600.0 AS time_from_prediction_to_aki,

  DATETIME_DIFF(
    ventilation_onset_time, prediction_time, SECOND
  ) / 3600.0 AS time_from_prediction_to_ventilation,

  DATETIME_DIFF(
    vasopressor_onset_time, prediction_time, SECOND
  ) / 3600.0 AS time_from_prediction_to_vasopressor,

  COALESCE(
    aki_onset_time >= prediction_time
    AND aki_onset_time < DATETIME_ADD(prediction_time, INTERVAL 1 HOUR),
    FALSE
  ) AS aki_onset_within_1h_after_prediction,

  IF(
    aki_label = 1
    AND aki_onset_time >= DATETIME_ADD(prediction_time, INTERVAL 1 HOUR),
    1, 0
  ) AS aki_label_with_1h_buffer,

  -- Early AKI cases are excluded from the buffered analysis,
  -- rather than relabelled as known negatives.
  IF(
    aki_label = 1
    AND aki_onset_time < DATETIME_ADD(prediction_time, INTERVAL 1 HOUR),
    0,
    aki_observed_mask
  ) AS aki_observed_mask_with_1h_buffer,

  CASE
    WHEN NOT aki_eligible THEN 'ALREADY_PRESENT_BEFORE_PREDICTION'
    WHEN aki_label = 1 THEN 'EVENT_OBSERVED'
    WHEN aki_observed_mask = 1 THEN 'NEGATIVE_UNDER_PROVISIONAL_RULE'
    WHEN administrative_complete_followup THEN 'INSUFFICIENT_AKI_SURVEILLANCE'
    WHEN administrative_followup_end_reason = 'DEATH' THEN 'DEATH_BEFORE_EVENT'
    ELSE CONCAT(administrative_followup_end_reason, '_BEFORE_HORIZON')
  END AS aki_mask_reason,

  CASE
    WHEN NOT ventilation_eligible THEN 'ALREADY_PRESENT_BEFORE_PREDICTION'
    WHEN ventilation_label = 1 THEN 'EVENT_OBSERVED'
    WHEN ventilation_observed_mask = 1 THEN 'NEGATIVE_UNDER_PROVISIONAL_RULE'
    WHEN administrative_followup_end_reason = 'DEATH' THEN 'DEATH_BEFORE_EVENT'
    ELSE CONCAT(administrative_followup_end_reason, '_BEFORE_HORIZON')
  END AS ventilation_mask_reason,

  CASE
    WHEN NOT vasopressor_eligible THEN 'ALREADY_PRESENT_BEFORE_PREDICTION'
    WHEN vasopressor_label = 1 THEN 'EVENT_OBSERVED'
    WHEN vasopressor_observed_mask = 1 THEN 'NEGATIVE_UNDER_PROVISIONAL_RULE'
    WHEN administrative_followup_end_reason = 'DEATH' THEN 'DEATH_BEFORE_EVENT'
    ELSE CONCAT(administrative_followup_end_reason, '_BEFORE_HORIZON')
  END AS vasopressor_mask_reason

FROM label_core;

-- ============================================================
-- 8. MULTILABEL PATTERNS
-- A zero with mask=0 is unknown/ineligible, not a negative.
-- ============================================================

CREATE TEMP TABLE with_patterns AS
SELECT
  *,

  CONCAT(
    CAST(aki_label AS STRING),
    CAST(ventilation_label AS STRING),
    CAST(vasopressor_label AS STRING)
  ) AS multilabel_pattern,

  IF(
    aki_observed_mask = 1
    AND ventilation_observed_mask = 1
    AND vasopressor_observed_mask = 1,
    CONCAT(
      CAST(aki_label AS STRING),
      CAST(ventilation_label AS STRING),
      CAST(vasopressor_label AS STRING)
    ),
    NULL
  ) AS fully_observed_multilabel_pattern,

  GREATEST(
    aki_label, ventilation_label, vasopressor_label
  ) AS any_selected_event_label,

  IF(
    aki_observed_mask = 1
    AND ventilation_observed_mask = 1
    AND vasopressor_observed_mask = 1,
    1, 0
  ) AS all_three_outcomes_observed,

  IF(
    aki_observed_mask = 1
    AND ventilation_observed_mask = 1
    AND vasopressor_observed_mask = 1
    AND aki_label + ventilation_label + vasopressor_label = 0,
    1, 0
  ) AS no_selected_event_label

FROM label_details;

-- ============================================================
-- 9. EARLIEST DOCUMENTED SELECTED EVENT
-- ============================================================

CREATE TEMP TABLE with_next_time AS
SELECT
  *,
  NULLIF(
    LEAST(
      COALESCE(aki_onset_time, DATETIME '9999-12-31 00:00:00'),
      COALESCE(ventilation_onset_time, DATETIME '9999-12-31 00:00:00'),
      COALESCE(vasopressor_onset_time, DATETIME '9999-12-31 00:00:00')
    ),
    DATETIME '9999-12-31 00:00:00'
  ) AS next_selected_event_time
FROM with_patterns;

CREATE TEMP TABLE with_next_ties AS
SELECT
  *,
  IF(COALESCE(aki_onset_time = next_selected_event_time, FALSE), 1, 0)
  + IF(COALESCE(ventilation_onset_time = next_selected_event_time, FALSE), 1, 0)
  + IF(COALESCE(vasopressor_onset_time = next_selected_event_time, FALSE), 1, 0)
    AS next_selected_event_tie_count
FROM with_next_time;

CREATE TEMP TABLE final_targets AS
SELECT
  *,

  CASE
    WHEN next_selected_event_time IS NULL
      AND all_three_outcomes_observed = 1
      THEN 'NO_SELECTED_EVENT'
    WHEN next_selected_event_time IS NULL THEN NULL
    WHEN aki_onset_time = next_selected_event_time THEN 'AKI'
    WHEN ventilation_onset_time = next_selected_event_time
      THEN 'INVASIVE_VENTILATION'
    ELSE 'VASOPRESSOR'
  END AS next_selected_event_type,

  -- Conservative mask for the OPTIONAL transition head:
  -- uncertain competing targets and simultaneous-event ties
  -- must not become certain next-event supervision.
  IF(
    all_three_outcomes_observed = 1
    AND next_selected_event_tie_count <= 1,
    1, 0
  ) AS next_selected_event_observed_mask,

  DATETIME_DIFF(
    next_selected_event_time, prediction_time, SECOND
  ) / 3600.0 AS time_to_next_selected_event,

  'PROVISIONAL_PENDING_SURVEILLANCE_AND_MEDICATION_STATUS_VALIDATION'
    AS target_validation_status,

  'FULL_FOLLOWUP_AND_ANY_KDIGO_COMPONENT_IN_FINAL_6H'
    AS aki_negative_surveillance_rule,

  'FULL_ADMINISTRATIVE_FOLLOWUP_ASSUMES_TREATMENT_CAPTURE'
    AS treatment_negative_surveillance_rule,

  CURRENT_TIMESTAMP() AS created_at

FROM with_next_ties;

-- ============================================================
-- 10. ASSERTIONS
-- ============================================================

ASSERT (
  SELECT COUNT(*) FROM final_targets
) = (
  SELECT COUNT(*) FROM snapshot_base
) AS 'Target construction changed the snapshot count.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT stay_id, observation_cutoff_hours
    FROM final_targets
    GROUP BY stay_id, observation_cutoff_hours
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate target keys found.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT subject_id
    FROM final_targets
    GROUP BY subject_id
    HAVING COUNT(DISTINCT dataset_split) != 1
  )
) AS 'Patient split inconsistency found.';

ASSERT (
  SELECT COUNTIF(
    aki_label IS NULL OR aki_label NOT IN (0, 1)
    OR ventilation_label IS NULL OR ventilation_label NOT IN (0, 1)
    OR vasopressor_label IS NULL OR vasopressor_label NOT IN (0, 1)
    OR aki_observed_mask IS NULL OR aki_observed_mask NOT IN (0, 1)
    OR ventilation_observed_mask IS NULL
    OR ventilation_observed_mask NOT IN (0, 1)
    OR vasopressor_observed_mask IS NULL
    OR vasopressor_observed_mask NOT IN (0, 1)
    OR dataset_split IS NULL
  ) = 0
  FROM final_targets
) AS 'Missing split or invalid binary target/mask found.';

ASSERT (
  SELECT COUNTIF(
    (
      aki_label = 1
      AND (
        NOT aki_eligible OR aki_observed_mask != 1
        OR aki_onset_time IS NULL
        OR aki_onset_time < prediction_time
        OR aki_onset_time >= outcome_surveillance_end
      )
    )
    OR (
      ventilation_label = 1
      AND (
        NOT ventilation_eligible OR ventilation_observed_mask != 1
        OR ventilation_onset_time IS NULL
        OR ventilation_onset_time < prediction_time
        OR ventilation_onset_time >= outcome_surveillance_end
      )
    )
    OR (
      vasopressor_label = 1
      AND (
        NOT vasopressor_eligible OR vasopressor_observed_mask != 1
        OR vasopressor_onset_time IS NULL
        OR vasopressor_onset_time < prediction_time
        OR vasopressor_onset_time >= outcome_surveillance_end
      )
    )
  ) = 0
  FROM final_targets
) AS 'Positive target has invalid eligibility, mask or timing.';

ASSERT (
  SELECT COUNTIF(
    (NOT aki_eligible AND aki_observed_mask != 0)
    OR (NOT ventilation_eligible AND ventilation_observed_mask != 0)
    OR (NOT vasopressor_eligible AND vasopressor_observed_mask != 0)
  ) = 0
  FROM final_targets
) AS 'An ineligible outcome has an active mask.';

ASSERT (
  SELECT COUNTIF(
    no_selected_event_label = 1
    AND (
      all_three_outcomes_observed != 1
      OR aki_label + ventilation_label + vasopressor_label != 0
    )
  ) = 0
  FROM final_targets
) AS 'Invalid no-selected-event flag.';

ASSERT (
  SELECT COUNTIF(
    aki_onset_within_1h_after_prediction
    AND aki_observed_mask_with_1h_buffer != 0
  ) = 0
  FROM final_targets
) AS 'Early AKI case incorrectly retained as a buffered negative.';

-- ============================================================
-- 11. SAVE — SINGLE UNIQUE created_at COLUMN
-- ============================================================

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2`
CLUSTER BY observation_cutoff_hours, dataset_split, stay_id
OPTIONS (
  description = 'Provisional multisnapshot multilabel targets. Surveillance and medication-status validation remain pending. Outcome/follow-up fields must not become predictors.'
)
AS
SELECT * FROM final_targets;

-- ============================================================
-- 12. REPORT A: NINE-ROW SUMMARY
-- ============================================================

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(*) AS snapshots,

  COUNTIF(aki_eligible) AS aki_eligible,
  SUM(aki_observed_mask) AS aki_observed,
  SUM(aki_label) AS aki_positive,

  COUNTIF(ventilation_eligible) AS ventilation_eligible,
  SUM(ventilation_observed_mask) AS ventilation_observed,
  SUM(ventilation_label) AS ventilation_positive,

  COUNTIF(vasopressor_eligible) AS vasopressor_eligible,
  SUM(vasopressor_observed_mask) AS vasopressor_observed,
  SUM(vasopressor_label) AS vasopressor_positive,

  SUM(no_selected_event_label) AS no_event_under_provisional_rules,

  COUNTIF(
    aki_label + ventilation_label + vasopressor_label > 1
  ) AS multiple_positive_outcomes,

  ROUND(
    100 * SAFE_DIVIDE(SUM(aki_label), SUM(aki_observed_mask)),
    2
  ) AS aki_prevalence_observed_pct,

  ROUND(
    100 * SAFE_DIVIDE(
      SUM(ventilation_label), SUM(ventilation_observed_mask)
    ),
    2
  ) AS ventilation_prevalence_observed_pct,

  ROUND(
    100 * SAFE_DIVIDE(
      SUM(vasopressor_label), SUM(vasopressor_observed_mask)
    ),
    2
  ) AS vasopressor_prevalence_observed_pct

FROM final_targets
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ============================================================
-- REPORT B: PATTERNS
-- NULL means at least one target has mask=0.
-- ============================================================

SELECT
  observation_cutoff_hours,
  dataset_split,
  fully_observed_multilabel_pattern,
  COUNT(*) AS patients
FROM final_targets
GROUP BY
  observation_cutoff_hours,
  dataset_split,
  fully_observed_multilabel_pattern
ORDER BY
  observation_cutoff_hours,
  dataset_split,
  fully_observed_multilabel_pattern;

-- ============================================================
-- REPORT C: AKI ONSET BASIS AND TIMING
-- ============================================================

SELECT
  observation_cutoff_hours,
  dataset_split,
  aki_definition_basis,
  aki_onset_stage,
  CASE
    WHEN time_from_prediction_to_aki < 1 THEN '[0,1)'
    WHEN time_from_prediction_to_aki < 6 THEN '[1,6)'
    WHEN time_from_prediction_to_aki < 12 THEN '[6,12)'
    WHEN time_from_prediction_to_aki < 18 THEN '[12,18)'
    ELSE '[18,24)'
  END AS onset_time_interval_hours,
  COUNT(*) AS aki_cases
FROM final_targets
WHERE aki_label = 1
GROUP BY
  observation_cutoff_hours,
  dataset_split,
  aki_definition_basis,
  aki_onset_stage,
  onset_time_interval_hours
ORDER BY
  observation_cutoff_hours,
  dataset_split,
  aki_definition_basis,
  aki_onset_stage,
  onset_time_interval_hours;

-- ============================================================
-- REPORT D: MASK REASONS FOR ALL THREE OUTCOMES
-- ============================================================

SELECT
  t.observation_cutoff_hours,
  t.dataset_split,
  r.outcome,
  r.mask_reason,
  COUNT(*) AS patients
FROM final_targets AS t
CROSS JOIN UNNEST([
  STRUCT('AKI' AS outcome, t.aki_mask_reason AS mask_reason),
  STRUCT('INVASIVE_VENTILATION', t.ventilation_mask_reason),
  STRUCT('VASOPRESSOR', t.vasopressor_mask_reason)
]) AS r
GROUP BY
  t.observation_cutoff_hours,
  t.dataset_split,
  r.outcome,
  r.mask_reason
ORDER BY
  t.observation_cutoff_hours,
  t.dataset_split,
  r.outcome,
  r.mask_reason;

-- ============================================================
-- COMPLETION
-- ============================================================

SELECT
  'STEP 5B COMPLETED: PROVISIONAL TARGET TABLE SAVED' AS status,
  COUNT(*) AS snapshot_rows,
  COUNT(DISTINCT subject_id) AS unique_patients,
  TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), started_at, SECOND)
    AS elapsed_seconds
FROM final_targets;