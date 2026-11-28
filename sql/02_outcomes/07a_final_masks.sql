-- ============================================================
-- STEP 7A
-- FREEZE FINAL MULTILABEL TARGETS AND OBSERVATION MASKS
--
-- Creates:
--   multilabel_outcomes_multisnapshot_v2_1
--
-- Main labels remain independent:
--   AKI
--   INVASIVE_VENTILATION
--   VASOPRESSOR
--
-- AKI negative observation requires:
--   complete administrative follow-up
--   creatinine KDIGO evidence in final 6 hours
--   urine-output KDIGO evidence in final 6 hours
--
-- Treatment negatives require complete administrative follow-up.
-- ============================================================

DECLARE started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP();

-- ------------------------------------------------------------
-- 1. CHECK INPUTS AND PROTECT DESTINATION
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) = 3
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name IN (
    'multilabel_outcomes_multisnapshot_v2',
    'prediction_snapshots_multilabel_v2',
    'aki_evidence_multisnapshot_v2'
  )
) AS 'Required target or AKI evidence table is missing.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
  WHERE table_name = 'multilabel_outcomes_multisnapshot_v2_1'
) AS 'Final target table already exists. Nothing was overwritten.';

-- ------------------------------------------------------------
-- 2. FINAL-SIX-HOUR AKI SURVEILLANCE
--
-- Window:
--   [horizon_end - 6 hours, horizon_end)
--
-- This is used only to confirm observable AKI negatives.
-- It does not change positive labels.
-- ------------------------------------------------------------

CREATE TEMP TABLE aki_final_surveillance AS
SELECT
  outcomes.stay_id,
  outcomes.observation_cutoff_hours,

  COUNTIF(
    evidence.creatinine_component_available IS TRUE
  ) > 0 AS creatinine_evidence_final_6h,

  COUNTIF(
    evidence.urine_component_available IS TRUE
  ) > 0 AS urine_evidence_final_6h,

  COUNTIF(
    evidence.crrt_component_available IS TRUE
  ) > 0 AS crrt_evidence_final_6h,

  COUNTIF(
    evidence.creatinine_component_available IS TRUE
  ) AS creatinine_component_rows_final_6h,

  COUNTIF(
    evidence.urine_component_available IS TRUE
  ) AS urine_component_rows_final_6h,

  COUNTIF(
    evidence.crrt_component_available IS TRUE
  ) AS crrt_component_rows_final_6h

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2`
  AS outcomes

LEFT JOIN
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.aki_evidence_multisnapshot_v2`
  AS evidence

  ON outcomes.stay_id = evidence.stay_id

 AND evidence.event_time >= DATETIME_SUB(
   outcomes.horizon_end,
   INTERVAL 6 HOUR
 )

 AND evidence.event_time < outcomes.horizon_end

GROUP BY
  outcomes.stay_id,
  outcomes.observation_cutoff_hours;

ASSERT (
  SELECT COUNT(*) FROM aki_final_surveillance
) = (
  SELECT COUNT(*)
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2`
) AS 'AKI surveillance does not cover every snapshot.';

-- ------------------------------------------------------------
-- 3. RECOMPUTE FINAL OUTCOME MASKS
-- ------------------------------------------------------------

CREATE TEMP TABLE final_mask_core AS
SELECT
  outcomes.* EXCEPT (
    aki_observed_mask,
    aki_observed_mask_with_1h_buffer,
    ventilation_observed_mask,
    vasopressor_observed_mask,
    aki_mask_reason,
    ventilation_mask_reason,
    vasopressor_mask_reason,
    fully_observed_multilabel_pattern,
    all_three_outcomes_observed,
    no_selected_event_label,
    next_selected_event_type,
    next_selected_event_observed_mask,
    time_to_next_selected_event,
    target_validation_status,
    aki_negative_surveillance_rule,
    treatment_negative_surveillance_rule,
    created_at
  ),

  surveillance.creatinine_evidence_final_6h,
  surveillance.urine_evidence_final_6h,
  surveillance.crrt_evidence_final_6h,
  surveillance.creatinine_component_rows_final_6h,
  surveillance.urine_component_rows_final_6h,
  surveillance.crrt_component_rows_final_6h,

  CASE
    WHEN outcomes.aki_eligible IS FALSE THEN 0
    WHEN outcomes.aki_label = 1 THEN 1
    WHEN outcomes.administrative_complete_followup IS TRUE
      AND surveillance.creatinine_evidence_final_6h IS TRUE
      AND surveillance.urine_evidence_final_6h IS TRUE
      THEN 1
    ELSE 0
  END AS aki_observed_mask,

  CASE
    WHEN outcomes.aki_eligible IS FALSE THEN 0

    WHEN outcomes.aki_label = 1
      AND outcomes.aki_onset_within_1h_after_prediction IS TRUE
      THEN 0

    WHEN outcomes.aki_label_with_1h_buffer = 1
      THEN 1

    WHEN outcomes.administrative_complete_followup IS TRUE
      AND surveillance.creatinine_evidence_final_6h IS TRUE
      AND surveillance.urine_evidence_final_6h IS TRUE
      THEN 1

    ELSE 0
  END AS aki_observed_mask_with_1h_buffer,

  CASE
    WHEN outcomes.ventilation_eligible IS FALSE THEN 0
    WHEN outcomes.ventilation_label = 1 THEN 1
    WHEN outcomes.administrative_complete_followup IS TRUE THEN 1
    ELSE 0
  END AS ventilation_observed_mask,

  CASE
    WHEN outcomes.vasopressor_eligible IS FALSE THEN 0
    WHEN outcomes.vasopressor_label = 1 THEN 1
    WHEN outcomes.administrative_complete_followup IS TRUE THEN 1
    ELSE 0
  END AS vasopressor_observed_mask,

  CASE
    WHEN outcomes.aki_eligible IS FALSE
      THEN 'ALREADY_PRESENT_BEFORE_PREDICTION'

    WHEN outcomes.aki_label = 1
      THEN 'EVENT_OBSERVED'

    WHEN outcomes.administrative_complete_followup IS FALSE
      AND outcomes.administrative_followup_end_reason = 'DEATH'
      THEN 'DEATH_BEFORE_EVENT'

    WHEN outcomes.administrative_complete_followup IS FALSE
      THEN CONCAT(
        outcomes.administrative_followup_end_reason,
        '_BEFORE_HORIZON'
      )

    WHEN surveillance.creatinine_evidence_final_6h IS FALSE
      AND surveillance.urine_evidence_final_6h IS FALSE
      THEN 'MISSING_FINAL_CREATININE_AND_URINE_SURVEILLANCE'

    WHEN surveillance.creatinine_evidence_final_6h IS FALSE
      THEN 'MISSING_FINAL_CREATININE_SURVEILLANCE'

    WHEN surveillance.urine_evidence_final_6h IS FALSE
      THEN 'MISSING_FINAL_URINE_SURVEILLANCE'

    ELSE 'OBSERVED_NEGATIVE'
  END AS aki_mask_reason,

  CASE
    WHEN outcomes.ventilation_eligible IS FALSE
      THEN 'ALREADY_PRESENT_BEFORE_PREDICTION'

    WHEN outcomes.ventilation_label = 1
      THEN 'EVENT_OBSERVED'

    WHEN outcomes.administrative_complete_followup IS TRUE
      THEN 'OBSERVED_NEGATIVE'

    WHEN outcomes.administrative_followup_end_reason = 'DEATH'
      THEN 'DEATH_BEFORE_EVENT'

    ELSE CONCAT(
      outcomes.administrative_followup_end_reason,
      '_BEFORE_HORIZON'
    )
  END AS ventilation_mask_reason,

  CASE
    WHEN outcomes.vasopressor_eligible IS FALSE
      THEN 'ALREADY_PRESENT_BEFORE_PREDICTION'

    WHEN outcomes.vasopressor_label = 1
      THEN 'EVENT_OBSERVED'

    WHEN outcomes.administrative_complete_followup IS TRUE
      THEN 'OBSERVED_NEGATIVE'

    WHEN outcomes.administrative_followup_end_reason = 'DEATH'
      THEN 'DEATH_BEFORE_EVENT'

    ELSE CONCAT(
      outcomes.administrative_followup_end_reason,
      '_BEFORE_HORIZON'
    )
  END AS vasopressor_mask_reason

FROM
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2`
  AS outcomes

JOIN aki_final_surveillance AS surveillance
USING (stay_id, observation_cutoff_hours);

-- ------------------------------------------------------------
-- 4. FULLY OBSERVED MULTILABEL STATE
-- ------------------------------------------------------------

CREATE TEMP TABLE final_patterns AS
SELECT
  *,

  IF(
    aki_observed_mask = 1
    AND ventilation_observed_mask = 1
    AND vasopressor_observed_mask = 1,
    1,
    0
  ) AS all_three_outcomes_observed,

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

  IF(
    aki_observed_mask = 1
    AND ventilation_observed_mask = 1
    AND vasopressor_observed_mask = 1
    AND aki_label = 0
    AND ventilation_label = 0
    AND vasopressor_label = 0,
    1,
    0
  ) AS no_selected_event_label

FROM final_mask_core;

-- ------------------------------------------------------------
-- 5. CONSERVATIVE NEXT-EVENT TARGET
--
-- The optional next-event target is observable only when all
-- three component outcomes are observable.
-- Multilabel targets remain unchanged.
-- ------------------------------------------------------------

CREATE TEMP TABLE final_targets AS
SELECT
  *,

  CASE
    WHEN all_three_outcomes_observed = 0 THEN NULL

    WHEN next_selected_event_time IS NULL
      THEN 'NO_SELECTED_EVENT'

    WHEN aki_label = 1
      AND aki_onset_time = next_selected_event_time
      THEN 'AKI'

    WHEN ventilation_label = 1
      AND ventilation_onset_time = next_selected_event_time
      THEN 'INVASIVE_VENTILATION'

    WHEN vasopressor_label = 1
      AND vasopressor_onset_time = next_selected_event_time
      THEN 'VASOPRESSOR'

    ELSE NULL
  END AS next_selected_event_type,

  all_three_outcomes_observed
    AS next_selected_event_observed_mask,

  IF(
    all_three_outcomes_observed = 1
    AND next_selected_event_time IS NOT NULL,

    DATETIME_DIFF(
      next_selected_event_time,
      prediction_time,
      SECOND
    ) / 3600.0,

    NULL
  ) AS time_to_next_selected_event,

  'FINAL_V2_1' AS target_validation_status,

  CONCAT(
    'POSITIVE_OR_COMPLETE_FOLLOWUP_WITH_',
    'CREATININE_AND_URINE_EVIDENCE_IN_FINAL_6H'
  ) AS aki_negative_surveillance_rule,

  CONCAT(
    'POSITIVE_OR_COMPLETE_ADMINISTRATIVE_FOLLOWUP_',
    'WITH_VALIDATED_SOURCE_CAPTURE'
  ) AS treatment_negative_surveillance_rule,

  CURRENT_TIMESTAMP() AS created_at

FROM final_patterns;

-- ------------------------------------------------------------
-- 6. CRITICAL VALIDATIONS
-- ------------------------------------------------------------

ASSERT (
  SELECT COUNT(*) FROM final_targets
) = (
  SELECT COUNT(*)
  FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2`
) AS 'Final target row count changed.';

ASSERT (
  SELECT COUNT(*) = 0
  FROM (
    SELECT
      stay_id,
      observation_cutoff_hours
    FROM final_targets
    GROUP BY stay_id, observation_cutoff_hours
    HAVING COUNT(*) > 1
  )
) AS 'Duplicate final snapshot targets were found.';

ASSERT (
  SELECT COUNTIF(
    aki_label NOT IN (0, 1)
    OR ventilation_label NOT IN (0, 1)
    OR vasopressor_label NOT IN (0, 1)
    OR aki_observed_mask NOT IN (0, 1)
    OR ventilation_observed_mask NOT IN (0, 1)
    OR vasopressor_observed_mask NOT IN (0, 1)
  ) = 0
  FROM final_targets
) AS 'A label or target mask is not binary.';

ASSERT (
  SELECT COUNTIF(
    (aki_label = 1 AND aki_observed_mask != 1)
    OR (
      ventilation_label = 1
      AND ventilation_observed_mask != 1
    )
    OR (
      vasopressor_label = 1
      AND vasopressor_observed_mask != 1
    )
  ) = 0
  FROM final_targets
) AS 'A positive label is marked unobserved.';

ASSERT (
  SELECT COUNTIF(
    (aki_label = 1 AND aki_eligible IS FALSE)
    OR (
      ventilation_label = 1
      AND ventilation_eligible IS FALSE
    )
    OR (
      vasopressor_label = 1
      AND vasopressor_eligible IS FALSE
    )
  ) = 0
  FROM final_targets
) AS 'A positive label is marked ineligible.';

ASSERT (
  SELECT COUNTIF(
    (
      aki_label = 1
      AND (
        aki_onset_time < prediction_time
        OR aki_onset_time >= horizon_end
        OR aki_onset_time >= administrative_followup_end
      )
    )
    OR (
      ventilation_label = 1
      AND (
        ventilation_onset_time < prediction_time
        OR ventilation_onset_time >= horizon_end
        OR ventilation_onset_time >= administrative_followup_end
      )
    )
    OR (
      vasopressor_label = 1
      AND (
        vasopressor_onset_time < prediction_time
        OR vasopressor_onset_time >= horizon_end
        OR vasopressor_onset_time >= administrative_followup_end
      )
    )
  ) = 0
  FROM final_targets
) AS 'A positive onset falls outside its valid outcome window.';

ASSERT (
  SELECT COUNTIF(
    no_selected_event_label = 1
    AND NOT (
      all_three_outcomes_observed = 1
      AND aki_label = 0
      AND ventilation_label = 0
      AND vasopressor_label = 0
    )
  ) = 0
  FROM final_targets
) AS 'An invalid no-selected-event label was found.';

-- ------------------------------------------------------------
-- 7. SAVE FINAL TARGET TABLE
-- ------------------------------------------------------------

CREATE TABLE
  `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1`
CLUSTER BY
  stay_id,
  observation_cutoff_hours
AS
SELECT *
FROM final_targets;

-- ------------------------------------------------------------
-- REPORT 1: FINAL OUTCOME DISTRIBUTION
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  COUNT(*) AS snapshots,

  COUNTIF(aki_eligible) AS aki_eligible,
  SUM(aki_label) AS aki_positive,
  SUM(aki_observed_mask) AS aki_observed,

  COUNTIF(ventilation_eligible)
    AS ventilation_eligible,
  SUM(ventilation_label)
    AS ventilation_positive,
  SUM(ventilation_observed_mask)
    AS ventilation_observed,

  COUNTIF(vasopressor_eligible)
    AS vasopressor_eligible,
  SUM(vasopressor_label)
    AS vasopressor_positive,
  SUM(vasopressor_observed_mask)
    AS vasopressor_observed,

  SUM(no_selected_event_label)
    AS fully_observed_no_selected_event

FROM final_targets
GROUP BY observation_cutoff_hours, dataset_split
ORDER BY observation_cutoff_hours, dataset_split;

-- ------------------------------------------------------------
-- REPORT 2: AKI MASK REASONS
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  aki_mask_reason,
  COUNT(*) AS snapshots
FROM final_targets
GROUP BY
  observation_cutoff_hours,
  dataset_split,
  aki_mask_reason
ORDER BY
  observation_cutoff_hours,
  dataset_split,
  snapshots DESC;

-- ------------------------------------------------------------
-- REPORT 3: FULLY OBSERVED MULTILABEL PATTERNS
-- ------------------------------------------------------------

SELECT
  observation_cutoff_hours,
  dataset_split,
  fully_observed_multilabel_pattern,
  COUNT(*) AS snapshots
FROM final_targets
WHERE all_three_outcomes_observed = 1
GROUP BY
  observation_cutoff_hours,
  dataset_split,
  fully_observed_multilabel_pattern
ORDER BY
  observation_cutoff_hours,
  dataset_split,
  fully_observed_multilabel_pattern;

-- ------------------------------------------------------------
-- COMPLETION
-- ------------------------------------------------------------

SELECT
  'STEP 7A COMPLETED: FINAL TARGETS FROZEN' AS status,
  COUNT(*) AS snapshot_rows,
  COUNT(DISTINCT subject_id) AS unique_patients,
  SUM(no_selected_event_label)
    AS fully_observed_no_event_snapshots,
  TIMESTAMP_DIFF(
    CURRENT_TIMESTAMP(),
    started_at,
    SECOND
  ) AS elapsed_seconds
FROM final_targets;
