-- Recovered successful multicutoff sampling script, reformatted portable transcription.
-- Original source SHA-256: 2faec24c40241cc0c190dae56976ca441134bbcb868cb8a211e9965cc895e416
-- Run in US, on a fresh authorized research dataset. Historical outcome-enriched cohort.
DECLARE project_id STRING DEFAULT '{{RESEARCH_PROJECT}}';
DECLARE dataset_id STRING DEFAULT '{{RESEARCH_DATASET}}';
DECLARE approved_column_list STRING;
ASSERT (SELECT COUNT(*)=0 FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
WHERE table_name IN ('model30k_multicutoff_selection_v1','model30k_multicutoff_targets_v1','model30k_multicutoff_hourly_v1','model30k_multicutoff_audit_v1')) AS 'A v1 destination already exists.';
ASSERT (SELECT COUNT(*)=4 FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.TABLES`
WHERE table_name IN ('multilabel_outcomes_multisnapshot_v2_1','dense_model_export_multisnapshot_v2','model30k_maxevent_hourly_predictors_12h_v1','final_dataset_audit_multisnapshot_v2')) AS 'Required source objects missing.';
CREATE TEMP TABLE quotas AS SELECT 'TRAIN' AS dataset_split,21000 AS target_stays UNION ALL SELECT 'VALIDATION',4500 UNION ALL SELECT 'TEST',4500;
CREATE TEMP TABLE candidates AS
SELECT t.subject_id,t.hadm_id,t.stay_id,t.observation_cutoff_hours,t.dataset_split,
GREATEST(COALESCE(t.aki_label,0),COALESCE(t.ventilation_label,0),COALESCE(t.vasopressor_label,0)) AS any_selected_event,
q.target_stays,FARM_FINGERPRINT(CONCAT('MIMIC_MODEL30K_V1|',CAST(t.observation_cutoff_hours AS STRING),'|',t.dataset_split,'|',CAST(t.stay_id AS STRING))) AS deterministic_key
FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1` t JOIN quotas q USING(dataset_split)
WHERE t.observation_cutoff_hours IN (12,15,18);
ASSERT (SELECT COUNT(*)=0 FROM (SELECT observation_cutoff_hours,dataset_split,COUNTIF(any_selected_event=1) AS event_stays,ANY_VALUE(target_stays) AS target_stays FROM candidates GROUP BY 1,2) WHERE event_stays>target_stays) AS 'Event-positive quota exceeded.';
ASSERT (SELECT COUNT(*)=0 FROM (SELECT observation_cutoff_hours,dataset_split,COUNT(*) AS available_stays,ANY_VALUE(target_stays) AS target_stays FROM candidates GROUP BY 1,2) WHERE available_stays<target_stays) AS 'Insufficient stays.';
CREATE TEMP TABLE ranked_candidates AS
SELECT c.*,COUNTIF(any_selected_event=1) OVER(PARTITION BY observation_cutoff_hours,dataset_split) AS event_stays_in_split,
IF(any_selected_event=0,ROW_NUMBER() OVER(PARTITION BY observation_cutoff_hours,dataset_split,any_selected_event ORDER BY deterministic_key,stay_id),NULL) AS zero_event_rank FROM candidates c;
CREATE TABLE `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_selection_v1` CLUSTER BY observation_cutoff_hours,dataset_split,stay_id AS
SELECT subject_id,hadm_id,stay_id,observation_cutoff_hours,dataset_split,any_selected_event,
CASE WHEN any_selected_event=1 THEN 'ALL_AVAILABLE_EVENT_STAYS' ELSE 'DETERMINISTIC_ZERO_EVENT_FILLER' END AS sampling_stratum,
deterministic_key,CURRENT_TIMESTAMP() AS selection_created_at
FROM ranked_candidates WHERE any_selected_event=1 OR zero_event_rank<=target_stays-event_stays_in_split;
ASSERT (SELECT COUNT(*)=0 FROM (SELECT observation_cutoff_hours,dataset_split,COUNT(*) AS selected_stays FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_selection_v1` GROUP BY 1,2) x JOIN quotas q USING(dataset_split) WHERE selected_stays!=q.target_stays) AS 'Incorrect split quota.';
ASSERT (SELECT COUNT(*)=90000 AND COUNT(*)=COUNT(DISTINCT CONCAT(CAST(stay_id AS STRING),':',CAST(observation_cutoff_hours AS STRING))) FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_selection_v1`) AS 'Expected 90000 unique stay-cutoffs.';
ASSERT (SELECT COUNT(*)=0 FROM (SELECT observation_cutoff_hours,dataset_split,COUNTIF(any_selected_event=1) AS selected_events FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_selection_v1` GROUP BY 1,2) s JOIN (SELECT observation_cutoff_hours,dataset_split,COUNTIF(any_selected_event=1) AS available_events FROM candidates GROUP BY 1,2) a USING(observation_cutoff_hours,dataset_split) WHERE selected_events!=available_events) AS 'Not every event-positive stay retained.';
CREATE VIEW `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_targets_v1` AS
SELECT t.* FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.multilabel_outcomes_multisnapshot_v2_1` t JOIN `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_selection_v1` s USING(subject_id,hadm_id,stay_id,observation_cutoff_hours,dataset_split);
SET approved_column_list=(SELECT STRING_AGG(FORMAT('h.`%s`',column_name),',\n  ' ORDER BY ordinal_position) FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS` WHERE table_name='model30k_maxevent_hourly_predictors_12h_v1');
EXECUTE IMMEDIATE FORMAT('''
CREATE VIEW `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_hourly_v1` AS SELECT %s
FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.dense_model_export_multisnapshot_v2` h JOIN `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_selection_v1` s USING(stay_id,observation_cutoff_hours,dataset_split)
WHERE h.observation_cutoff_hours IN (12,15,18)
''',approved_column_list);
ASSERT (SELECT COUNT(*)=254 FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.INFORMATION_SCHEMA.COLUMNS` WHERE table_name='model30k_multicutoff_hourly_v1') AS 'Expected 254 columns.';
ASSERT (SELECT COUNT(*)=1350000 FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_hourly_v1`) AS 'Expected 1350000 hourly rows.';
ASSERT (SELECT COUNT(*)=0 FROM (SELECT stay_id,observation_cutoff_hours,hour_index,COUNT(*) AS n FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_hourly_v1` GROUP BY 1,2,3 HAVING n!=1)) AS 'Duplicate hourly rows.';
ASSERT (SELECT COUNT(*)=0 FROM (SELECT stay_id,observation_cutoff_hours,COUNT(*) AS hourly_rows,MIN(hour_index) AS min_hour,MAX(hour_index) AS max_hour FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_hourly_v1` GROUP BY 1,2) WHERE hourly_rows!=observation_cutoff_hours OR min_hour!=0 OR max_hour!=observation_cutoff_hours-1) AS 'Incomplete sequence.';
ASSERT (SELECT COUNT(*)=0 FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_hourly_v1` WHERE hour_start>=hour_end OR hour_end>prediction_time) AS 'Invalid predictor hour.';
ASSERT (SELECT COUNT(*)=0 FROM (SELECT subject_id,COUNT(DISTINCT dataset_split) AS split_count FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_targets_v1` GROUP BY subject_id HAVING split_count>1)) AS 'Cross-split patient.';
ASSERT (SELECT COUNT(*)=0 FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_targets_v1`
WHERE (aki_label=1 AND (aki_observed_mask!=1 OR NOT aki_eligible)) OR (ventilation_label=1 AND (ventilation_observed_mask!=1 OR NOT ventilation_eligible)) OR (vasopressor_label=1 AND (vasopressor_observed_mask!=1 OR NOT vasopressor_eligible))) AS 'Positive label ineligible or unobserved.';
CREATE TABLE `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_audit_v1` AS
SELECT t.observation_cutoff_hours,t.dataset_split,COUNT(*) AS target_rows,
COUNTIF(GREATEST(t.aki_label,t.ventilation_label,t.vasopressor_label)=1) AS event_stays,
COUNTIF(GREATEST(t.aki_label,t.ventilation_label,t.vasopressor_label)=0) AS zero_positive_stays,
COUNTIF(t.aki_label=1) AS aki_positive,COUNTIF(t.ventilation_label=1) AS ventilation_positive,COUNTIF(t.vasopressor_label=1) AS vasopressor_positive,
COUNTIF(t.aki_observed_mask=1) AS aki_observed,COUNTIF(t.ventilation_observed_mask=1) AS ventilation_observed,COUNTIF(t.vasopressor_observed_mask=1) AS vasopressor_observed,
ROUND(100*SAFE_DIVIDE(COUNTIF(GREATEST(t.aki_label,t.ventilation_label,t.vasopressor_label)=1),COUNT(*)),2) AS event_percentage,
t.observation_cutoff_hours*COUNT(*) AS expected_hourly_rows,CURRENT_TIMESTAMP() AS audit_created_at
FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_targets_v1` t GROUP BY 1,2;
SELECT * FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_audit_v1` ORDER BY observation_cutoff_hours,CASE dataset_split WHEN 'TRAIN' THEN 1 WHEN 'VALIDATION' THEN 2 ELSE 3 END;
SELECT 'MULTICUTOFF DATASET READY' AS status,(SELECT COUNT(*) FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_targets_v1`) AS target_rows,(SELECT COUNT(*) FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_hourly_v1`) AS hourly_rows,244 AS approved_predictors;
