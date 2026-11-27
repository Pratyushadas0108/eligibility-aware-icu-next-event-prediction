-- Recovered successful child CREATE VIEW job, 2026-09-18.
CREATE VIEW `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_irregular_events_v1` AS
SELECT e.*
FROM `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.temporal_event_sequence_multilabel_v2` AS e
JOIN `{{RESEARCH_PROJECT}}.{{RESEARCH_DATASET}}.model30k_multicutoff_selection_v1` AS s
USING (stay_id, observation_cutoff_hours, dataset_split);
