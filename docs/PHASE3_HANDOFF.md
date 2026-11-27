# Phase 3 handoff: preprocessing modules and source lineage

Status: partial; model work may proceed against the existing verified encoded-input contract. Full raw-data reconstruction remains blocked by upstream source lineage.

| Module | Recovered source | Adaptation |
|---|---|---|
| target_only_adjudication.py | SHA-256 2399fd641ae9691add793a77e8c57e756266dcac28a0b07ca8c3566f9ddae78b | Corrected strict-future docstring |
| correction_sequence_loader.py | SHA-256 5410b67170f2888c837d58f980a274026d5fab644baca03c4949037a470a1eb5 | Original logic |
| pooled_features.py | SHA-256 37affd22fdbd73190cb870b791407fc7cb399b3e3dd5164e6928cefa2e847f33 | Explicit scaler arguments and imports; validate scaler dimensions |
| train_fit.py | 13_final notebook original cell 161, R149 | Portable fitting core; original roster, availability and source-manifest gates must be run upstream |
| patient_split_audit.sql | PaperChanges notebook original cell 60, R247 | Read-only aggregate validation, not split creation |

## Execution prerequisites
The sequence loader expects a local encoding_protocol.json, sequence_manifest.csv and split-specific target archive. The manifest paths must be valid local authorized paths, and shard hashes must match. The pooled module uses the original supervised TRAIN-fitted summary scaler mean and scale, not a new scaler fitted on test. The fitting core expects validated event frames with dataset_split, source_event_id, feature_name, unit, event_type, source_family, numeric_value, numeric_present, categorical_value. Fit before latest-512 truncation. It does not create the original events or the final encoded shards.

## Verified in local synthetic checks
Two target-only test functions passed. The recovered original loader and original pooling function passed synthetic alignment, padding, feature dimension, clipping, mean, last value and frequency checks. The portable adaptations have not yet been independently compared on authorized real data. No BigQuery execution performed.

## Outstanding original source recovery
- Original producer for approved_cohort_multisnapshot_v2 and model30k_multicutoff_selection_v1, plus exact original split seed.
- Original parent SQL and authoritative dependencies for clinical evidence, snapshots and endpoint construction. Some recovered child SQL depends on parent-script temporary tables.
- Complete original encoding and event extraction driver parity and authorized-data end-to-end run.
- Final privacy, license, and full pipeline review.

Historical notebook sources identify two previous recovery folders: 15_finaldraft/R246_remaining_methods and 15_finaldraft/R247_split_event_audit. Inspect those locally for original job SQL and aggregate audit provenance; never upload raw query logs or restricted outputs without reviewing them.
