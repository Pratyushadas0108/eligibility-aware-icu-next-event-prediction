# Eligibility-aware ICU next-event prediction

Private research reproducibility workspace for a retrospective MIMIC-IV v3.1 study. Repository construction is in progress; this is not yet a complete or validated reproduction release.

The primary task uses clinical observations before the 12-hour ICU landmark and predicts the earliest eligible selected event strictly within the subsequent 24 hours. Classes: no selected event, AKI, invasive ventilation, vasopressor initiation. The final matched benchmark includes 2,735 ICU stays and nine models. Archived predictions were replayed; this is not a new independent test cohort.

## Data access
Obtain MIMIC-IV v3.1 independently through credentialed PhysioNet access: https://physionet.org/content/mimiciv/3.1/. Do not commit patient records, identifiers, individual predictions, restricted derived arrays, checkpoints, credentials, or private notebook outputs. Code and approved aggregate evidence only, subject to disclosure and license review.

## Current status
See `docs/PHASE3_DATA_PIPELINE.md` for the data-pipeline source reconciliation, evidence and remaining prerequisites. Full clinical extraction, training and evaluation are not yet verified from this repository. No release or public visibility change is authorized at this stage.
