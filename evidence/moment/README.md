# MOMENT checkpoint reproducibility verification

## Scope

This evidence documents frozen-checkpoint inference replay
for three MOMENT-based model pipelines on the previously
evaluated matched TEST cohort of 2,735 ICU stays.

The three pipelines are:

- B02-A: Frozen pretrained MOMENT.
- B02-B: Fine-tuned pretrained MOMENT.
- B02-C: Trained random-initialized MOMENT.

Each pipeline uses seeds 2026, 2027 and 2028.

## Verification results

- Original checkpoint hashes: 9/9 matched.
- Strict checkpoint restoration: 9/9 passed.
- Individual prediction arrays: 9/9 exact matches.
- Ensemble predictions: 3/3 numerical tolerance matches.
- Patient ordering and ground-truth alignment: passed.
- Top-1 prediction agreement: 100%.
- All seven aggregate performance metrics reproduced.

## Numerical precision

Individual seed predictions matched exactly.
Ensemble predictions showed negligible floating-point
differences within the fixed comparison tolerances.

Probability row sums were independently checked.
The original predictions were not modified or renormalized.

## Experimental safeguards

No model training, preprocessing refitting, TEST-based
model selection, eligibility masking or calibration was
performed during the replay.

This is verification of a previously evaluated cohort,
not independent external or prospective validation.

## Data protection

This export contains aggregate metrics and verification
metadata only. It contains no patient identifiers,
patient-level predictions, clinical event records,
clinical representations or trained model checkpoints.

Original restricted artifacts remain in the authorized
research environment.

This evidence verifies the MOMENT checkpoint replay.
It does not independently establish raw-data pipeline
reproducibility or clinical deployment readiness.
