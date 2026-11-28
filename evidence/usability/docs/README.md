# Eligibility-aware ICU next-event prediction

## Clinical usability extension

This package contains research-only synthetic clinical
demonstrations generated using the original trained V4
Transformer and eight comparator pipelines.

## Prediction contract

- Observation window: first 12 hours of ICU admission,
  using the original predictor observation boundary.
- Historical outcome eligibility: through hour 12.
- Prediction horizon: after hour 12 through hour 36.
- Maximum retained events: 512.
- Outcomes: no selected event, AKI, invasive ventilation,
  and vasopressor.
- Original TRAIN-only preprocessing remains frozen.
- Prior-event history is applied after model inference.

## Verification scope

Historical raw-event and portable-encoder reconstruction
was verified across 117 validation stays and 26,037
clinical events.

Portable historical replay uses an explicit timestamp
compatibility adapter. The new-input interface retains
its stricter timestamp safeguards.

The pooled feature matrix was reproduced exactly across
all 2,621 matched validation stays and 414 dimensions.

Logistic Regression validation predictions were
reproduced within numerical precision. All three
XGBoost validation predictions matched exactly.

The MOMENT grid adapter reproduced all 2,735 archived
TEST grids exactly.

All nine model pipelines produced actual predictions
from a shared synthetic clinical record.

CPU/GPU numerical agreement was achieved using strict
FP32 execution with the MHA fastpath disabled on GPU.
The original numerical tolerance was not relaxed.

## Interpretation

Gradient x Input attribution describes the model's
response to the supplied synthetic record. Absolute
attribution magnitude does not identify causal effects
or the direction of a clinical relationship.

## Computational efficiency

Latency results concern batch-size-one ensemble forward
inference, excluding preprocessing, checkpoint loading,
eligibility masking and attribution.

CUDA memory measurements are PyTorch allocator
measurements, not total device-wide memory consumption.

The 512-event input is a synthetic computational
stress test, not an additional clinical evaluation.

## Important limitations

This is not a validated clinical decision-support
system, medical device, or prospective clinical study.

The synthetic case has no observed ground-truth outcome.
Differences between model predictions do not demonstrate
comparative clinical accuracy.

The historical preprocessing parity sample does not
establish full-cohort raw-event parity or independent
external clinical validation.

No clinical deployment or treatment recommendation
is supported by this demonstration.

## Repository integration

The source-only notebook preserves implementation
cells without their executed outputs. It is not yet
a verified clean-runtime standalone notebook.

Original model checkpoints, fitted preprocessing
artifacts and authorized MIMIC-IV data remain separate.

Phase 6 must consolidate executable notebook entrypoints,
configuration loading and dependency documentation.

Phase 7 must complete repository-wide verification,
licensing and privacy review before release.

## Data protection

No real patient rows or patient-level evaluation
predictions are intentionally included.

The synthetic NPZ and CSV files are fictional inputs.
A manual source and metadata privacy review remains
required before any public release.
