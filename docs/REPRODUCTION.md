# Reproduction paths

## A. Local synthetic verification

Install local tested dependencies and execute `python -m pytest -q`. Notebook 01 runs without authorized data; its displayed trained-model predictions are read from U10 evidence, not generated afresh. It recomputes the synthetic MOMENT grid, checks the pooled dimension and recalculates the eligibility scenarios. The toy encoder test uses invented normalization constants, never the original fitted values.

## B. Authorized synthetic checkpoint inference

Provide external artifacts as documented in ARTIFACT_ACCESS.md. Run notebooks 02 and 03 from the repository root (or notebooks directory). They verify hashes and compare resulting probabilities against U10 using the declared 1e-5 absolute tolerance, without changing checkpoints. V4 GPU inference uses highest float32 matmul precision with MHA fastpath disabled, following U09C. A different device/library/kernel may require investigation; do not increase the tolerance to force success. The original CPU/GPU verification applies only to the synthetic case and chosen runtime.

## C. Original research replay

The historical SQL, target-only adjudication, original sequence loader and TRAIN fit are now consolidated with the original GitHub base and must be run under authorized access. The archival notebooks/scripts preserve original logic, not an automated end-to-end workflow. They contain old Drive paths and potentially write restricted outputs. Inspect before running; do not blindly execute. The 117-stay parity sample was based on original active component outputs, not extraction directly from raw MIMIC source tables. Full raw-to-result reproduction is not yet certified.

M07 documented a frozen TEST checkpoint replay with 2,735 stays and 100% top-1 agreement across the three MOMENT variants. U10 documented the nine-model synthetic demonstration. The original manuscript evidence contains the full matched TEST aggregate metrics, per-class results, confidence intervals, paired comparisons, precision-recall coordinates and selected attribution evidence. The 512-event case is a compute stress test, not clinical evaluation.

For the new refactored adapters, the author-reported Phase 7D artifact-backed CPU run passed all three notebooks, exact encoder reconstruction and all nine pipeline checks. See `verification/phase7_authorized_acceptance_report.json` and its provenance note. The archived U-series source cells retain the original intermediate stops, dependencies and historical file paths; do not mistake them for the three clean notebooks. The two authorized notebooks skip explicitly when ICU_ARTIFACT_DIR is unset.


## Final R01–R06 verification update

See [final scoped reproducibility acceptance](FINAL_REPRODUCIBILITY_ACCEPTANCE.md) for the later full intermediate-sequence replay, clinical TEST target reconstruction, archived nine-model metric and independent bootstrap replay, interpretability aggregate reconciliation, and CPU-only Phase 8 acceptance. Earlier scope statements describe their dated verification stage. Full raw-to-model retraining and public disclosure are not certified.


## D. Researcher-provided inputs

Run `notebooks/04_researcher_input_to_prediction.ipynb` from the repository root or notebooks directory. See `examples/custom_inputs/README.md` for the exact CSV/JSON and history contract. Default mode uses the actual V4 architecture with random weights and artificial preprocessing; it verifies input/output usability, not research performance. Authorized mode uses the original frozen TRAIN preprocessing and checkpoint adapters without fitting new statistics. Choose `MODEL_GROUPS_TO_RUN = MODEL_GROUPS` for all nine models when every artifact and the original MOMENT package are available. Never put clinical files or output into Git. The original notebooks 02–03 still provide fixed-case parity checks, and the new wrapper requires its own authorized acceptance. No raw-to-training workflow is implied.
