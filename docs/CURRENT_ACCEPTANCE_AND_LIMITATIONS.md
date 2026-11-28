# Current acceptance and limitations (2026-11-28)

## Verified scope
- The full local Phase 7 tree preserved all 26 original GitHub files, rendered 17 historical SQL templates and one split audit, passed 20 tests, and matched 63 metric values plus 18 confidence interval endpoints in the available manuscript Table 3.
- U10 verified 20/20 checks, including 117 historical validation stays (26,037 active-component events), 2,621 exact pooled validation vectors, 2,735 exact MOMENT TEST grids, nine synthetic inference pipelines, five eligibility scenarios and controlled CPU/T4 numerical parity. M07 replayed nine trained MOMENT checkpoint TEST arrays and three ensemble outputs.
- The author-reported Phase 7D execution completed with exit code 0. All three refactored notebooks passed using authorized artifacts, exact encoder reconstruction passed, and all nine synthetic inference pipelines matched reference probabilities at tolerance 1e-5 (largest difference 1.5894571941954538e-07). The transcribed report and its provenance are in `verification/`.
- Observation [0,12), history through 12, strict-future target horizon (12,36). Earlier historical snapshot documentation is not the final target contract.

## Remaining reproducibility limitations
1. Original clinical artifacts remain external and may be spread over authorized accounts. Restricted datasets, fitted preprocessing and checkpoint files are not redistributed. Artifact access requires credentialed MIMIC-IV access and appropriate permissions.
2. Canonical historical SQL was rendered and source-reconciled, not executed anew against raw MIMIC-IV tables. The 117-stay active-component replay does not establish independent raw SQL extraction or full-cohort raw-to-sequence parity.
3. Recovered training engines and architecture configurations are not a certified one-command full training pipeline. All nine actual inference pipelines were verified, but no fresh nine-model training-from-scratch run was performed in the consolidated repository.
4. Original evaluation and interpretation sources are preserved. Complete exact portable replay of all weighted bootstrap RNG draws, attribution perturbation/stability runs and historical figure-generation workflows remains outstanding. Nine synthetic model checks are not a full nine-model refactored TEST replay.
5. Original MOMENT package and public backbone must be provided externally. Current config fingerprint was observed; full historical package/config identity was not independently re-established in Phase 7D.
6. Automated source and package screening is not institutional disclosure authorization. Confirm third-party license notices and weight terms, approved aggregate evidence, and author/institution project-code license before public release. No project-wide license has been assigned without approval.

## Scientific scope
Retrospective single-center MIMIC-IV study, outcome-enriched sample and three selected incident endpoints. TEST was previously evaluated, not a new independent confirmation. No prospective or external validation is claimed. Synthetic demonstrations have no ground-truth outcome; gradient-based explanations are not causal. Inference-only latency is not end-to-end clinical workflow latency. This is research software, not a validated clinical decision-support system.

## Private review only
The author authorized a private GitHub upload. Do not change repository visibility, publish a public release, or redistribute restricted weights, data or fitted artifacts until the relevant approvals are obtained. Earlier phase status records are preserved as dated historical evidence.


## Final R01–R06 verification update

See [final scoped reproducibility acceptance](FINAL_REPRODUCIBILITY_ACCEPTANCE.md) for the later full intermediate-sequence replay, clinical TEST target reconstruction, archived nine-model metric and independent bootstrap replay, interpretability aggregate reconciliation, and CPU-only Phase 8 acceptance. Earlier scope statements describe their dated verification stage. Full raw-to-model retraining and public disclosure are not certified.
