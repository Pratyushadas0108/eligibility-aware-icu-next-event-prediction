# Phase 5 — integration status

The portable modules are new adaptations, not claims of exact archival replay. Original source fragments are retained in recovered_evaluation_sources/ with SHA-256 lineage; these contain original Colab paths and require authorized local artifacts. They are not standalone commands. Do not run them blindly: they can write results, including restricted per-stay outputs, to the original research paths.

| Subphase | Local status | Remaining verification |
|---|---|---|
| 5A inference | Original TEST source recovered; encoded V4 interface | All nine frozen checkpoint replays |
| 5B metrics | Portable implementation tested | Archived metric parity |
| 5C nine-model comparison | Original Cell 85B and alignment utility | Full matched cohort replay |
| 5D/E bootstrap and Holm | Original Cell 86 recovered; portable paired AP bootstrap tested; centered approximate p-value matches original formula | Exact weighted bootstrap/RNG and all-metric parity |
| 5F masking | Tested known-history exclusion and unknown-history rejection | Archive parity and zero conflicts on authorized cohort |
| 5G rare events/history | Top-k recall utility | Original history-stratified source and replay |
| 5H calibration/historical | Classwise bin utility | Historical source integration; not final V4 calibration claim |
| 5I-K interpretability | Original event, hourly, MOMENT and cross-model runners recovered; generic attribution helpers tested | Full perturbation/stability source integration and replay |
| 5L demonstration | Encoded V4 inputs + explicit tri-state history, tested with random weights | Raw-input encoding, real checkpoints, comparator output, actual attribution/latency measurements |
| 5M figures | Original Cell 87 recovered | Portable plot data and regenerated figure parity |

Local combined test suite: 12 passed; scikit-learn penalty deprecation warning in local version. No clinical data or checkpoint inference used. Earlier Phase 3/4 files included as local overlay, not full GitHub checkout; existing repository files must be retained. Full MOMENT backbone dependency and Phase 3/4 parity remain unverified. Do not claim Phase 5 complete or release publicly on this basis. 
