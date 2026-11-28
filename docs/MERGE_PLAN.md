# Existing GitHub base and merge plan

Repository: `Pratyushadas0108/eligibility-aware-icu-next-event-prediction` (private, main). The connector returned the main tree identifier `c2efd548b91fde9ca9019ecb71910ffe32f84858`. No remote modification has been performed.

The overlay contains all 78 Phase 3–5 archive files, original U10/M07 evidence, selected aggregate manuscript files and new Phase 6 code/docs. It does not contain every original GitHub file. Existing files must be retained. In particular preserve `src/eligibility/target_only_adjudication.py`, `src/preprocessing/correction_sequence_loader.py`, `src/preprocessing/pooled_features.py`, `src/preprocessing/train_fit.py`, `src/models/effective_number_loss.py`, `tests/test_target_only.py`, original phase lineage docs and SQL files already present. See SQL_EXECUTION_ORDER.md.

Known overlap includes README.md, .gitignore, render_sql.py, sql/01_cohort/01_cohort_and_splits.sql and sql/05_snapshots/02_outcome_enriched_sampling.sql. The new README and .gitignore are proposed replacements; the two SQL overlaps may be expanded variants and must be diffed, not silently overwritten.

Before merging, use a clean checkout of the existing repository on a staging branch, compare against the overlay, and retain all non-overlapping base files. `python scripts/compare_checkout.py /path/to/checkout` reports new, equal and differing paths without changing anything. Review conflicts and incorporate intentionally. The final Phase 8 upload must use a reviewed full tree; this archive is not that release.
