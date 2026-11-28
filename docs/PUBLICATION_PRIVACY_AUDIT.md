# Publication privacy and Git history review

Review date: 2026-11-28. Reviewed base commit: `afe111c1d969bc8ad0db0ad5c12ecdbe2071dd1f` (226 tracked files).

## Completed checks

- Reconstructed the private base snapshot from its accepted archive and subsequent integration transfers. All 225 manifest entries verified locally; 24/24 tests passed.
- Existing `scripts/phase7_screen.py` passed: prohibited artifact extensions, two allowlisted synthetic NPZ fixtures, identifier-like CSV headers/JSON keys, executed notebook cells and selected credential patterns.
- Inspected 30 visible main-branch commits and their recursive tree inventories. No prohibited checkpoint, raw-data archive, database or credential-file extensions were found by the filename screen. Nine unique blobs absent from the current tree were retrieved and checked for common private-key, GitHub, Google API and AWS credential patterns; no matches were found. All 30 visible commit author emails used GitHub noreply addresses.
- The API showed one visible branch and no releases. The tags endpoint was unavailable; tags and other refs cannot be certified absent.
- Local supplemental text scan found historical Drive path references in nine files and project-like SQL identifiers in eight files; these require final human review. No common quoted credential assignments were found in that supplemental scan.

## Remaining release gates

Automated screening is not a proof of absence of sensitive data or authorization to publish. Review the historical path references in `docs/PHASE7_ACCEPTANCE.md`, `scripts/phase7_authorized_acceptance.py`, `recovered_evaluation_sources/` and `evidence/usability/source/`, and the SQL/project references in `sql/` and `provenance/`. Confirm that exact paths, project identifiers, logs, aggregate precision-recall coordinates, confusion matrices and attribution outputs are approved for disclosure. Review binary figure contents and metadata and original source comments manually. Review remote tags, other refs, pull requests, release assets, repository metadata, security alerts and collaborators from an owner-controlled checkout. No comprehensive secret scanner or entitlement review has been completed; do not infer that inaccessible history or data are safe.

Do not expose the existing private Git history if any material in it cannot be shared. Prepare a clean approved public snapshot if necessary. Keep the original private repository and historical records intact. No clinical data or checkpoint access is needed for these release checks, and no disclosure approval is asserted.
