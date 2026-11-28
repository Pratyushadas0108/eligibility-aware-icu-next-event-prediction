# Academic release checklist

**Current state: public pre-release.** Owner enabled public visibility before final disclosure review. Temporary private visibility is recommended until the privacy gates are satisfied. Do not tag or publish a versioned release yet.

| Gate | Required evidence | Status |
|---|---|---|
| Source integrity | Root manifest and synthetic tests | Local rerun recorded in publication audit |
| Notebook usability | Four artifact-free runs; authorized inference scope separately documented | See verification records |
| Remote CI | Successful fresh-install synthetic workflow | Prior run 46146507696 passed; updated snapshot requires fresh CI |
| Citation | Author names/order, ORCID and software metadata confirmed by authors | Author order and first-author ORCID confirmed by owner; other ORCIDs omitted |
| License | Original-code rights-holder approval and third-party review | MIT approved by owner and added; third-party review pending |
| Privacy | Review aggregate disclosure, original-source paths, all history, metadata and hidden refs | Automated/visible-history checks complete within recorded scope; manual approval pending |
| Manuscript | Final title, figures, metrics and availability statement aligned | Pending final manuscript approval |
| Public release | Approved public snapshot, version and immutable commit | Proposed v1.0.0; not tagged or published |

## Release sequence

1. Approve the final author list and project-owned code license. Add the root LICENSE only after approval.
2. Approve an explicit public file allowlist and review historical paths and aggregate derivatives. If historical files cannot be released, create a separate clean approved public snapshot rather than simply deleting files from the tip and exposing their history. Retain private provenance independently. Do not rewrite or discard private history without explicit approval.
3. Run integrity, synthetic tests, notebook checks and fresh-install CI on the intended release snapshot. Reconcile the manuscript against its exact commit.
4. Confirm third-party terms and any PhysioNet disclosure obligations. Confirm GitHub visibility, collaborators, branches, tags, pull requests, release assets and any hidden refs from a repository-owner environment.
5. After approvals, create the `v1.0.0` tag and release using the approved commit. Update citation version and date to the actual release. If desired, archive the approved software release in Zenodo and add its verified DOI only after registration.

Never publish restricted clinical data, patient-level predictions, fitted clinical artifacts or original trained weights without applicable permission. Do not claim a complete end-to-end clinical retraining reproduction or prospective validation. The original authorized inference parity and later custom-interface synthetic acceptance have different scopes. See `FINAL_REPRODUCIBILITY_ACCEPTANCE.md` and `PUBLICATION_PRIVACY_AUDIT.md`.
