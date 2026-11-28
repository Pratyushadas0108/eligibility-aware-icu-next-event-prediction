# Licensing decision and approval gate

**Status: approval pending.** No project-wide license is granted by this document or by private repository access.

Recommended license for original project-owned source code: MIT, provided all rights holders and the institution confirm that this is appropriate and that the project has authority to grant it. The official license text is available at https://opensource.org/license/mit. Confirm the legal copyright holder and year before adding a root LICENSE file. Review whether any institutional obligations or coauthor ownership apply. Do not add a license to materials owned by others without permission.

- The retained STraTS notice is `licenses/STraTS-MIT.txt`. The upstream repository (https://github.com/sindhura97/STraTS) identifies MIT licensing. Confirm the precise adapted revision and preserve all applicable notices.
- MOMENT is an external dependency, not bundled here. The upstream research NOTICE (https://github.com/moment-timeseries-foundation-model/moment-research/blob/main/NOTICE) includes MIT terms. Confirm the original package revision, model-specific license and weights terms before redistribution.
- MIMIC-IV is credentialed data. Its data-use conditions are separate from a software license. PhysioNet's sharing guidance (https://physionet.org/about/publish/) requires derived resources from credentialed sources to be handled under the relevant agreement. A software license does not authorize redistribution of clinical records, patient-level derivatives, fitted artifacts or checkpoints.
- Aggregate results, figures, historical source files, project identifiers and provenance must undergo disclosure review. A private GitHub repository is not a substitute for credentialed data access.

Before release, obtain explicit rights-holder/institutional approval for the license scope, author/citation metadata, third-party notices, data governance and the final public file set. Record the approved decision, then add the actual root LICENSE and update CITATION.cff if appropriate. Keep the repository private until these gates are met.
