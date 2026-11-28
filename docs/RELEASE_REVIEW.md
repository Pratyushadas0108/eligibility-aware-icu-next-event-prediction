# Private staging and release review

Do not publish this candidate or alter repository visibility until the authors approve the release.

Required review:
- Compare every path against the existing private GitHub base, preserve original code and resolve overlap deliberately.
- Recheck original source and notebook cells for embedded credentials, private paths, patient identifiers, and other restricted information. Output removal and extension screening are insufficient to certify privacy.
- Confirm MIMIC-IV data-use terms and authorization for distribution of any derived artifacts. No real patient data or fitted artifacts should be added by default.
- STraTS notice is retained in `licenses/STraTS-MIT.txt`; verify against original upstream revision and all copied/adapted portions. MOMENT source is external, not bundled; confirm original license, dependency licenses and model weight terms. Authors must select a license for their own code and approve its scope. No project-wide open-source license is invented here.
- Verify aggregate figures/tables against the final manuscript, including cohort, model labels, observation and horizon, and the previously evaluated TEST qualification. Avoid claiming performance from the synthetic case.
- Run new checkpoint-backed notebooks with authorized local artifacts, verify actual paths/configuration, and record clean-environment versions. Execute authorized SQL and full original pipeline checks if a full reproducibility claim is intended.
- Ensure the code availability statement accurately describes release scope and restrictions; no claim that all data, weights or end-to-end reproducibility are public.
