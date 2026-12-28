# MammoAssist v0.2.0 — build status

## Added in this build

- [x] Streamlit dashboard pages for overview, case viewer, model/validation, PACS/OHIF, and audit.
- [x] Four-view decoder/preprocessing contract and basic DICOM view/laterality checks.
- [x] Four-view PyTorch cross-view architecture scaffold.
- [x] Binary classification baseline training script using complete four-view cases.
- [x] ONNX export script and a FastAPI endpoint that refuses inference until training and patient-level split checks are recorded.
- [x] Orthanc REST and DICOMweb client adapters.
- [x] Orthanc and OHIF local Docker Compose configuration.
- [x] Research-only Basic Text SR writer and UI download for four DICOM source views.
- [x] Persistent SQLite audit events with hashed case references.
- [x] Patient-level split script, held-out metric/subgroup evaluation, model-card generator, and smoke tests.

## Still not a completed clinical AI system

- [ ] Trained project-specific weights are not supplied.
- [ ] Lesion localization training (bounding-box/segmentation labels and loss) is not implemented.
- [ ] Breast density training and validated density labels are not implemented.
- [ ] Calibration and calibrated malignancy probability are not implemented.
- [ ] No expert-reviewed BI-RADS estimation or clinical triage logic.
- [ ] No external cohort evaluation, confidence intervals, reader study, or prospective validation has been performed.
- [ ] No production authentication, authorization, TLS, secrets, security hardening, or hospital-PACS approval.
- [ ] DICOM SR writer has not been validated with an independent DICOM conformance validator in this build environment.
- [ ] No regulatory approval or clinical deployment.

## Verification performed in the build environment

- Python compile checks: passed.
- Automated tests: 5 passed.
- FastAPI `/health` and `/model/status` smoke tests: passed; model correctly reports unavailable because no trained weights are present.
- Patient-level split and held-out evaluation script smoke tests: passed on generated test fixtures (not medical data).
- Docker services were not started because Docker is not installed in the build environment.
- Streamlit and pydicom could not be installed into the build environment because package-network access was unavailable; install the declared requirements locally before running the full UI or SR export.
