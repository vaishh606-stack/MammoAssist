# MammoAssist — Mammography Research Platform Prototype

**Version 0.2.0** adds the remaining engineering scaffolds around the original four-view Streamlit workspace: a multi-view PyTorch architecture, model-gated FastAPI/ONNX inference service, Orthanc/DICOMweb and OHIF configuration, experimental Basic Text SR generation, patient-level splitting, research metric/subgroup evaluation, model-card generation, and persistent local audit events.

> **Research software only. Not for screening, diagnosis, triage, treatment decisions, or patient care.** No trained or clinically validated model weights are included. The included classifier architecture is untrained until you train it on a properly licensed dataset. The localization and density heads are not trained by the supplied baseline training script. Model outputs must not be interpreted as clinical probabilities or BI-RADS categories. Use only de-identified test data that you are authorized to process.

## 1. What's included

| Component | State | Notes |
|---|---|---|
| Streamlit dashboard | Included | Overview, four-view viewer, model/validation, PACS/OHIF and audit pages |
| Image intake | Included | PNG/JPEG/TIFF/DICOM decode; four-view assignment |
| Technical checks | Basic | Pixel dimensions, contrast warning, DICOM laterality/view-tag comparison; not clinical QA |
| Preprocessing contract | Included | Fixed `[1,4,1,H,W]` input tensor; simple resize only, no validated breast crop |
| Four-view model | Architecture scaffold | Shared CNN encoder, attention across four view vectors, raw classification/density/heatmap heads |
| Baseline training | Included | Binary case classifier; requires a patient-separated manifest and local dataset files |
| ONNX export and API | Included | Fail-closed when no trained weights or patient-level split evidence exists |
| Orthanc PACS | Config included | Local Docker test archive with DICOMweb plugin |
| OHIF viewer | Config included | DICOMweb datasource configuration |
| DICOM SR | Experimental | Basic Text SR research writer; validate with an independent DICOM conformance tool before use |
| Audit log | Included | SQLite event log; persists hashed case reference, status, timestamp and view list, not free-text notes or image metadata |
| Validation tooling | Included | Patient-level split script, held-out classification metrics, density/vendor subgroup summaries, model-card generator |

## 2. Run the dashboard locally

Requirements: Python 3.10+, Windows/macOS/Linux.

```bash
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Or use `run_windows.bat` or `run_macos_linux.sh`.

## 3. Start the full local integration stack

Requirements: Docker Engine/Desktop with Docker Compose.

```bash
docker compose up --build -d
docker compose ps
```

Local URLs:

- Dashboard: http://localhost:8501
- OHIF: http://localhost:3000
- Orthanc UI: http://localhost:8042
- FastAPI docs: http://localhost:8000/docs
- DICOMweb root: http://localhost:8042/dicom-web/

Stop services:

```bash
docker compose down
```

The compose file binds ports to `127.0.0.1`, enables DICOMweb and uses a local-development Orthanc configuration without authentication so OHIF can read from the test archive. **This is intentionally not a secure deployment configuration.** Do not expose it to a LAN/public network or connect it to a hospital PACS. Do not load identifiable patient data. Production integration requires authentication, TLS, role-based access, network segmentation, secret management, monitoring, backup/retention controls, and institutional security approval.

## 4. Model pipeline

### 4.1 Prepare a manifest

Create a CSV based on `datasets/manifest_template.csv` with columns:

`patient_key,case_id,view,image_path,label`

`patient_key` must be a stable pseudonymous group key, not a name, MRN, phone number, or other direct identifier. The example manifest is only a schema illustration. See `datasets/README.md` for endpoint and label rules.

Create patient-separated train, validation and test partitions:

```bash
python tools/create_patient_split.py \\
  --manifest datasets/manifest.csv \\
  --output datasets/manifest_with_splits.csv
```

The script rejects conflicting labels per patient and checks that patient groups do not overlap. This does not itself prove representative sampling or prevent every possible form of leakage.

### 4.2 Train the baseline

Install the ML extras:

```bash
pip install -r requirements-ml.txt
```

Then train the binary classification head:

```bash
python tools/train_four_view.py \\
  --manifest datasets/manifest_with_splits.csv \\
  --data-root /path/to/deidentified/research-data \\
  --output-dir artifacts \\
  --epochs 10
```

The baseline script uses complete four-view cases and trains only the binary classification output. It does **not** train lesion localization, breast density classification, or probability calibration. Those need their own expert-reviewed labels, loss functions, validation protocols and reproducible training code.

### 4.3 Export to ONNX

```bash
python tools/export_model_onnx.py \\
  --checkpoint artifacts/four_view_best.pt \\
  --training-metadata artifacts/training_metadata.json \\
  --output artifacts/four_view_research.onnx \\
  --manifest model_manifest.json
```

The export script marks training and patient-level partition checks as complete based on the generated training metadata. It intentionally leaves external validation, calibration and clinical validation as `false`. The API returns raw research outputs only; it does not transform logits into clinical probabilities.

After exporting a new model while the Compose stack is already running, restart the API so the model manifest is reloaded:

```bash
docker compose restart api dashboard
```

For an API started outside Docker, configure:

```bash
# macOS/Linux example
export MAMMO_MODEL_MANIFEST="$PWD/model_manifest.json"
export MAMMO_MODEL_PATH="$PWD/artifacts/four_view_research.onnx"
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

For Windows PowerShell, use `$env:MAMMO_MODEL_MANIFEST=...` and `$env:MAMMO_MODEL_PATH=...`.

The inference endpoint accepts four multipart uploads named `lcc`, `lmlo`, `rcc`, `rmlo` at `POST /infer/four-view`. The four views must be from the same research case. The endpoint is disabled unless the model is present and the manifest confirms training and patient-level split verification.

## 5. Validation and model documentation

Create a held-out predictions CSV with at least `patient_key,y_true,y_score,split`. Optional `density_group` and `vendor` columns produce subgroup summaries.

```bash
python tools/evaluate_model.py \\
  --predictions outputs/predictions.csv \\
  --output outputs/validation_report.json \\
  --required-split test \\
  --threshold 0.5

python tools/build_model_card.py \\
  --metadata model_manifest.json \\
  --output MODEL_CARD.md
```

The supplied evaluation tool reports ROC-AUC, average precision, sensitivity, specificity, PPV, NPV and subgroup counts/metrics. The `0.5` value is an example analysis threshold, not a clinical decision threshold. Calibration, confidence intervals, reader studies, external validation, prospective evaluation and clinical performance claims require separate protocols.

## 6. PACS, DICOMweb, OHIF and SR

- `configs/orthanc.json` enables Orthanc's DICOMweb plugin endpoints.
- `configs/ohif-app-config.js` configures OHIF to use Orthanc QIDO-RS/WADO-RS.
- `mammoassist/integrations/orthanc.py` wraps core Orthanc REST endpoints.
- `mammoassist/integrations/dicomweb.py` includes minimal QIDO-RS/WADO-RS/STOW-RS requests.
- `mammoassist/sr_writer.py` writes a minimal research-only Basic Text SR with anonymized placeholder identity fields and source-instance references. The report contains no AI prediction. It is an interoperability scaffold, not a conformance-certified clinical SR; validate generated files in a test archive and with an independent validator.

Relevant upstream setup references: [Orthanc Docker](https://orthanc.uclouvain.be/book/users/docker.html), [Orthanc DICOMweb plugin](https://orthanc.uclouvain.be/book/plugins/dicomweb.html), [OHIF DICOMweb configuration](https://docs.ohif.org/configuration/datasources/dicom-web/) and [OHIF Docker deployment](https://docs.ohif.org/deployment/docker/).

## 7. Privacy and safety boundaries

- Do not use identifiable patient data in this prototype. A research ID or hash is not automatically anonymous.
- DICOM de-identification requires an appropriate profile, private-tag handling, burned-in annotation checks, UID policy, date-shift policy and institutional review. The current app does not perform a complete de-identification pipeline.
- The local Orthanc/OHIF Compose setup is for de-identified development data only and is not hardened.
- The app's technical QA checks are not clinical image-quality checks.
- Do not infer BI-RADS, breast density, malignancy probabilities or patient-level risk from untrained/raw model outputs.
- Regulatory documentation and research code do not establish regulatory readiness, clearance or clinical safety.

## 8. Main project structure

```text
mammo_cds_starter/
├── app.py
├── api/main.py
├── mammoassist/
│   ├── preprocessing.py
│   ├── model_runtime.py
│   ├── audit.py
│   ├── sr_writer.py
│   ├── models/multiview_fusion.py
│   └── integrations/{orthanc.py,dicomweb.py}
├── configs/{orthanc.json,ohif-app-config.js}
├── datasets/{manifest_template.csv,README.md}
├── tools/
│   ├── create_patient_split.py
│   ├── train_four_view.py
│   ├── export_model_onnx.py
│   ├── evaluate_model.py
│   └── build_model_card.py
├── requirements*.txt
├── Dockerfile
└── docker-compose.yml
```


## 9. Deploy the dashboard to Streamlit Community Cloud

The Streamlit dashboard entry point is `app.py` in the repository root. The Community Cloud deployment form should use:

- Repository: your GitHub repository (for example, `vaishh606-stack/MammoAssist`)
- Branch: `main`
- Main file path: `app.py`
- Dependencies: root `requirements.txt` (detected automatically)

For a private repository, sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that owns the repository, then grant Streamlit access to private repositories under **Settings → Linked accounts → Source control**. The GitHub account must have admin permission on the repository. See [STREAMLIT_DEPLOYMENT.md](STREAMLIT_DEPLOYMENT.md) for the click-by-click checklist and [the official private-repository connection guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account).

Do not deploy this research prototype with real patient data or hospital PACS access. Community Cloud is for hosting this demonstration dashboard; the local Orthanc, OHIF and FastAPI services are not automatically deployed by Streamlit Community Cloud.
