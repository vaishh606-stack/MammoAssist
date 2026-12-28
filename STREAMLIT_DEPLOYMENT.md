# Deploy MammoAssist on Streamlit Community Cloud

## Repository values

When creating the app on https://share.streamlit.io, use:

- **GitHub repository:** `vaishh606-stack/MammoAssist` (select your actual repository from the picker)
- **Branch:** `main`
- **Main file path:** `app.py`
- **Python dependencies:** Community Cloud detects the root `requirements.txt`

## Connect a private GitHub repository

1. Sign in to Streamlit Community Cloud using the same GitHub account that owns the repository.
2. Open the Streamlit workspace menu and choose **Settings**.
3. Open **Linked accounts**.
4. Under **Source control**, choose **Connect here** and authorize Streamlit to access private repositories.
5. Return to the workspace matching the GitHub repository owner.
6. Choose **Create app** → **Yup, I have an app**.
7. Select the repository, `main` branch, and `app.py` entrypoint, then deploy.

The GitHub account must have admin permission on the repository. If the repository does not appear in the picker, check that the correct GitHub account is connected, private-repository access was granted, and you are in the matching Streamlit workspace.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account

## Important deployment boundaries

Streamlit Community Cloud deploys the Streamlit dashboard. It does **not** start the project's Docker Compose services on your laptop. In particular, `localhost:8042` (Orthanc), `localhost:3000` (OHIF), and `localhost:8000` (FastAPI) refer to the Cloud app container when the dashboard is hosted remotely; they do not connect back to services running on your personal computer.

The dashboard can show its synthetic demonstration workspace in the cloud, but the local PACS/OHIF/FastAPI integration requires a separately hosted, secured service environment and appropriate institutional approval. Do not put patient images, identifiers, dataset files, model weights, passwords, API keys, or private medical records in the GitHub repository or in Streamlit Community Cloud.
