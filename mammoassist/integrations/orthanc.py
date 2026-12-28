"""Small Orthanc REST/DICOMweb client intended for a localhost research archive."""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import requests


class OrthancClient:
    def __init__(self, base_url: str | None = None, username: str | None = None, password: str | None = None, timeout: int = 10):
        self.base_url = (base_url or os.getenv("ORTHANC_URL", "http://localhost:8042")).rstrip("/")
        self.username = username if username is not None else os.getenv("ORTHANC_USERNAME", "")
        self.password = password if password is not None else os.getenv("ORTHANC_PASSWORD", "")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs):
        auth = (self.username, self.password) if self.username else None
        response = requests.request(method, f"{self.base_url}{path}", auth=auth, timeout=self.timeout, **kwargs)
        response.raise_for_status()
        return response

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/system").json()

    def list_studies(self, limit: int = 50) -> list[dict[str, Any]]:
        ids = self._request("GET", "/studies").json()
        result = []
        for study_id in ids[: max(0, min(limit, 200))]:
            result.append(self._request("GET", f"/studies/{quote(study_id, safe='')}").json())
        return result

    def upload_dicom(self, raw: bytes) -> dict[str, Any]:
        """Upload a single DICOM object to local Orthanc; use only approved de-identified data."""
        response = self._request("POST", "/instances", data=raw, headers={"Content-Type": "application/dicom"})
        return response.json()

    @property
    def dicomweb_root(self) -> str:
        return f"{self.base_url}/dicom-web/"


def safe_study_summary(study: dict[str, Any]) -> dict[str, Any]:
    """Allowlist non-identifying technical fields; never forward PatientName/PatientID."""
    main = study.get("MainDicomTags", {})
    return {
        "orthanc_id": study.get("ID"),
        "study_date": main.get("StudyDate"),
        "modality": main.get("ModalitiesInStudy"),
        "study_description": main.get("StudyDescription"),
        "series_count": study.get("Series", []).__len__() if isinstance(study.get("Series", []), list) else None,
    }
