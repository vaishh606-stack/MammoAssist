"""Minimal DICOMweb QIDO-RS, WADO-RS and STOW-RS client.

Use against a de-identified local test archive. Authentication and TLS should
be supplied by a trusted reverse proxy or archive configuration in deployment.
"""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import requests


class DICOMwebClient:
    def __init__(self, base_url: str | None = None, timeout: int = 30):
        self.base_url = (base_url or os.getenv("DICOMWEB_URL", "http://localhost:8042/dicom-web/")).rstrip("/")
        self.timeout = timeout

    def qido_studies(self, limit: int = 50, **query: str) -> list[dict[str, Any]]:
        params = {"limit": max(1, min(int(limit), 200)), **query}
        response = requests.get(
            f"{self.base_url}/studies",
            params=params,
            headers={"Accept": "application/dicom+json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list):
            raise ValueError("QIDO-RS response was not a JSON array.")
        return data

    def wado_instance(self, study_uid: str, series_uid: str, instance_uid: str) -> bytes:
        path = (
            f"/studies/{quote(study_uid, safe='')}/series/{quote(series_uid, safe='')}"
            f"/instances/{quote(instance_uid, safe='')}"
        )
        response = requests.get(
            f"{self.base_url}{path}",
            headers={"Accept": "multipart/related; type=application/dicom"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.content

    def stow_instance(self, dicom_bytes: bytes, filename: str = "research-instance.dcm") -> dict[str, Any]:
        response = requests.post(
            f"{self.base_url}/studies",
            files={"file": (filename, dicom_bytes, "application/dicom")},
            headers={"Accept": "application/dicom+json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        try:
            return response.json()
        except ValueError:
            return {"status_code": response.status_code, "response_content_type": response.headers.get("Content-Type")}
