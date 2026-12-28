"""Generate a minimal research-only Basic Text SR object from DICOM references.

This is an interoperability scaffold, not a conformance-certified SR implementation.
Validate generated objects with a DICOM validator and an authorized PACS sandbox.
No clinical diagnosis or BI-RADS statement is created by this module.
"""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any


def _code_item(pydicom, value: str, scheme: str, meaning: str):
    item = pydicom.dataset.Dataset()
    item.CodeValue = value
    item.CodingSchemeDesignator = scheme
    item.CodeMeaning = meaning
    return item


def build_research_basic_text_sr(source_datasets: list[Any], research_note: str = "") -> bytes:
    """Return a Basic Text SR DICOM byte stream with source-image references.

    The SR patient identity fields are replaced with research placeholders. Study,
    series and SOP Instance UIDs are retained as references for test-archive linking.
    Only use this function with de-identified research source objects.
    """
    try:
        import pydicom
        from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
        from pydicom.sequence import Sequence
        from pydicom.uid import BasicTextSRStorage, ExplicitVRLittleEndian, generate_uid
    except ImportError as exc:
        raise RuntimeError("Install pydicom to create DICOM SR: pip install pydicom") from exc

    if not source_datasets:
        raise ValueError("At least one source DICOM dataset is required.")
    required = ("StudyInstanceUID", "SeriesInstanceUID", "SOPClassUID", "SOPInstanceUID")
    for idx, ds in enumerate(source_datasets):
        missing = [key for key in required if not getattr(ds, key, None)]
        if missing:
            raise ValueError(f"Source DICOM item {idx} is missing required UIDs: {missing}")

    study_uids = {str(ds.StudyInstanceUID) for ds in source_datasets}
    if len(study_uids) != 1:
        raise ValueError("All source images must belong to the same StudyInstanceUID.")
    study_uid = next(iter(study_uids))

    now = datetime.now()
    sop_uid = generate_uid()
    series_uid = generate_uid()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = BasicTextSRStorage
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds_out = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds_out.is_little_endian = True
    ds_out.is_implicit_VR = False
    ds_out.SpecificCharacterSet = "ISO_IR 192"
    ds_out.SOPClassUID = BasicTextSRStorage
    ds_out.SOPInstanceUID = sop_uid
    ds_out.StudyInstanceUID = study_uid
    ds_out.SeriesInstanceUID = series_uid
    ds_out.Modality = "SR"
    ds_out.SeriesNumber = 9001
    ds_out.InstanceNumber = 1
    ds_out.SeriesDescription = "MammoAssist Research SR - NOT FOR CLINICAL USE"
    ds_out.Manufacturer = "MammoAssist Research Prototype"
    ds_out.PatientName = "RESEARCH^SUBJECT"
    ds_out.PatientID = "RESEARCH-ONLY"
    ds_out.PatientBirthDate = ""
    ds_out.PatientSex = ""
    ds_out.AccessionNumber = ""
    ds_out.StudyDate = str(getattr(source_datasets[0], "StudyDate", now.strftime("%Y%m%d")))
    ds_out.StudyTime = str(getattr(source_datasets[0], "StudyTime", now.strftime("%H%M%S")))
    ds_out.ContentDate = now.strftime("%Y%m%d")
    ds_out.ContentTime = now.strftime("%H%M%S")
    ds_out.CompletionFlag = "PARTIAL"
    ds_out.VerificationFlag = "UNVERIFIED"

    root = Dataset()
    root.ValueType = "CONTAINER"
    root.ConceptNameCodeSequence = Sequence([
        _code_item(pydicom, "126000", "DCM", "Imaging Measurement Report")
    ])
    root.ContinuityOfContent = "SEPARATE"

    statements = [
        "RESEARCH-ONLY STRUCTURED REPORT. NOT A DIAGNOSTIC REPORT.",
        "No validated CADe/CADx prediction or clinical assessment is represented by this object.",
        "Radiologist review and institutional validation are required before any clinical use.",
    ]
    if research_note.strip():
        statements.append("Research note: " + research_note.strip()[:400])

    content_items = []
    for statement in statements:
        text_item = Dataset()
        text_item.RelationshipType = "CONTAINS"
        text_item.ValueType = "TEXT"
        text_item.ConceptNameCodeSequence = Sequence([
            _code_item(pydicom, "121106", "DCM", "Comment")
        ])
        text_item.TextValue = statement
        content_items.append(text_item)
    root.ContentSequence = Sequence(content_items)
    ds_out.ValueType = "CONTAINER"
    ds_out.ConceptNameCodeSequence = root.ConceptNameCodeSequence
    ds_out.ContinuityOfContent = root.ContinuityOfContent
    ds_out.ContentSequence = root.ContentSequence

    # Evidence sequence provides explicit references to the source image instances.
    evidence_study = Dataset()
    evidence_study.StudyInstanceUID = study_uid
    by_series: dict[str, list[Any]] = {}
    for source in source_datasets:
        by_series.setdefault(str(source.SeriesInstanceUID), []).append(source)
    series_sequence = []
    for series_uid_ref, items in by_series.items():
        series_item = Dataset()
        series_item.SeriesInstanceUID = series_uid_ref
        refs = []
        for source in items:
            ref = Dataset()
            ref.ReferencedSOPClassUID = source.SOPClassUID
            ref.ReferencedSOPInstanceUID = source.SOPInstanceUID
            refs.append(ref)
        series_item.ReferencedSOPSequence = Sequence(refs)
        series_sequence.append(series_item)
    evidence_study.ReferencedSeriesSequence = Sequence(series_sequence)
    ds_out.CurrentRequestedProcedureEvidenceSequence = Sequence([evidence_study])

    buffer = BytesIO()
    pydicom.dcmwrite(buffer, ds_out, write_like_original=False)
    return buffer.getvalue()
