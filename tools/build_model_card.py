#!/usr/bin/env python3
"""Render a concise model card from a JSON metadata file."""
from __future__ import annotations
import argparse, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", required=True)
    p.add_argument("--output", default="MODEL_CARD.md")
    args = p.parse_args()
    m = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    lines = [
        f"# {m.get('model_name', 'Unnamed research model')}",
        "",
        f"- **Version:** {m.get('model_version', 'unspecified')}",
        f"- **Architecture:** {m.get('architecture', 'unspecified')}",
        f"- **Training complete:** {bool(m.get('training_completed', False))}",
        f"- **Patient-level split verified:** {bool(m.get('patient_level_split_verified', False))}",
        f"- **External validation complete:** {bool(m.get('external_validation_completed', False))}",
        f"- **Calibration complete:** {bool(m.get('calibration_completed', False))}",
        f"- **Clinical validation complete:** {bool(m.get('clinical_validation_completed', False))}",
        "",
        "## Intended use",
        m.get("intended_use", "Research experimentation only; not for diagnosis, triage, screening decisions, or clinical use."),
        "",
        "## Known limitations",
        m.get("limitations", "Untrained or unvalidated model outputs must not be interpreted clinically. Dataset coverage, label quality, scanner variation, subgroup performance, and calibration require independent evaluation."),
        "",
        "## Data and evaluation",
        m.get("data_and_evaluation", "Document dataset sources, exact license terms, patient-level split, external test cohort, endpoint definition, exclusion criteria, metrics, confidence intervals, and subgroup sample sizes."),
        "",
        "> This model card is a documentation aid. It does not establish safety, effectiveness, clinical validity, or regulatory compliance.",
    ]
    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")

if __name__ == "__main__":
    main()
