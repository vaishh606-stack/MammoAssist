# Research dataset manifest and split policy

The CSV is a schema example only; the sample row paths are placeholders and are not a real dataset. Use only data that your institution and the dataset license permit you to process.

Required columns:

- `patient_key`: stable pseudonymous grouping key. Do not use names, MRNs, phone numbers, or direct identifiers.
- `case_id`: non-identifying study/case key.
- `view`: one of `LCC`, `LMLO`, `RCC`, `RMLO`.
- `image_path`: path relative to the project data root.
- `label`: binary research label where `1` is the chosen positive endpoint and `0` is the negative endpoint. Define the endpoint and label source separately in the dataset documentation.

Each case should contain the expected view set or have its missing views documented. Never fill absent views with artificial images. Check for repeated images, duplicate studies, patient overlap, label leakage, vendor/source leakage, and acquisition date leakage.

Run `python tools/create_patient_split.py --manifest datasets/manifest.csv --output datasets/manifest_with_splits.csv`. The split is patient-level. This is a data-partitioning aid, not proof that a dataset is unbiased or representative.
