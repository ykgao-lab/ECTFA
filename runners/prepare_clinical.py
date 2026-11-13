#!/usr/bin/env python3
"""Prepare the harmonized clinical EEG feature store.

Expected inputs are an authorized raw-data directory with one ``X.npy`` file
per patient and a CSV annotation table with columns
``patient_id,label,start_sample,end_sample``.  The raw arrays use 500-Hz
sample indices and contain at least 25 EEG channels; auxiliary channels are
ignored.  The output contains 25-channel tensors with shape
``[windows,25,20,44]`` and a chronology plan for each patient.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from ectfa.preprocessing import load_annotations, prepare_patient


LOGGER = logging.getLogger("ectfa.prepare_clinical")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path,
                        help="directory containing one PATIENT_ID/X.npy per patient")
    parser.add_argument("--annotations", required=True, type=Path,
                        help="CSV with patient_id,label,start_sample,end_sample")
    parser.add_argument("--features-dir", required=True, type=Path,
                        help="directory for patient feature arrays and plans")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="directory for preparation summaries")
    parser.add_argument("--patients", nargs="*", default=None,
                        help="optional patient IDs to prepare")
    parser.add_argument("--max-windows", type=int, default=None,
                        help="optional pilot limit per patient")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.max_windows is not None and args.max_windows <= 0:
        parser.error("--max-windows must be positive")

    annotations = load_annotations(args.annotations)
    patient_ids = sorted(annotations["patient_id"].unique().tolist())
    if args.patients:
        requested = set(args.patients)
        patient_ids = [patient for patient in patient_ids if patient in requested]
    if not patient_ids:
        raise SystemExit("no patients selected from the annotation table")

    args.features_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for patient_id in patient_ids:
        LOGGER.info("preparing patient %s", patient_id)
        result = prepare_patient(
            args.raw_root, patient_id,
            annotations[annotations["patient_id"].eq(patient_id)],
            args.features_dir, args.max_windows,
        )
        results.append(result)

    summary = pd.DataFrame(results)
    summary.to_csv(args.output_dir / "preparation_summary.csv", index=False)
    manifest = {
        "patients": patient_ids,
        "patient_count": len(patient_ids),
        "feature_directory": args.features_dir.name,
        "annotation_schema": ["patient_id", "label", "start_sample", "end_sample"],
        "sampling_rate_hz": 500,
        "feature_rate_hz": 256,
        "tensor_shape_per_patient": ["windows", 25, 20, 44],
        "notch_hz": [60, 120],
        "line_frequency_exclusion_hz": [57, 63],
        "status": "complete",
    }
    (args.output_dir / "preparation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
