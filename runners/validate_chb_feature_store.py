#!/usr/bin/env python3
"""Validate the CHB-MIT feature-store contract."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"subject_id", "seizure_id", "start_time", "time_to_onset_sec"}
LOGGER = logging.getLogger("ectfa.validate")


def validate(root: Path) -> dict[str, object]:
    root = Path(root)
    pre_meta = pd.read_csv(root / "metadata/phase11_b5_bandpower_sequence_preictal_metadata.csv")
    int_meta = pd.read_csv(root / "metadata/phase11_b5_bandpower_sequence_interictal_metadata.csv")
    pre = np.load(root / "segments/phase11_b5_bandpower_sequence_preictal.npy", mmap_mode="r", allow_pickle=False)
    inter = np.load(root / "segments/phase11_b5_bandpower_sequence_interictal.npy", mmap_mode="r", allow_pickle=False)
    for name, metadata in (("preictal", pre_meta), ("interictal", int_meta)):
        missing = REQUIRED_COLUMNS.difference(metadata.columns)
        if missing:
            raise ValueError(f"{name} metadata missing columns: {sorted(missing)}")
    for name, values in (("preictal", pre), ("interictal", inter)):
        if values.ndim != 4 or tuple(values.shape[1:]) != (18, 20, 44):
            raise ValueError(f"{name} tensor must have shape [N,18,20,44], got {values.shape}")
    if len(pre_meta) != len(pre) or len(int_meta) != len(inter):
        raise ValueError("metadata and tensor row counts do not match")
    subjects = sorted(
        set(pre_meta.subject_id.astype(str).str.extract(r"(\d+)")[0].str.zfill(2))
        | set(int_meta.subject_id.astype(str).str.extract(r"(\d+)")[0].str.zfill(2))
    )
    return {
        "preictal_rows": int(len(pre)), "interictal_rows": int(len(inter)),
        "tensor_shape": list(pre.shape[1:]), "patients": subjects,
        "patient_count": len(subjects), "status": "valid",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    payload = validate(Path(args.feature_root))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("validated %s patients with tensor shape %s", payload["patient_count"], payload["tensor_shape"])
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
