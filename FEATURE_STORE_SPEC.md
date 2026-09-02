# CHB-MIT Feature-Store Specification

The confirmatory runners consume a frozen feature store rather than raw EDF
files. This document defines the contract needed to regenerate an equivalent
store from an authorized CHB-MIT copy. The released runners do not download,
modify, or redistribute recordings.

## Tensor layout

```text
feature_store/
  metadata/
    phase11_b5_bandpower_sequence_preictal_metadata.csv
    phase11_b5_bandpower_sequence_interictal_metadata.csv
  segments/
    phase11_b5_bandpower_sequence_preictal.npy
    phase11_b5_bandpower_sequence_interictal.npy
```

Each NumPy array has shape `[N, 18, 20, 44]` and uses the same row order as
its metadata CSV. The 18 channels are the fixed bipolar CHB-MIT montage. Each
sample is a 21-s window at 256 Hz. A 2-s frame and a 1-s step yield 20 frames.

For every channel and frame, the 44 features are concatenated in this order:

1. Eight log absolute band powers.
2. Eight log relative band powers.
3. The 28 pairwise log-ratios of the eight bands (`i < j`).

The bands are 4--8, 8--13, 13--30, 30--50, 50--70, 70--90, 90--110, and
110--125 Hz. Relative powers and ratios are computed in linear-power space
with a small positive floor before taking logarithms. The numerical extractor
used to create the paper's frozen arrays is part of the upstream server data
pipeline; this release fixes the dimensions, ordering, and labeling contract
so that independent implementations can be checked before fitting.

## Metadata contract

Both CSV files must contain `subject_id`, `seizure_id`, `start_time`, and
`time_to_onset_sec`. Preictal rows have label 1 and interictal rows have label
0. Interictal rows should already exclude the four-hour seizure-exclusion
interval used by the analysis. `start_time` must be parseable as a recording
relative or absolute timestamp, and `time_to_onset_sec` must identify the
annotated onset for preictal rows.

Run the validator before a long experiment:

```bash
python validate_chb_feature_store.py --feature-root /path/to/feature_store
```

The validator checks array dimensions, row counts, required columns, and the
set of available patients. It does not alter the input store.
