# ECTFA: Reproducible Code

This directory contains the reference implementation for **Lightweight
Event-Conditioned Temporal-Frequency Adaptation for Cross-Patient EEG Seizure
Prediction**. It includes the model, chronological split, modern comparators,
alarm analysis, and self-collected EEG runner used in the manuscript.

## Requirements

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The runners accept `--device cpu`, `--device cuda:0`, or `--device auto`.

## CHB-MIT

Prepare the frozen feature store described in `FEATURE_STORE_SPEC.md` and
validate it:

```bash
python validate_chb_feature_store.py --feature-root /path/to/feature_store
```

The store contains `[N,18,20,44]` tensors and metadata for the 18-channel,
21-s time-frequency representation. Raw EDF files and derived arrays are not
redistributed; users must obtain CHB-MIT under its access terms.

Run the confirmatory endpoint and matched architecture comparisons:

```bash
python run_chb_confirmatory.py \
  --feature-root /path/to/feature_store \
  --output-dir results/chb --model all --controls --device cuda:0
python run_ssda_spm_causal.py \
  --feature-root /path/to/feature_store \
  --output-dir results/ssda_spm --device cuda:0
```

`run_chb_confirmatory.py` supports `ectfa`, `transformer`, `tcn`, and `all`.
The default cohort and seeds are locked in
`configs/chb_confirmatory_tim.json`; SSDA-SPM loss weights are in
`configs/ssda_spm_causal_tim.json`. Target event 1 is adaptation support;
events 2+ and post-event interictal windows are future tests. No future row is
used for fitting or selection.

The secondary alarm analysis uses the fixed six-patient sensitivity cohort:

```bash
python run_chb_alarm.py \
  --feature-root /path/to/feature_store \
  --output-dir results/chb_alarm --device cuda:0
```

## Self-Collected EEG

The input interface is one directory per patient containing:

```text
patient_01/
  Pre_concat.npy   # [events*windows, channels, samples]
  Inter.npy        # [events, windows, channels, samples]
```

The runner computes the 2-s/1-s, 44-feature representation from 250-Hz EEG
windows, uses event 1 for adaptation, and evaluates events 2+. Only EEG
channels are used; ECG and auxiliary signals are ignored.

```bash
python run_self_collected_external.py \
  --roots /path/to/self_collected \
  --output-dir results/self_collected --device cuda:0
```

Repeat with `--source-cap 64` for the second fixed-capacity setting reported in
the manuscript (the default is `--source-cap 32`).

The protected clinical recordings are not included. See
`REPRODUCIBILITY.md` for the aggregation contract and output files.

## Output and scope

Each runner writes machine-readable split, patient, cohort, and `run.json`
files. Metrics are aggregated event -> patient/seed -> patient -> cohort.
The release reproduces the experiments from the documented feature store and
array interfaces; it does not redistribute patient data or claim to reproduce
the original SSDA-SPM network beyond the causal FA/CR objective used here.
