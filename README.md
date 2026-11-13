# ECTFA

Code for **Event-Conditioned Temporal-Frequency Measurement Adaptation for
Cross-Patient EEG Seizure Monitoring**.

ECTFA uses a compact, 7,066-parameter network to personalize scalp-EEG seizure
prediction from a patient's first labeled event. A shared channel encoder
processes temporal-frequency features, and enrollment updates the model using
the first preictal event and strictly preceding interictal support. Later
events remain chronological test data.

```text
EEG windows -> temporal-frequency features -> shared channel encoder
            -> first-event adaptation -> future-event prediction
            -> patient-level statistics and continuous-clock alarm metrics
```

## Repository layout

```text
ECTFA/
|-- ectfa/          # Models, data handling, preprocessing, training, and alarms
|-- runners/        # Experiment entry points
|-- configs/        # Reference settings for the CHB-MIT comparisons
|-- tests/          # Synthetic smoke and alarm-mechanism tests
|-- README.md
|-- requirements.txt
|-- LICENSE
|-- CITATION.cff
`-- .gitignore
```

This repository contains code and its documentation. EEG data, model weights,
manuscripts, reviewer correspondence, and experiment outputs are not included.

## Installation and quick start

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows, activate the environment with `.venv\Scripts\activate`.
The test command runs without EEG data and checks model shapes, parameter
counts, chronological splits, spectral feature construction, and alarm logic.
MNE is needed for clinical waveform preprocessing. Install a PyTorch build
appropriate for your hardware if GPU training is required; the runners accept
`--device auto`, `--device cpu`, or a device such as `--device cuda:0`.

Run all commands below from the repository root using the `python -m` form.
Use `--help` on any entry point to inspect its full argument list.

## CHB-MIT training and evaluation

Obtain CHB-MIT separately under its data-access terms. The training runners
consume an existing feature store with this layout:

```text
data/chb_mit/
|-- metadata/
|   |-- phase11_b5_bandpower_sequence_preictal_metadata.csv
|   `-- phase11_b5_bandpower_sequence_interictal_metadata.csv
`-- segments/
    |-- phase11_b5_bandpower_sequence_preictal.npy
    `-- phase11_b5_bandpower_sequence_interictal.npy
```

Each array has shape `[N, 18, 20, 44]`, with rows matching its metadata CSV.
Each example represents a 21-s window at 256 Hz: 18 bipolar channels and 20
overlapping 2-s frames with a 1-s frame step. The 44 features comprise eight
log absolute band powers, eight log relative band powers, and 28 pairwise
log power ratios. The frozen CHB-MIT feature-store specification uses bands
4--8, 8--13, 13--30, 30--50, 50--70, 70--90, 90--110, and 110--125 Hz.
The CHB-MIT raw-EDF feature-store generator is not included; matching the
reported results requires matching the original extraction and labeling rules.

Both metadata files require `subject_id`, `seizure_id`, `start_time`, and
`time_to_onset_sec`. Use parseable timestamps for `start_time`; preictal
`time_to_onset_sec` identifies the event onset. Interictal rows must already
exclude the four-hour peri-ictal intervals. The loader assigns positive and
negative labels from the two files.

Validate the feature store:

```bash
python -m runners.validate_chb_feature_store --feature-root ./data/chb_mit
```

Train and evaluate ECTFA with the default five seeds:

```bash
python -m runners.run_chb_confirmatory --feature-root ./data/chb_mit --output-dir ./results/chb --model ectfa --device auto
```

Run the matched ECTFA, TCN, and Transformer comparisons and label controls:

```bash
python -m runners.run_chb_confirmatory --feature-root ./data/chb_mit --output-dir ./results/comparisons --model all --controls --device auto
```

Run the causal SSDA-SPM comparator:

```bash
python -m runners.run_ssda_spm_causal --feature-root ./data/chb_mit --output-dir ./results/ssda_spm --device auto
```

Reference settings are recorded in `configs/`; the runners expose the settings
as command-line arguments and use their defaults when no override is supplied.
The split uses the first event for enrollment and later events for testing.
Source selection excludes both CHB-MIT record groups `chb01` and `chb21` when
either belongs to the target individual.

## Continuous-clock alarm evaluation

The evaluator operates on timestamped model scores supplied separately for
each model and seed. Its score CSV requires these columns:

```text
patient_id,timestamp_sec,score,recording_id,window_start_sec,window_end_sec,split,label
```

Use opaque, de-identified patient and recording IDs. All time values are
seconds on a consistent patient-relative clock. `split` is `enrollment` or
`future`; `label` is required on enrollment rows (`1` for preictal and `0`
for interictal). Scores are probabilities by default; use `--score-type logit`
for logits. Seizure annotations use a separate CSV:

```text
patient_id,onset_sec,offset_sec
```

Select thresholds on the enrollment support and replay future scores:

```bash
python -m ectfa.evaluate fit --scores ./data/scores.csv --annotations ./data/events.csv --output ./results/thresholds.csv --adapted --sph-seconds 60
python -m ectfa.evaluate replay --scores ./data/scores.csv --annotations ./data/events.csv --thresholds ./results/thresholds.csv --output ./results/alarm_metrics.csv --adapted --sph-seconds 60
```

Use the same smoothing, score-type, adaptation, and horizon options in both
commands. Omit `--adapted` for source-only scores. This flag applies the
logit prior correction for the 1:1 adaptation versus 2:1 source sampling ratio;
do not apply it a second time to already corrected scores. Repeat with
`--sph-seconds 300` for the 5-min horizon and a separate threshold output.

Defaults include causal EMA with a 180-s time constant, a 30-min seizure
occurrence period, and enrollment background limits of 0.30 false episodes/h
and 15% time in warning. The primary policy merges exceedances during an
active warning interval. The evaluator reports event sensitivity, false-episode
rate, warning occupancy, lead time, and a stationary Poisson chance reference.
The optional `--retriggerable` replay flag evaluates a separate warning policy.

## Clinical preprocessing and training

Clinical recordings are private and are not distributed. Authorized users can
provide raw arrays as `data/clinical_raw/PATIENT_ID/X.npy`, each with shape
`[samples, channels]`, a 500-Hz sampling rate, and at least 25 EEG channels.
The preprocessing code treats input amplitudes as microvolts and uses the first
25 channels. Annotation CSV columns are:

```text
patient_id,label,start_sample,end_sample
```

Labels are `1` for preictal runs and `0` for eligible interictal runs; sample
bounds refer to the original 500-Hz recording. Prepare features:

```bash
python -m runners.prepare_clinical --raw-root ./data/clinical_raw --annotations ./data/clinical_annotations.csv --features-dir ./data/clinical_features --output-dir ./results/clinical_prepare
```

This interface produces `[N, 25, 20, 44]` tensors after resampling to 256 Hz,
60/120-Hz notch filtering, and spectral feature construction. Its final
spectral band extends to 128 Hz, as specified in `ectfa/preprocessing.py`.

Run the two clinical computation budgets separately:

```bash
python -m runners.train_clinical --features-dir ./data/clinical_features --output-dir ./results/clinical_cap32 --source-cap 32 --device auto
python -m runners.train_clinical --features-dir ./data/clinical_features --output-dir ./results/clinical_cap64 --source-cap 64 --device auto
```

These use two and three training epochs, respectively, with the default three
clinical seeds. Each target's first event forms enrollment support, and later
events form the test partition.

## Reproducibility and citation

The analyses use retrospective patient-level evaluation. Exact numerical
reproduction depends on the original data, feature extraction, event labels,
and software environment. Synthetic tests verify execution and mechanisms;
they do not reproduce the paper's empirical performance.

Please cite the associated manuscript using [CITATION.cff](CITATION.cff).
The code is distributed under the [MIT License](LICENSE), copyright ECTFA
Authors.
