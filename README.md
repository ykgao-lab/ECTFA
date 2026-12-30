# ECTFA

Official implementation of **Event-Conditioned Temporal-Frequency Measurement Adaptation for Cross-Patient EEG Seizure Monitoring** (*IEEE Transactions on Instrumentation and Measurement*).

ECTFA is a 7,066-parameter channel-shared temporal-frequency encoder for scalp-EEG seizure prediction. It adapts to each new patient using only the first labeled seizure and preceding interictal windows, evaluating later seizures chronologically.

## Layout

```text
ECTFA/
├── ectfa/            Models, splits, preprocessing, training, and alarm evaluation
├── runners/          Experiment CLI scripts
├── configs/          Reference CHB-MIT configurations
├── summary_tables/   De-identified patient-level summary CSVs
├── tests/            Unit tests
├── requirements.txt
└── LICENSE
```

## Setup

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## CHB-MIT Benchmark

Obtain CHB-MIT from PhysioNet and place the `[N, 18, 20, 44]` feature store under `data/chb_mit/`:

```text
data/chb_mit/
├── metadata/
│   ├── phase11_b5_bandpower_sequence_preictal_metadata.csv
│   └── phase11_b5_bandpower_sequence_interictal_metadata.csv
└── segments/
    ├── phase11_b5_bandpower_sequence_preictal.npy
    └── phase11_b5_bandpower_sequence_interictal.npy
```

Metadata requires `subject_id`, `seizure_id`, `start_time`, and `time_to_onset_sec`. Run:

```bash
python -m runners.run_chb --feature-root ./data/chb_mit --output-dir ./results/chb --model all --controls --device auto
python -m runners.run_ssda_spm --feature-root ./data/chb_mit --output-dir ./results/ssda_spm --device auto
```

Reference hyperparameters and seeds are stored in `configs/chb_mit.json` and `configs/ssda_spm.json`.

## Continuous-Clock Alarm Evaluation

Provide timestamped scores (`patient_id,timestamp_sec,score,recording_id,window_start_sec,window_end_sec,split,label`) and annotations (`patient_id,onset_sec,offset_sec`):

```bash
python -m ectfa.evaluate fit --scores ./data/scores.csv --annotations ./data/events.csv --output ./results/thresholds.csv --adapted --sph-seconds 60
python -m ectfa.evaluate replay --scores ./data/scores.csv --annotations ./data/events.csv --thresholds ./results/thresholds.csv --output ./results/alarm_metrics.csv --adapted --sph-seconds 60
```

Use `--sph-seconds 300` for the 5-min horizon and `--retriggerable` for the retriggerable policy.

## Clinical Cohort Pipeline

Supply 500-Hz microvolt arrays (`data/clinical_raw/PATIENT_ID/X.npy`, at least 25 channels) and annotations (`patient_id,label,start_sample,end_sample`):

```bash
python -m runners.prepare_clinical --raw-root ./data/clinical_raw --annotations ./data/clinical_annotations.csv --features-dir ./data/clinical_features --output-dir ./results/clinical_prepare
python -m runners.train_clinical --features-dir ./data/clinical_features --output-dir ./results/clinical_cap32 --source-cap 32 --device auto
python -m runners.train_clinical --features-dir ./data/clinical_features --output-dir ./results/clinical_cap64 --source-cap 64 --device auto
```

## Data & License

Raw EEG recordings and derived feature arrays are not redistributed. De-identified patient-level summaries are provided in `summary_tables/`. Released under the [MIT License](LICENSE).
