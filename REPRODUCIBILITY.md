# Reproducibility Contract

This release contains the exact runners used for the TIM manuscript. It does
not redistribute patient recordings or derived feature arrays.

## CHB-MIT

Prepare a feature store with the layout documented in `README.md`, then run:

```bash
python run_chb_confirmatory.py --feature-root /path/to/feature_store \
  --output-dir results/chb --model all --controls --device cuda:0
python run_ssda_spm_causal.py --feature-root /path/to/feature_store \
  --output-dir results/ssda_spm --device cuda:0
```

The confirmatory cohort and seeds are in `configs/chb_confirmatory_tim.json`.
The SSDA-SPM objective and loss weights are in
`configs/ssda_spm_causal_tim.json`. The SSDA script is intentionally causal:
unlabeled target rows after the first-event boundary are never read.

The frozen tensor and metadata requirements are documented in
`FEATURE_STORE_SPEC.md`. Validate an authorized feature store before fitting:

```bash
python validate_chb_feature_store.py --feature-root /path/to/feature_store
```

## Self-collected EEG

Use the compact per-patient interface (`Pre_concat.npy` and `Inter.npy`) and
the commands in `README.md` for the two source-capacity settings. The release
contains preprocessing code but not the protected clinical recordings.

## Determinism and aggregation

Run the data-free smoke checks with:

```bash
python -m unittest discover -s tests -v
```

Every run records seeds, cohort, sampler caps, device, and a
`future_test_used_for_selection` flag in `run.json`. Metrics are aggregated
event -> patient/seed -> patient -> cohort. Confidence intervals resample
patients, not overlapping windows. CUDA and PyTorch versions can cause small
floating-point differences; a change in the information-flow or aggregation
contract is not an acceptable reproduction.
