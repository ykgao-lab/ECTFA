from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .alarms import (
    AlarmConfig,
    apply_adaptation_shift,
    causal_ema,
    enrollment_threshold,
    evaluate_alarms,
    strict_background_intervals,
    union_intervals,
)


REQUIRED_SCORE_COLUMNS = {
    "patient_id", "timestamp_sec", "score", "recording_id",
    "window_start_sec", "window_end_sec", "split",
}


def _read_scores(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED_SCORE_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"score CSV is missing columns: {sorted(missing)}")
    frame["patient_id"] = frame["patient_id"].astype(str)
    frame["recording_id"] = frame["recording_id"].astype(str)
    frame["split"] = frame["split"].astype(str).str.lower()
    if not frame["split"].isin({"enrollment", "future"}).all():
        raise ValueError("split must contain only enrollment or future")
    for column in ("timestamp_sec", "score", "window_start_sec", "window_end_sec"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if (frame.window_end_sec <= frame.window_start_sec).any():
        raise ValueError("window_end_sec must exceed window_start_sec")
    if not np.isfinite(frame[["timestamp_sec", "score", "window_start_sec", "window_end_sec"]].to_numpy()).all():
        raise ValueError("score CSV contains non-finite numeric values")
    return frame.sort_values(["patient_id", "timestamp_sec", "recording_id"]).reset_index(drop=True)


def _read_events(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"patient_id", "onset_sec", "offset_sec"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"annotation CSV is missing columns: {sorted(missing)}")
    frame["patient_id"] = frame["patient_id"].astype(str)
    for column in ("onset_sec", "offset_sec"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if (frame.offset_sec <= frame.onset_sec).any():
        raise ValueError("offset_sec must exceed onset_sec")
    return frame.sort_values(["patient_id", "onset_sec"]).reset_index(drop=True)


def _observed(frame: pd.DataFrame) -> list[tuple[float, float]]:
    return union_intervals(zip(frame.window_start_sec, frame.window_end_sec))


def _smooth(frame: pd.DataFrame, *, adapted: bool, score_type: str, config: AlarmConfig) -> np.ndarray:
    values = frame.score.to_numpy(float)
    if adapted:
        values = apply_adaptation_shift(values, score_type=score_type)
    elif score_type == "probability":
        clipped = np.clip(values, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        values = np.log(clipped / (1.0 - clipped))
    elif score_type != "logit":
        raise ValueError("score_type must be 'probability' or 'logit'")
    return causal_ema(
        frame.timestamp_sec.to_numpy(float), values, frame.recording_id.to_numpy(object),
        tau_seconds=config.ema_tau_seconds, max_gap_seconds=config.max_gap_seconds,
    )


def fit_thresholds(args: argparse.Namespace) -> None:
    scores = _read_scores(Path(args.scores))
    events = _read_events(Path(args.annotations))
    config = AlarmConfig(
        sph_seconds=args.sph_seconds, sop_seconds=args.sop_seconds,
        ema_tau_seconds=args.ema_tau_seconds, max_gap_seconds=args.max_gap_seconds,
        max_background_fpr_per_hour=args.max_fpr_per_hour,
        max_background_tiw=args.max_tiw,
        minimum_prediction_coverage=args.minimum_prediction_coverage,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for patient_id, group in scores[scores.split.eq("enrollment")].groupby("patient_id", sort=True):
        if "label" not in group or group.label.isna().any():
            raise ValueError("enrollment rows require a numeric label column")
        labels = pd.to_numeric(group.label, errors="raise").to_numpy(int)
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("labels must be 0 or 1")
        patient_events = events[events.patient_id.eq(patient_id)]
        observed = _observed(group)
        background = strict_background_intervals(
            observed, patient_events.onset_sec.to_numpy(float), patient_events.offset_sec.to_numpy(float)
        )
        smoothed = _smooth(group, adapted=args.adapted, score_type=args.score_type, config=config)
        selection = enrollment_threshold(
            group.timestamp_sec.to_numpy(float), smoothed, labels, observed, background,
            warning_seconds=config.sph_seconds + config.sop_seconds,
            max_fpr_per_hour=config.max_background_fpr_per_hour,
            max_tiw=config.max_background_tiw,
        )
        rows.append({"patient_id": patient_id, "adapted": bool(args.adapted), "sph_seconds": config.sph_seconds, **selection})
    if not rows:
        raise ValueError("no enrollment rows were found")
    pd.DataFrame(rows).to_csv(output, index=False)


def replay(args: argparse.Namespace) -> None:
    scores = _read_scores(Path(args.scores))
    events = _read_events(Path(args.annotations))
    thresholds = pd.read_csv(args.thresholds)
    required = {"patient_id", "threshold"}
    missing = required.difference(thresholds.columns)
    if missing:
        raise ValueError(f"threshold CSV is missing columns: {sorted(missing)}")
    thresholds["patient_id"] = thresholds["patient_id"].astype(str)
    thresholds["threshold"] = pd.to_numeric(thresholds["threshold"], errors="raise")
    config = AlarmConfig(
        sph_seconds=args.sph_seconds, sop_seconds=args.sop_seconds,
        ema_tau_seconds=args.ema_tau_seconds, max_gap_seconds=args.max_gap_seconds,
        minimum_prediction_coverage=args.minimum_prediction_coverage,
    )
    rows: list[dict[str, object]] = []
    for patient_id, group in scores[scores.split.eq("future")].groupby("patient_id", sort=True):
        match = thresholds[thresholds.patient_id.eq(patient_id)]
        if len(match) != 1:
            raise ValueError(f"expected one frozen threshold for patient {patient_id!r}")
        patient_events = events[events.patient_id.eq(patient_id)]
        smoothed = _smooth(group, adapted=args.adapted, score_type=args.score_type, config=config)
        result = evaluate_alarms(
            group.timestamp_sec.to_numpy(float), smoothed, float(match.iloc[0].threshold),
            _observed(group), patient_events.onset_sec.to_numpy(float), patient_events.offset_sec.to_numpy(float),
            config=config, retriggerable=args.retriggerable,
        )
        rows.append({"patient_id": patient_id, "adapted": bool(args.adapted), "retriggerable": bool(args.retriggerable), **result})
    if not rows:
        raise ValueError("no future rows were found")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit enrollment thresholds and replay continuous-clock alarms.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(command: argparse.ArgumentParser) -> None:
        command.add_argument("--scores", required=True, help="CSV with timestamped model scores")
        command.add_argument("--annotations", required=True, help="CSV with seizure onset and offset annotations")
        command.add_argument("--output", required=True, help="output threshold or metric CSV")
        command.add_argument("--adapted", action="store_true", help="apply the 1:1-to-2:1 logit prior correction")
        command.add_argument("--score-type", choices=("probability", "logit"), default="probability")
        command.add_argument("--sph-seconds", type=float, default=300.0)
        command.add_argument("--sop-seconds", type=float, default=1800.0)
        command.add_argument("--ema-tau-seconds", type=float, default=180.0)
        command.add_argument("--max-gap-seconds", type=float, default=60.0)
        command.add_argument(
            "--minimum-prediction-coverage", type=float, default=0.90,
            help="minimum observed fraction of a prediction interval (default: 0.90)",
        )

    fit = sub.add_parser("fit", help="select an enrollment-only threshold")
    common(fit)
    fit.add_argument("--max-fpr-per-hour", type=float, default=0.30)
    fit.add_argument("--max-tiw", type=float, default=0.15)
    fit.set_defaults(function=fit_thresholds)

    replay_parser = sub.add_parser("replay", help="evaluate a frozen threshold on future rows")
    common(replay_parser)
    replay_parser.add_argument("--thresholds", required=True, help="threshold CSV produced by fit")
    replay_parser.add_argument("--retriggerable", action="store_true", help="report the separate retriggerable policy")
    replay_parser.set_defaults(function=replay)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if not 0.0 <= args.minimum_prediction_coverage <= 1.0:
        parser.error("--minimum-prediction-coverage must lie in [0, 1]")
    args.function(args)


if __name__ == "__main__":
    main()

