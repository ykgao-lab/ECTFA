"""Causal continuous-clock alarm mechanisms used by the ECTFA release.

The module operates on anonymized timestamps and model scores. It deliberately
does not load EEG, checkpoints, or private cohort metadata. All intervals use
seconds on one patient-specific clock. A score timestamp is the end of a scored
window; ``window_seconds`` describes the observed interval ending there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


Interval = tuple[float, float]


@dataclass(frozen=True)
class AlarmConfig:
    """Operational constants, with clinically interpretable defaults."""

    sph_seconds: float = 300.0
    sop_seconds: float = 1800.0
    ema_tau_seconds: float = 180.0
    max_gap_seconds: float = 60.0
    window_seconds: float = 21.0
    cluster_gap_seconds: float = 3600.0
    minimum_prediction_coverage: float = 0.80
    max_background_fpr_per_hour: float = 0.30
    max_background_tiw: float = 0.15


def union_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return sorted, merged half-open intervals."""
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a)
    merged: list[Interval] = []
    for left, right in ordered:
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return merged


def interval_duration(intervals: Iterable[Interval]) -> float:
    """Return the duration of the union of intervals in seconds."""
    return float(sum(right - left for left, right in union_intervals(intervals)))


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return pairwise intersection of two interval unions."""
    first, second = union_intervals(left), union_intervals(right)
    output: list[Interval] = []
    i = j = 0
    while i < len(first) and j < len(second):
        start = max(first[i][0], second[j][0])
        stop = min(first[i][1], second[j][1])
        if stop > start:
            output.append((start, stop))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return output


def subtract_intervals(base: Iterable[Interval], remove: Iterable[Interval]) -> list[Interval]:
    """Subtract a union of intervals from a base interval union."""
    result: list[Interval] = []
    removals = union_intervals(remove)
    for left, right in union_intervals(base):
        cursor = left
        for cut_left, cut_right in removals:
            if cut_right <= cursor:
                continue
            if cut_left >= right:
                break
            if cut_left > cursor:
                result.append((cursor, min(cut_left, right)))
            cursor = max(cursor, cut_right)
            if cursor >= right:
                break
        if cursor < right:
            result.append((cursor, right))
    return result


def point_in_intervals(value: float, intervals: Sequence[Interval]) -> bool:
    """Return whether a point lies in any half-open interval."""
    return any(left <= value < right for left, right in intervals)


def apply_adaptation_shift(scores: Sequence[float], score_type: str = "probability") -> np.ndarray:
    """Apply the enrollment prior-shift correction to probabilities or logits.

    The adaptation sampler has a 1:1 class prior while source training uses
    approximately 1:2 positive:negative sampling. On the logit scale this is
    an additive ``-log(2)`` correction. Input probabilities are converted to
    logits first, preserving their dynamic range instead of clipping ranks.
    """
    values = np.asarray(scores, dtype=float)
    if score_type == "probability":
        clipped = np.clip(values, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        logits = np.log(clipped / (1.0 - clipped))
    elif score_type == "logit":
        logits = values.copy()
    else:
        raise ValueError("score_type must be 'probability' or 'logit'")
    return logits - np.log(2.0)


def causal_ema(
    timestamps: Sequence[float],
    values: Sequence[float],
    recording_ids: Sequence[object] | None = None,
    *,
    tau_seconds: float = 180.0,
    max_gap_seconds: float = 60.0,
    exclusions: Iterable[Interval] = (),
) -> np.ndarray:
    """Smooth scores causally and reset at recordings, gaps, and exclusions.

    Excluded samples are returned as NaN. Each contiguous segment starts from
    its first observed value, and the decay factor uses the actual timestamp
    difference, so irregularly sampled recordings remain causal.
    """
    times = np.asarray(timestamps, dtype=float)
    raw = np.asarray(values, dtype=float)
    if times.ndim != 1 or raw.ndim != 1 or len(times) != len(raw):
        raise ValueError("timestamps and values must be one-dimensional arrays of equal length")
    if tau_seconds <= 0 or max_gap_seconds < 0:
        raise ValueError("tau_seconds must be positive and max_gap_seconds non-negative")
    ids = np.zeros(len(times), dtype=object) if recording_ids is None else np.asarray(recording_ids)
    if len(ids) != len(times):
        raise ValueError("recording_ids must have the same length as timestamps")
    cuts = union_intervals(exclusions)
    output = np.full(len(times), np.nan, dtype=float)
    previous_time: float | None = None
    previous_id: object | None = None
    state: float | None = None
    for index, (time, value, recording) in enumerate(zip(times, raw, ids)):
        excluded = point_in_intervals(float(time), cuts)
        crossed_exclusion = previous_time is not None and any(
            previous_time < right and time >= left for left, right in cuts
        )
        reset = (
            state is None
            or previous_time is None
            or recording != previous_id
            or time - previous_time > max_gap_seconds
            or excluded
            or crossed_exclusion
        )
        if excluded:
            state = None
            previous_time = float(time)
            previous_id = recording
            continue
        if reset:
            state = float(value)
        else:
            alpha = 1.0 - np.exp(-max(0.0, float(time - previous_time)) / tau_seconds)
            state = float(alpha * value + (1.0 - alpha) * state)
        output[index] = state
        previous_time = float(time)
        previous_id = recording
    return output


def cluster_events(
    onsets: Sequence[float], offsets: Sequence[float], gap_seconds: float = 3600.0
) -> list[dict[str, object]]:
    """Cluster seizures whose onset follows the previous offset too closely."""
    if len(onsets) != len(offsets):
        raise ValueError("onsets and offsets must have equal length")
    events = sorted((float(a), float(b), index) for index, (a, b) in enumerate(zip(onsets, offsets)))
    clusters: list[dict[str, object]] = []
    for onset, offset, index in events:
        if offset <= onset:
            raise ValueError("each seizure offset must be after its onset")
        if clusters and onset - float(clusters[-1]["offset"]) < gap_seconds:
            clusters[-1]["offset"] = max(float(clusters[-1]["offset"]), offset)
            clusters[-1]["members"].append(index)
        else:
            clusters.append({"onset": onset, "offset": offset, "members": [index]})
    return clusters


def strict_background_intervals(
    observed: Iterable[Interval],
    onsets: Sequence[float],
    offsets: Sequence[float],
    *,
    buffer_seconds: float = 4.0 * 3600.0,
) -> list[Interval]:
    """Keep observed recording time outside four-hour peri-ictal buffers."""
    exclusion = []
    for onset, offset in zip(onsets, offsets):
        exclusion.append((float(onset) - buffer_seconds, float(offset) + buffer_seconds))
    return subtract_intervals(observed, exclusion)


def alarm_episodes(
    timestamps: Sequence[float],
    smoothed_scores: Sequence[float],
    threshold: float,
    *,
    warning_seconds: float,
    retriggerable: bool = False,
) -> np.ndarray:
    """Convert threshold exceedances to independent warning episode starts."""
    times = np.asarray(timestamps, dtype=float)
    values = np.asarray(smoothed_scores, dtype=float)
    if len(times) != len(values):
        raise ValueError("timestamps and smoothed_scores must have equal length")
    finite = np.isfinite(values)
    candidates = np.sort(times[finite & (values >= threshold)])
    starts: list[float] = []
    active_until = -np.inf
    for time in candidates:
        if retriggerable:
            if time >= active_until:
                starts.append(float(time))
            active_until = max(active_until, float(time) + warning_seconds)
        elif time >= active_until:
            starts.append(float(time))
            active_until = float(time) + warning_seconds
    return np.asarray(starts, dtype=float)


def warning_intervals(episodes: Sequence[float], warning_seconds: float) -> list[Interval]:
    """Return the union of warning intervals."""
    return union_intervals((float(start), float(start) + warning_seconds) for start in episodes)


def _coverage(interval: Interval, observed: Sequence[Interval]) -> float:
    length = interval[1] - interval[0]
    return interval_duration(intersect_intervals([interval], observed)) / length if length else 0.0


def enrollment_threshold(
    timestamps: Sequence[float],
    smoothed_scores: Sequence[float],
    labels: Sequence[int],
    observed: Iterable[Interval],
    background: Iterable[Interval],
    *,
    warning_seconds: float,
    max_fpr_per_hour: float = 0.30,
    max_tiw: float = 0.15,
) -> dict[str, float | str]:
    """Select a frozen threshold using both support classes.

    Youden's J is maximized subject to independent background burden limits.
    The background denominator is strict-background observed time; no future
    score or annotation is consulted.
    """
    times = np.asarray(timestamps, dtype=float)
    scores = np.asarray(smoothed_scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    if not (len(times) == len(scores) == len(y)):
        raise ValueError("timestamps, scores, and labels must have equal length")
    positive, negative = y == 1, y == 0
    if not positive.any() or not negative.any():
        raise ValueError("enrollment support must contain both labels")
    background_union = union_intervals(background)
    bg_hours = interval_duration(background_union) / 3600.0
    thresholds = np.unique(np.r_[np.nextafter(np.nanmin(scores), -np.inf), np.nanquantile(scores, np.linspace(0, 1, 401)), np.nextafter(np.nanmax(scores), np.inf)])
    candidates: list[dict[str, float]] = []
    for threshold in thresholds:
        episodes = alarm_episodes(times, scores, float(threshold), warning_seconds=warning_seconds)
        warning = warning_intervals(episodes, warning_seconds)
        false_count = sum(point_in_intervals(float(start), background_union) for start in episodes)
        fpr = false_count / bg_hours if bg_hours else np.nan
        tiw = interval_duration(intersect_intervals(warning, background_union)) / interval_duration(background_union) if background_union else np.nan
        sensitivity = float(np.mean(scores[positive] >= threshold))
        specificity = float(np.mean(scores[negative] < threshold))
        candidates.append({"threshold": float(threshold), "support_sensitivity": sensitivity, "support_specificity": specificity, "support_j": sensitivity + specificity - 1.0, "background_fpr_per_hour": float(fpr), "background_tiw": float(tiw)})
    valid = [row for row in candidates if row["background_fpr_per_hour"] <= max_fpr_per_hour + 1e-12 and row["background_tiw"] <= max_tiw + 1e-12]
    if not valid:
        return {"threshold": float(np.nextafter(np.nanmax(scores), np.inf)), "support_sensitivity": 0.0, "support_specificity": 1.0, "support_j": 0.0, "background_fpr_per_hour": float("nan"), "background_tiw": float("nan"), "status": "no_eligible_threshold"}
    selected = sorted(valid, key=lambda row: (row["support_j"], row["support_sensitivity"], -row["background_tiw"], row["threshold"]), reverse=True)[0]
    return {**selected, "status": "eligible"}


def evaluate_alarms(
    timestamps: Sequence[float],
    smoothed_scores: Sequence[float],
    threshold: float,
    observed: Iterable[Interval],
    onsets: Sequence[float],
    offsets: Sequence[float],
    *,
    config: AlarmConfig = AlarmConfig(),
    retriggerable: bool = False,
) -> dict[str, float | int | str]:
    """Compute event sensitivity, strict FPR, TIW, lead time, and chance q."""
    observed_union = union_intervals(observed)
    episodes = alarm_episodes(timestamps, smoothed_scores, threshold, warning_seconds=config.sph_seconds + config.sop_seconds, retriggerable=retriggerable)
    if retriggerable:
        times = np.asarray(timestamps, dtype=float)
        scores = np.asarray(smoothed_scores, dtype=float)
        exceedances = times[np.isfinite(scores) & (scores >= threshold)]
        warnings = warning_intervals(exceedances, config.sph_seconds + config.sop_seconds)
    else:
        exceedances = episodes
        warnings = warning_intervals(episodes, config.sph_seconds + config.sop_seconds)
    clusters = cluster_events(onsets, offsets, config.cluster_gap_seconds)
    background = strict_background_intervals(observed_union, onsets, offsets)
    bg_duration = interval_duration(background)
    all_duration = interval_duration(observed_union)
    false = sum(point_in_intervals(float(start), background) for start in episodes)
    hits, leads = [], []
    for cluster in clusters:
        onset = float(cluster["onset"])
        prediction = (onset - config.sph_seconds - config.sop_seconds, onset - config.sph_seconds)
        if _coverage(prediction, observed_union) < config.minimum_prediction_coverage:
            continue
        qualifying = [float(onset) - start for start in exceedances if prediction[0] <= start < prediction[1]]
        hits.append(bool(qualifying))
        if qualifying:
            leads.append(min(qualifying) if retriggerable else max(qualifying))
    sensitivity = float(np.mean(hits)) if hits else float("nan")
    fpr = float(false * 3600.0 / bg_duration) if bg_duration else float("nan")
    tiw = interval_duration(intersect_intervals(warnings, background)) / bg_duration if bg_duration else float("nan")
    chance = float(1.0 - np.exp(-fpr * config.sop_seconds / 3600.0)) if np.isfinite(fpr) else float("nan")
    return {"episodes": int(len(episodes)), "false_alarms": int(false), "event_count": int(len(hits)), "hits": int(sum(hits)), "event_sensitivity": sensitivity, "false_alarms_per_hour": fpr, "background_tiw": float(tiw), "all_tiw": float(interval_duration(intersect_intervals(warnings, observed_union)) / all_duration) if all_duration else float("nan"), "median_lead_seconds": float(np.median(leads)) if leads else float("nan"), "chance_reference": chance, "sensitivity_excess": float(sensitivity - chance) if np.isfinite(sensitivity) and np.isfinite(chance) else float("nan")}
