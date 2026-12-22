"""Windowed feature extraction for the ride-relative v3 files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import zipfile
from typing import Iterable

import math

import numpy as np
import pandas as pd
from audit import original_order, session_info
from scipy.signal import find_peaks
from scipy.integrate import trapezoid
from scipy.stats import entropy, linregress


@dataclass
class SessionSpec:
    dataset_root: Path | zipfile.Path
    participant_id: str
    condition: str

    @property
    def participant_root(self) -> Path | zipfile.Path:
        return self.dataset_root / "raw_data" / self.participant_id


# Input files may be native Path or zipfile.Path instances.
STREAMS = {
    "eda": ("smartwatch", "eda.csv", "ride_time_us", "us", ("value",)),
    "bvp": ("smartwatch", "bvp.csv", "ride_time_us", "us", ("value",)),
    "temp": ("smartwatch", "temp.csv", "ride_time_us", "us", ("value",)),
    "sw_acc": ("smartwatch", "accelerometer.csv", "ride_time_us", "us", ("x", "y", "z")),
    "mobile_acc": ("accelerometer", "accelerometer.csv", "ride_time_ns", "ns", ("x", "y", "z")),
    "gaze": ("eye_tracker", "gaze.csv", "ride_time_ns", "ns", ("gaze x [px]", "gaze y [px]")),
    "fixations": ("eye_tracker", "fixations.csv", "start_ride_time_ns", "ns", ("duration [ms]",)),
    "blinks": ("eye_tracker", "blinks.csv", "start_ride_time_ns", "ns", ("duration [ms]",)),
    "pupil": ("eye_tracker", "pupil_diameter.csv", "ride_time_ns", "ns",
              ("pupil diameter left [mm]", "pupil diameter right [mm]")),
    "labels": ("video_feedback", "video_feedback.csv", "ride_time_us", "us", ("Stress Level",)),
}


def _read_csv_if_exists(path):
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            return pd.read_csv(fh, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_session_data(spec: SessionSpec, audit=None):
    """Read each input independently. Preserve duplicate annotation rows."""
    data = dict.fromkeys(STREAMS)
    if audit is None:
        audit = {}
    for key, (folder, name, col, unit, required) in STREAMS.items():
        file = spec.participant_root / folder / spec.condition / name
        df = _read_csv_if_exists(file)
        if df is None:
            audit[key] = "absent"
            continue
        if df.empty:
            audit[key] = "header_only" if len(df.columns) else "blank"
            continue
        if key == "labels":
            df = df.rename(columns={"Video Frame": "Frame", "Stress_Level": "Stress Level"})
            if not df.columns.is_unique:
                raise ValueError("Ambiguous annotation columns")
        missing = [c for c in (col, *required) if c not in df]
        timing_only = key == "gaze" and col in df and len(missing) == 2
        if missing and not timing_only:
            raise ValueError(f"{key} lacks required columns: {missing}")
        stamps = pd.to_numeric(df[col], errors="raise")
        if not pd.api.types.is_integer_dtype(stamps):
            if stamps.isna().any() or (stamps.abs() >= 2**53).any() or (stamps % 1 != 0).any():
                raise ValueError(f"{key}: missing, fractional or imprecise timestamp")
        idx = pd.to_timedelta(stamps.astype("int64").to_numpy(), unit=unit).as_unit("ns")
        if idx.hasnans or idx.min() < pd.Timedelta(0) or idx.max() >= pd.Timedelta(days=1):
            raise ValueError(f"{key}: invalid timestamp")
        original_order(key, df, idx, audit)
        if timing_only:
            audit[key] = "timing_only"
            continue
        if key == "labels":
            vals = pd.to_numeric(df["Stress Level"], errors="raise")
            if not vals.isin([1, 2, 3, 4, 5]).all():
                raise ValueError("Stress scores must be integers from 1 to 5")
            df["Stress Level"] = vals
        if key == "gaze":
            x, y = required
            valid = np.isfinite(df[x]) & np.isfinite(df[y])
            if "worn" in df:
                valid &= df["worn"].eq(1)
            if not valid.any():
                audit[key] = "no_valid_coordinates"
                continue
            df.loc[~valid, [x, y]] = np.nan
        df.index = idx.rename("timestamp")
        data[key] = df.sort_index(kind="stable") if not idx.is_monotonic_increasing else df
        audit[key] = "available"
    return data


def discover_sessions(dataset_root):
    """Discover sensor-only rides as well as rides with a rating file."""
    root = dataset_root / "raw_data"
    if not root.is_dir():
        raise FileNotFoundError("Expected raw_data under the dataset root")
    return sorted((part.name, cond) for part in root.iterdir()
                  if part.is_dir() and part.name.startswith("P")
                  for cond in ("roadway", "sidewalk")
                  if any((part / category / cond).is_dir() for category in
                         ("accelerometer", "smartwatch", "eye_tracker", "video_feedback")))


def _continuous_streams(data: dict[str, pd.DataFrame | None]) -> Iterable[pd.DataFrame]:
    for key in ("eda", "bvp", "temp", "sw_acc", "mobile_acc", "gaze", "pupil"):
        df = data.get(key)
        if df is not None and not df.empty:
            yield df


def generate_windows(data: dict[str, pd.DataFrame | None], window_length: int, step_size: int) -> list[tuple[pd.Timedelta, pd.Timedelta]]:
    if window_length <= 0 or step_size <= 0:
        raise ValueError("Window length and step size must be positive")
    streams = list(_continuous_streams(data))
    if not streams:
        return []

    start = max(df.index.min() for df in streams)
    end = min(df.index.max() for df in streams)

    windows: list[tuple[pd.Timedelta, pd.Timedelta]] = []
    current = start
    window_delta = pd.Timedelta(seconds=window_length)
    step_delta = pd.Timedelta(seconds=step_size)

    while current + window_delta <= end:
        windows.append((current, current + window_delta))
        current += step_delta

    return windows


def _compute_l2_stats(x: pd.Series, y: pd.Series, z: pd.Series) -> dict[str, float]:
    l2 = np.sqrt(x.to_numpy(dtype=float) ** 2 + y.to_numpy(dtype=float) ** 2 + z.to_numpy(dtype=float) ** 2)
    return {
        "acc_mean": float(np.mean(l2)),
        "acc_std": float(np.std(l2)),
        "acc_ratio_down": float(np.mean(l2 < np.mean(l2))),
        "acc_ratio_up": float(np.mean(l2 > np.mean(l2))),
    }


def extract_acc_features(window_df: pd.DataFrame) -> dict[str, float]:
    if window_df.empty:
        return {}

    x = window_df["x"]
    y = window_df["y"]
    z = window_df["z"]

    result = {
        "x_mean": float(x.mean()),
        "x_std": float(x.std(ddof=0)),
        "y_mean": float(y.mean()),
        "y_std": float(y.std(ddof=0)),
        "z_mean": float(z.mean()),
        "z_std": float(z.std(ddof=0)),
    }
    result.update(_compute_l2_stats(x, y, z))
    return result


def extract_temp_features(window_df: pd.DataFrame) -> dict[str, float]:
    if window_df.empty:
        return {}

    values = window_df["value"].to_numpy()
    x = np.arange(len(values))
    slope = float(linregress(x, values).slope) if len(values) > 1 else np.nan
    return {
        "mean_temp": float(np.mean(values)),
        "std_temp": float(np.std(values)),
        "min_temp": float(np.min(values)),
        "max_temp": float(np.max(values)),
        "dyn_range_temp": float(np.max(values) - np.min(values)),
        "slope_temp": slope,
    }


def extract_eda_features(window_df: pd.DataFrame) -> dict[str, float]:
    if window_df.empty:
        return {}

    signal = window_df["value"].to_numpy()
    tonic = pd.Series(signal).rolling(5, min_periods=1).mean().to_numpy()
    phasic = signal - tonic

    slope = float(linregress(np.arange(len(signal)), signal).slope) if len(signal) > 1 else np.nan
    peaks, props = find_peaks(phasic, height=0.01, distance=10)
    amplitudes = props.get("peak_heights", np.array([]))

    return {
        "mean_raw_eda": float(np.mean(signal)),
        "std_raw_eda": float(np.std(signal)),
        "mean_tonic_eda": float(np.mean(tonic)),
        "std_tonic_eda": float(np.std(tonic)),
        "mean_phasic_eda": float(np.mean(phasic)),
        "std_phasic_eda": float(np.std(phasic)),
        "max_phasic": float(np.max(phasic)),
        "min_eda": float(np.min(signal)),
        "max_eda": float(np.max(signal)),
        "eda_range": float(np.max(signal) - np.min(signal)),
        "eda_slope": slope,
        "tonic_ratio_down": float(np.mean(tonic < np.mean(tonic))),
        "tonic_ratio_up": float(np.mean(tonic > np.mean(tonic))),
        "num_scr": int(len(peaks)),
        "peaks_density": float(len(peaks) / len(phasic)) if len(phasic) else 0.0,
        "scr_mean_amp": float(np.mean(amplitudes)) if len(amplitudes) else 0.0,
        "scr_mean_height": float(np.mean(amplitudes)) if len(amplitudes) else 0.0,
        "scr_magnitude_sum": float(np.sum(amplitudes)) if len(amplitudes) else 0.0,
        "area_under_scr": float(trapezoid(phasic)) if len(phasic) > 1 else 0.0,
    }


def bvp_to_ibi(bvp_series: pd.Series, sampling_rate: int = 64, min_spacing: float = 0.4) -> pd.DataFrame:
    values = bvp_series.to_numpy()
    peaks, _ = find_peaks(values, distance=int(sampling_rate * min_spacing))
    peak_times = bvp_series.index[peaks]
    ibi_values = np.diff(peak_times.as_unit("ns").asi8) / 1_000_000.0
    valid_mask = ibi_values > 300
    peak_times = peak_times[1:][valid_mask]
    ibi_values = ibi_values[valid_mask]
    ibi_df = pd.DataFrame({"ibi": ibi_values}, index=peak_times)
    return ibi_df.sort_index()


def extract_hr_features(ibi_window: pd.DataFrame) -> dict[str, float]:
    if ibi_window.empty:
        return {}
    hr = 60000.0 / ibi_window["ibi"].to_numpy()
    if len(hr) == 0:
        return {}
    diffs = np.diff(hr)
    return {
        "hr_mean": float(np.mean(hr)),
        "hr_std": float(np.std(hr)),
        "hr_ratio_up": float(np.mean(diffs > 0)) if len(diffs) else np.nan,
        "hr_ratio_down": float(np.mean(diffs < 0)) if len(diffs) else np.nan,
    }


def extract_hrv_features(ibi_window: pd.DataFrame) -> dict[str, float]:
    if ibi_window.empty or len(ibi_window) <= 2:
        return {}

    ibi = ibi_window["ibi"].dropna().to_numpy()
    diff_ibi = np.diff(ibi)
    result = {
        "max_ibi": float(np.max(ibi)),
        "min_ibi": float(np.min(ibi)),
        "mean_ibi": float(np.mean(ibi)),
        "hr_mean_ibi": float(60000.0 / np.mean(ibi)),
        "rmssd": float(np.sqrt(np.mean(diff_ibi ** 2))) if len(diff_ibi) else np.nan,
        "sdnn": float(np.std(ibi)),
        "pnn20": float(np.mean(np.abs(diff_ibi) > 20) * 100) if len(diff_ibi) else np.nan,
        "pnn50": float(np.mean(np.abs(diff_ibi) > 50) * 100) if len(diff_ibi) else np.nan,
        "NN50": int(np.sum(np.abs(diff_ibi) > 50)) if len(diff_ibi) else 0,
    }

    # No frequency-domain estimates from an irregular series on a presumed 4 Hz grid.
    return result


def assign_aoi_bins_fixations(df: pd.DataFrame, grid_size: int = 5) -> pd.DataFrame:
    out = df.dropna(subset=["fixation x [px]", "fixation y [px]"]).copy()
    if out.empty:
        return out.assign(aoi_bin=[])
    out["x_bin"] = pd.cut(out["fixation x [px]"], bins=grid_size, labels=False, include_lowest=True)
    out["y_bin"] = pd.cut(out["fixation y [px]"], bins=grid_size, labels=False, include_lowest=True)
    out["aoi_bin"] = list(zip(out["x_bin"], out["y_bin"]))
    return out.dropna(subset=["aoi_bin"])


def compute_transition_entropy(aois: list[tuple[float, float]]) -> float:
    if len(aois) < 2:
        return 0.0
    transitions = [(aois[i], aois[i + 1]) for i in range(len(aois) - 1)]
    transition_counts: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
    from_counts: dict[tuple[float, float], int] = {}
    for src, dst in transitions:
        transition_counts[(src, dst)] = transition_counts.get((src, dst), 0) + 1
        from_counts[src] = from_counts.get(src, 0) + 1
    total = len(transitions)
    score = 0.0
    for src, src_count in from_counts.items():
        p_i = src_count / total
        outgoing = [count / src_count for (s, _), count in transition_counts.items() if s == src]
        score += -p_i * sum(p * math.log2(p) for p in outgoing if p > 0)
    return score


def extract_gaze_features(fixations_window: pd.DataFrame, gaze_window: pd.DataFrame) -> dict[str, float]:
    if gaze_window.empty and fixations_window.empty:
        return {}

    result: dict[str, float] = {}
    if len(fixations_window) >= 2 and {"fixation x [px]", "fixation y [px]"}.issubset(fixations_window):
        binned = assign_aoi_bins_fixations(fixations_window)
        aois = list(binned["aoi_bin"])
        if len(aois) >= 2:
            counts = pd.Series(aois).value_counts(normalize=True).to_numpy()
            result["stationary_gaze_entropy"] = float(entropy(counts, base=2))
            result["gaze_transition_entropy"] = float(compute_transition_entropy(aois))
    if not gaze_window.empty:
        gaze_window = gaze_window.dropna(subset=["gaze x [px]", "gaze y [px]"])
    if len(gaze_window) >= 2:
        result["horizontal_gaze_variability"] = float(np.std(gaze_window["gaze x [px]"]))
        result["vertical_gaze_variability"] = float(np.std(gaze_window["gaze y [px]"]))
    return result


def extract_fixation_features(window_df: pd.DataFrame) -> dict[str, float]:
    if window_df.empty:
        return {}
    return {"mean_fixation_duration": float(window_df["duration [ms]"].mean())}


def extract_pupil_features(window_df: pd.DataFrame) -> dict[str, float]:
    if window_df.empty:
        return {}
    mean_pd = (
        window_df["pupil diameter left [mm]"].to_numpy() + window_df["pupil diameter right [mm]"].to_numpy()
    ) / 2.0
    return {"mean_pd": float(np.mean(mean_pd))}


def extract_blink_features(window_df: pd.DataFrame, window_length: int) -> dict[str, float]:
    if window_df.empty:
        return {}
    ibi = np.diff(window_df["start_ride_time_ns"].astype(np.int64).to_numpy()) / 1e9
    return {
        "rate": float(len(window_df) / (window_length / 60.0)),
        "ibi": float(np.mean(ibi)) if len(ibi) else np.nan,
        "duration": float(window_df["duration [ms]"].mean()),
    }


def label_window(labels_df: pd.DataFrame | None, start: pd.Timedelta, end: pd.Timedelta) -> dict[str, float]:
    if labels_df is None or labels_df.empty:
        return {"stress_label": np.nan}
    window_labels = _slice(labels_df, start, end)["Stress Level" if "Stress Level" in labels_df.columns else "Stress_Level"].dropna()
    if window_labels.empty:
        return {"stress_label": np.nan}
    return {"stress_label": float(window_labels.mean())}


def _prefix_features(prefix: str, features: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in features.items()}


def _slice(df, start, end):
    if df is None:
        return pd.DataFrame()
    return df.iloc[df.index.searchsorted(start):df.index.searchsorted(end)]


def build_aligned_feature_table(spec: SessionSpec, window_length: int = 60,
                                step_size: int = 1, *, data=None, audit=None, timing=None,
                                include_provisional: bool = False) -> pd.DataFrame:
    """Apply the timing policy even when called without the command-line interface."""
    if timing is None:
        timing = session_info(spec)
    if data is None:
        data = load_session_data(spec, audit)
    labels = data.get("labels")
    count = 0 if labels is None else len(labels)
    if count != timing["rating_rows"]:
        raise ValueError("Rating count disagrees with the timing summary")
    if labels is None and (spec.participant_root / "video_feedback" / spec.condition / "video_feedback.csv").is_file():
        raise ValueError("Unexpected empty annotation file")
    status = timing["timing_status"]
    include = status == "reconstructed" or (status == "provisional" and include_provisional)
    windows = generate_windows(data, window_length=window_length, step_size=step_size)
    if not windows:
        return pd.DataFrame(columns=["participant_id", "condition", "window_start_ns", "window_end_ns",
                                     "timing_status", "ratings_used",
                                     "window_length_seconds", "step_size_seconds", "stress_label"])
    ibi_df = bvp_to_ibi(data["bvp"]["value"]) if data.get("bvp") is not None else None
    rows = []
    for start, end in windows:
        row = dict(participant_id=spec.participant_id, condition=spec.condition,
                   window_start_ns=start.value, window_end_ns=end.value,
                   timing_status=status, ratings_used=int(include), window_length_seconds=window_length,
                   step_size_seconds=step_size)
        for k, func in (("eda", extract_eda_features), ("temp", extract_temp_features),
                        ("sw_acc", extract_acc_features), ("mobile_acc", extract_acc_features),
                        ("pupil", extract_pupil_features)):
            if data.get(k) is not None:
                row.update(_prefix_features(k, func(_slice(data[k], start, end))))
        if ibi_df is not None:
            intervals = _slice(ibi_df, start, end)
            row.update(_prefix_features("hr", extract_hr_features(intervals)))
            row.update(_prefix_features("hrv", extract_hrv_features(intervals)))
        gaze = _slice(data.get("gaze"), start, end)
        fix = _slice(data.get("fixations"), start, end)
        row.update(_prefix_features("gaze", extract_gaze_features(fix, gaze)))
        row.update(_prefix_features("fixation", extract_fixation_features(fix)))
        if data.get("blinks") is not None:
            blink = _slice(data["blinks"], start, end)
            row.update(_prefix_features("blink", extract_blink_features(blink, window_length)))
        row.update(label_window(labels if include else None, start, end))
        rows.append(row)
    return pd.DataFrame(rows)
