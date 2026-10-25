from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import math

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch
from scipy.stats import entropy, linregress


@dataclass
class SessionSpec:
    dataset_root: Path
    participant_id: str
    condition: str

    @property
    def participant_root(self) -> Path:
        return self.dataset_root / "raw_data" / self.participant_id


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def _set_datetime_index(df: pd.DataFrame, timestamp_col: str, unit: str) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out[timestamp_col], unit=unit, utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
    out = out.set_index("timestamp")
    return out


def load_session_data(spec: SessionSpec) -> dict[str, pd.DataFrame | None]:
    root = spec.participant_root
    condition = spec.condition

    eda = _read_csv_if_exists(root / "smartwatch" / condition / "eda.csv")
    bvp = _read_csv_if_exists(root / "smartwatch" / condition / "bvp.csv")
    temp = _read_csv_if_exists(root / "smartwatch" / condition / "temp.csv")
    sw_acc = _read_csv_if_exists(root / "smartwatch" / condition / "accelerometer.csv")
    mobile_acc = _read_csv_if_exists(root / "accelerometer" / condition / "accelerometer.csv")
    gaze = _read_csv_if_exists(root / "eye_tracker" / condition / "gaze.csv")
    fixations = _read_csv_if_exists(root / "eye_tracker" / condition / "fixations.csv")
    blinks = _read_csv_if_exists(root / "eye_tracker" / condition / "blinks.csv")
    pupil = _read_csv_if_exists(root / "eye_tracker" / condition / "pupil_diameter.csv")
    labels = _read_csv_if_exists(root / "video_feedback" / condition / "video_feedback.csv")

    data: dict[str, pd.DataFrame | None] = {
        "eda": _set_datetime_index(eda, "timestamp", "us") if eda is not None else None,
        "bvp": _set_datetime_index(bvp, "timestamp", "us") if bvp is not None else None,
        "temp": _set_datetime_index(temp, "timestamp", "us") if temp is not None else None,
        "sw_acc": _set_datetime_index(sw_acc, "timestamp", "us") if sw_acc is not None else None,
        "mobile_acc": _set_datetime_index(mobile_acc, "time", "ns") if mobile_acc is not None else None,
        "gaze": _set_datetime_index(gaze, "timestamp [ns]", "ns") if gaze is not None else None,
        "fixations": _set_datetime_index(fixations, "start timestamp [ns]", "ns") if fixations is not None else None,
        "blinks": _set_datetime_index(blinks, "start timestamp [ns]", "ns") if blinks is not None else None,
        "pupil": _set_datetime_index(pupil, "timestamp [ns]", "ns") if pupil is not None else None,
        "labels": _set_datetime_index(labels, "Actual Timestamp", "us") if labels is not None else None,
    }

    return data


def discover_labeled_sessions(dataset_root: Path) -> list[tuple[str, str]]:
    raw_root = dataset_root / "raw_data"
    sessions: list[tuple[str, str]] = []
    for label_file in sorted(raw_root.glob("P*/video_feedback/*/video_feedback.csv")):
        participant_id = label_file.parts[-4]
        condition = label_file.parts[-2]
        sessions.append((participant_id, condition))
    return sessions


def _continuous_streams(data: dict[str, pd.DataFrame | None]) -> Iterable[pd.DataFrame]:
    for key in ("eda", "bvp", "temp", "sw_acc", "mobile_acc", "gaze", "pupil"):
        df = data.get(key)
        if df is not None and not df.empty:
            yield df


def generate_windows(data: dict[str, pd.DataFrame | None], window_length: int, step_size: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    streams = list(_continuous_streams(data))
    if not streams:
        raise ValueError("No continuous streams are available for window generation.")

    start = max(df.index.min() for df in streams)
    end = min(df.index.max() for df in streams)

    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    current = start
    window_delta = pd.Timedelta(seconds=window_length)
    step_delta = pd.Timedelta(seconds=step_size)

    while current + window_delta <= end:
        windows.append((current, current + window_delta))
        current += step_delta

    return windows


def _compute_l2_stats(x: pd.Series, y: pd.Series, z: pd.Series) -> dict[str, float]:
    l2 = np.sqrt(x.to_numpy() ** 2 + y.to_numpy() ** 2 + z.to_numpy() ** 2)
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
        "area_under_scr": float(np.trapezoid(phasic)) if len(phasic) > 1 else 0.0,
    }


def bvp_to_ibi(bvp_series: pd.Series, sampling_rate: int = 64, min_spacing: float = 0.4) -> pd.DataFrame:
    values = bvp_series.to_numpy()
    peaks, _ = find_peaks(values, distance=int(sampling_rate * min_spacing))
    peak_times = bvp_series.index[peaks]
    ibi_values = np.diff(peak_times) / pd.Timedelta(milliseconds=1)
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

    fxx, pxx = welch(ibi, fs=4.0, nperseg=min(256, len(ibi)))
    bands = {"VLF": (0.003, 0.04), "LF": (0.04, 0.15), "HF": (0.15, 0.4)}
    band_powers: dict[str, float] = {}
    total_power = float(np.trapezoid(pxx, fxx))
    result["total_power"] = total_power

    for band, (low, high) in bands.items():
        mask = (fxx >= low) & (fxx <= high)
        band_power = float(np.trapezoid(pxx[mask], fxx[mask])) if mask.any() else 0.0
        band_powers[band] = band_power
        result[f"{band}_power"] = band_power

    result["LF_HF_ratio"] = float(band_powers["LF"] / band_powers["HF"]) if band_powers["HF"] > 0 else 0.0
    return result


def assign_aoi_bins_fixations(df: pd.DataFrame, grid_size: int = 5) -> pd.DataFrame:
    out = df.copy()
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
    if len(fixations_window) >= 2:
        binned = assign_aoi_bins_fixations(fixations_window)
        aois = list(binned["aoi_bin"])
        if aois:
            counts = pd.Series(aois).value_counts(normalize=True).to_numpy()
            result["stationary_gaze_entropy"] = float(entropy(counts, base=2))
            result["gaze_transition_entropy"] = float(compute_transition_entropy(aois))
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
    ibi = np.diff(window_df["start timestamp [ns]"].astype(np.int64).to_numpy()) / 1e9
    return {
        "rate": float(len(window_df) / (window_length / 60.0)),
        "ibi": float(np.mean(ibi)) if len(ibi) else np.nan,
        "duration": float(window_df["duration [ms]"].mean()),
    }


def label_window(labels_df: pd.DataFrame | None, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
    if labels_df is None or labels_df.empty:
        return {}
    window_labels = labels_df[(labels_df.index >= start) & (labels_df.index < end)]["Stress Level" if "Stress Level" in labels_df.columns else "Stress_Level"].dropna()
    if window_labels.empty:
        return {"stress_label": np.nan}
    return {"stress_label": float(window_labels.mean())}


def _prefix_features(prefix: str, features: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in features.items()}


def build_aligned_feature_table(spec: SessionSpec, window_length: int = 60, step_size: int = 1) -> pd.DataFrame:
    data = load_session_data(spec)
    windows = generate_windows(data, window_length=window_length, step_size=step_size)

    ibi_df = None
    if data.get("bvp") is not None and not data["bvp"].empty:
        ibi_df = bvp_to_ibi(data["bvp"]["value"])

    rows: list[dict[str, object]] = []
    for start, end in windows:
        row: dict[str, object] = {
            "participant_id": spec.participant_id,
            "condition": spec.condition,
            "window_start": start,
            "window_end": end,
            "window_length_seconds": window_length,
            "step_size_seconds": step_size,
        }

        eda = data.get("eda")
        if eda is not None:
            row.update(_prefix_features("eda", extract_eda_features(eda[(eda.index >= start) & (eda.index < end)])))

        temp = data.get("temp")
        if temp is not None:
            row.update(_prefix_features("temp", extract_temp_features(temp[(temp.index >= start) & (temp.index < end)])))

        sw_acc = data.get("sw_acc")
        if sw_acc is not None:
            row.update(_prefix_features("sw_acc", extract_acc_features(sw_acc[(sw_acc.index >= start) & (sw_acc.index < end)])))

        mobile_acc = data.get("mobile_acc")
        if mobile_acc is not None:
            row.update(
                _prefix_features(
                    "mobile_acc",
                    extract_acc_features(mobile_acc[(mobile_acc.index >= start) & (mobile_acc.index < end)]),
                )
            )

        if ibi_df is not None and not ibi_df.empty:
            ibi_window = ibi_df[(ibi_df.index >= start) & (ibi_df.index < end)]
            row.update(_prefix_features("hr", extract_hr_features(ibi_window)))
            row.update(_prefix_features("hrv", extract_hrv_features(ibi_window)))

        gaze = data.get("gaze")
        fixations = data.get("fixations")
        if gaze is not None and fixations is not None:
            gaze_window = gaze[(gaze.index >= start) & (gaze.index < end)]
            fixations_window = fixations[(fixations.index >= start) & (fixations.index < end)]
            row.update(_prefix_features("gaze", extract_gaze_features(fixations_window, gaze_window)))
            row.update(_prefix_features("fixation", extract_fixation_features(fixations_window)))

        pupil = data.get("pupil")
        if pupil is not None:
            row.update(_prefix_features("pupil", extract_pupil_features(pupil[(pupil.index >= start) & (pupil.index < end)])))

        blinks = data.get("blinks")
        if blinks is not None:
            row.update(
                _prefix_features(
                    "blink",
                    extract_blink_features(blinks[(blinks.index >= start) & (blinks.index < end)], window_length),
                )
            )

        row.update(label_window(data.get("labels"), start, end))
        rows.append(row)

    df = pd.DataFrame(rows)
    return df.sort_values(["participant_id", "condition", "window_start"]).reset_index(drop=True)
