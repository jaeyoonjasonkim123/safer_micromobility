# Public Dataset Code Release

This folder contains a standalone starter pipeline for the released e-scooter dataset. It is intentionally isolated from the full internal repository and only supports the public raw-data structure:

`raw_data/P<participant_id>/<modality>/<condition>/...`

## Purpose
The code reads the downloaded files and creates a window-aligned feature table that can be used for downstream analysis.

It supports:
- smartwatch raw files (`eda.csv`, `bvp.csv`, `temp.csv`, `accelerometer.csv`)
- eye-tracker raw files (`gaze.csv`, `fixations.csv`, `blinks.csv`, `pupil_diameter.csv`)
- smartphone accelerometer files (`accelerometer.csv`)
- video-feedback label files (`video_feedback.csv`)

It outputs:
- one aligned CSV per participant-condition session
- one row per time window
- modality-specific feature columns
- one window-level stress-label column from `video_feedback.csv`

## What This Release Does
For each labeled session, the script:
1. loads the available raw modality files
2. converts device timestamps to UTC datetimes
3. builds shared sliding windows across the overlapping session interval
4. computes core per-window features for each available modality
5. aligns all features on common `window_start` and `window_end`
6. maps video-feedback labels into windows using overlap with `Actual Timestamp`

## Temporal Alignment and Window-Based Feature Extraction

Files belonging to the same ride are linked by participant identifier and riding condition. The pipeline converts smartphone and eye-tracker timestamps from Unix nanoseconds and smartwatch and stress-annotation timestamps from Unix microseconds into a common UTC datetime representation.

Timestamp conversion standardizes the representation of time but does not correct clock offsets or drift between independently recording devices. Cross-device timing errors and the temporal correspondence between retrospective stress annotations and individual sensor events have not been quantified.

For each session, the pipeline determines the overlapping time interval of the available continuous sensor streams. By default, it generates sliding windows of `60` seconds with a step size of `1` second. Each window follows a half-open interval `[window_start, window_end)`, including observations at the start and excluding observations at the end.

Features are calculated separately for each available modality using common window boundaries. The resulting feature tables support window-based multimodal analysis without requiring one-to-one matching of raw sensor samples.

Retrospective stress ratings are aggregated using the arithmetic mean of entries whose `Actual Timestamp` falls within each window. Windows containing no new rating entries receive a missing value (`NaN`). The pipeline does not carry previous ratings forward.

Researchers requiring precise temporal correspondence between sensor measurements and annotated events should independently assess temporal alignment and account for potential timing uncertainty.

## What This Release Does Not Do
- it does not reproduce the full internal project
- it does not require the full project configuration system
- it does not include model training or mixed-effects analysis
- it does not reconstruct unavailable modalities
- it does not perform raw-signal synchronization across devices

## Dependencies
Install the minimal dependencies with:

```bash
pip install -r requirements.txt
```

## Usage
Process one session:

```bash
python process_session.py \
  --dataset-root /path/to/Multimodal_Dataset \
  --participant-id P2025001 \
  --condition roadway \
  --window-length 60 \
  --step-size 1 \
  --output-dir ./outputs
```

Process every labeled session:

```bash
python process_session.py \
  --dataset-root /path/to/Multimodal_Dataset \
  --all-sessions \
  --window-length 60 \
  --step-size 1 \
  --output-dir ./outputs
```

## Output Schema
Each output CSV contains:
- `participant_id`
- `condition`
- `window_start`
- `window_end`
- `window_length_seconds`
- `step_size_seconds`
- prefixed feature columns such as `eda_*`, `temp_*`, `sw_acc_*`, `mobile_acc_*`, `hr_*`, `hrv_*`, `gaze_*`, `fixation_*`, `pupil_*`, and `blink_*`
- `stress_label`

## Label Logic
Window-level labels are derived from `video_feedback.csv`.

Current starter-release behavior:
- the script selects all rows in `video_feedback.csv` whose `Actual Timestamp` falls within a given window
- if one or more label rows fall inside that window, their `Stress Level` or `Stress_Level` values are averaged and stored as `stress_label`
- if no label rows fall inside that window, `stress_label` is left empty (`NaN`)


## Missing Data Behavior
- if an entire condition folder is missing for a participant, that condition is unavailable in the public release; its absence does not establish whether the ride was completed.
- if a modality is missing within an existing participant-condition folder, the script still processes the session and leaves that modality’s feature columns absent for that output
- label discovery is driven by the presence of `video_feedback.csv`

## Notes
- the aligned windows are generated from the overlapping time span of the available continuous sensor streams for each session
- the default public configuration uses a `60`-second window and `1`-second step
- window-level labels are derived from `video_feedback.csv` rows whose `Actual Timestamp` falls within each window
- when multiple stress-label rows fall in the same window, the current starter release stores their mean as `stress_label`
- this starter release is intended to provide a reproducible pathway from raw released files to aligned feature tables without exposing the full internal codebase
