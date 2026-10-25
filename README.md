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

## Alignment Logic
This release uses feature extraction within common timestamp windows as a means of feature-level synchronization, rather than raw-sample timestamp matching across devices.

This pipeline does not synchronize raw sensor streams by matching individual timestamps across devices. Instead, it performs alignment at the feature-window level.

For each session, the code first defines a shared sequence of sliding time windows using a fixed window length of `60` seconds and a step size of `1` second by default. For every window, the pipeline independently selects all smartwatch samples, eye-tracker samples, smartphone accelerometer samples, and video-feedback annotations whose timestamps fall within that same interval. Features are then computed separately within each modality using only the data contained in that interval.

Because all modality-specific features for a given output row are derived from the same `window_start` and `window_end`, the resulting feature table is temporally aligned across modalities without requiring one-to-one matching of raw timestamps. This is what we refer to as implicit synchronization. The alignment therefore occurs through shared window boundaries rather than through direct timestamp correspondence among raw sensor samples.

In other words, the pipeline combines modality-specific features extracted within identical timestamp windows without matching individual raw samples across devices.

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

If you want the release to use a different rule, such as nearest-label assignment or max-label assignment, that can be changed explicitly in the code and documented here.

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
