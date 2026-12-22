# E-scooter sensor features and retrospective stress ratings

This repository provides a Python example for **version 3** of the [Multimodal Micromobility Stress Dataset](https://doi.org/10.6084/m9.figshare.31868863). Use the version with `ride_timing_summary.csv` and ride-relative time fields. The record DOI may point to a different version. The command below verifies the v3 ZIP by SHA-256.

The software reads sensor exports and reconstructed annotations, extracts features and calculates an entry-based rating mean. It does not reconstruct camera clocks from source footage or train a prediction model. The files needed to run the example are in the data archive. No participant data are distributed here.

## Run and verify

Use Python 3.10 or later in a virtual environment. From the folder containing `process_session.py`, run the synthetic tests and then the full release check. Replace the example paths with local paths. Use a different new or empty output directory for each run, outside the dataset.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python process_session.py --dataset-root /data/Multimodal_Dataset.zip --verify-v3 --output-dir ./primary
```

For an optional sensitivity analysis that also uses provisional rating times, run the second command separately.

```bash
python process_session.py --dataset-root /data/Multimodal_Dataset.zip --verify-v3 --include-provisional --output-dir ./sensitivity
```

Both runs retain the sensor features for every ride. The default run suppresses rating means on four rides with provisional times. One further ride has no usable source video for alignment and no rating file. Its rating means remain missing in both runs. The summary identifies the three route-based estimates with ambiguous motion matches, so users can also assess their influence separately.

| Expected output | Default | Include provisional |
| --- | ---: | ---: |
| Rides processed | 66 | 66 |
| Rides with a rating mean in at least one window | 61 | 65 |
| Riders contributing to those means | 36 | 37 |
| Total windows | 72,861 | 72,861 |
| Windows with a rating mean | 58,332 | 62,666 |
| Windows without a rating mean | 14,529 | 10,195 |

The reference run used Python 3.14.2, NumPy 2.4.1, pandas 3.0.0 and SciPy 1.17.0. The ZIP SHA-256 is `402c65cd5b82fbe440bd638b02977fed7bfaa5b97b6f526d0bee3bf5e3bc028d`.

## Process a subset or change the windows

Use the original v3 ZIP, its extracted `Multimodal_Dataset` folder or the `raw_data` folder with its timing summary in the parent directory. A single ride requires both key fields from the summary. For instance, the following commands process one ride and all rides with a custom window length, respectively.

```bash
python process_session.py --dataset-root /data/Multimodal_Dataset --participant-id P001 --condition roadway --output-dir ./one_ride
python process_session.py --dataset-root /data/Multimodal_Dataset.zip --all-sessions --window-length 30 --step-size 5 --output-dir ./custom
```

The optional `--workers 4` setting processes up to four rides concurrently. The default is one. Reserve `--verify-v3` for the original ZIP and standard 60-second windows with a one-second step. An extracted folder permits a metric comparison but cannot establish archive identity.

## How windows and ratings are defined

- The program uses signed integer offsets on the common ride clock. Phone and eye-tracker times use nanoseconds. Wrist and rating times use microseconds. The program converts these units to nanoseconds without changing the relative timing. The clock is local to each ride.
- The first window starts at the latest start time among usable continuous streams. These are phone acceleration, wrist acceleration, electrodermal activity, temperature, blood volume pulse, gaze with valid coordinates, and pupil diameter where available. Windows end no later than the earliest stream end. Time ranges can include gaps.
- A window includes its start and excludes its end. The example takes the arithmetic mean of the ratings entered within it. A window with no new entry has a missing mean. The example does not carry a previous rating forward. It keeps the duplicate row and uses a stable time sort after recording input-order checks.
- Ratings are retrospective ordinal reports. Averaging their entries is a descriptive choice. For a duration-weighted estimate, reconstruct a separate step function from the ordered entries and leave the time before the first report unlabeled.
- Adjacent default windows share 59 seconds of measurements and may reuse the same ratings. Separate riders across training and evaluation sets when studying generalization to new people.

## Measurements and missingness

Phone and wrist accelerometers differ in location and units. Electrodermal summaries use a trailing five-sample mean within the window and a residual. Sample-index slopes and peak summaries are examples. Detected peaks of the wrist blood volume pulse provide pulse intervals. The example supplies no ECG verification or frequency-domain estimates.

Gaze summaries require finite coordinate pairs and use the wear flag where present. A file with only time and wear information contributes to the timing audit only. Empty event exports are treated as missing. Fixations and blinks are assigned by event onset and retain their full duration. The gaze entropy calculation uses a five-by-five grid fitted to the observed fixation range in each window. Eye-tracker IMU and saccade files are included in the inventory only.

## Outputs

- `*_aligned_features.csv` contains the participant code, condition, timing status, window bounds in nanoseconds, window settings, available features and `stress_label`. The field `ratings_used` indicates whether the ride's annotations were enabled. An enabled ride can still have missing means in individual windows.
- `session_audit.csv` gives coverage, file and processing status, timing flags, missing counts and errors by ride. A status of `ok` means the selected processing policy was successfully applied, including planned suppression of ratings.
- `verification.json` reports package versions, overall counts, and requested release checks. A `MATCH` verifies the archive digest, programmed counts and summary metrics. It does not measure physical synchronization accuracy. Exit status 0 indicates success, 1 flags a result for review, and 2 indicates a setup or input error.

For older analyses, preserve the original dataset and matching code revision together. Recompute labels from version 3 before analyzing the updated data. The repository license applies to the software. The data record specifies the terms for dataset reuse.
