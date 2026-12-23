"""Synthetic tests. Run from this directory with python -m unittest -v."""
from __future__ import annotations

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from audit import FIELDS, SUMMARY
from feature_extraction import SessionSpec, build_aligned_feature_table, load_session_data
from process_session import main


def make_ride(root, pid="P001", condition="roadway", status="reconstructed",
              phone=True, gaze="xy", seconds=61):
    spec = SessionSpec(root, pid, condition)

    def write(folder, name, contents):
        target = spec.participant_root / folder / condition / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(contents.encode("ascii"))

    method, camera, n, default = {
        "reconstructed": ("marker_motion", "action_camera", 3, 1),
        "provisional": ("marker_phone_start", "scene_camera", 3, 0),
        "unavailable": ("none", "unverified", 0, 0),
    }[status]
    if n:
        write("video_feedback", "video_feedback.csv",
              "Frame,Time,ride_time_us,Stress Level\n1800,60,60000000,5\n0,0,0,1\n0,0,0,1\n")
    stamps = [i * 10**9 for i in range(seconds + 1)]
    if phone:
        write("accelerometer", "accelerometer.csv",
              "ride_time_ns,x,y,z\n" + "".join(f"{t},1,2,3\n" for t in stamps))
    if gaze == "xy":
        write("eye_tracker", "gaze.csv", "ride_time_ns,worn,gaze x [px],gaze y [px]\n" +
              "".join(f"{t},{int(i != 0)},{i},{i}\n" for i, t in enumerate(stamps)))
    elif gaze == "time":
        write("eye_tracker", "gaze.csv", "ride_time_ns,worn\n" +
              "".join(f"{t},1\n" for t in stamps))
    with (root / SUMMARY).open("a", encoding="ascii", newline="") as f:
        writer = csv.writer(f)
        if not f.tell():
            writer.writerow(FIELDS)
        writer.writerow((pid, condition, status, method, camera, "not_applicable", n, default))
    return spec


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, dest, *args, source=None):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(["--dataset-root", str(source or self.root),
                         "--output-dir", str(self.root / "runs" / dest), *args])

    def source(self):
        source = self.root / "synthetic"
        source.mkdir(exist_ok=True)
        return source

    def test_boundaries_duplicates_unordered_and_empty_events(self):
        spec = make_ride(self.source(), phone=False)
        events = spec.participant_root / "eye_tracker" / spec.condition / "fixations.csv"
        for content, expected in [(None, "absent"), (b"\n", "blank"),
                                  (b"start_ride_time_ns,duration [ms]\n", "header_only")]:
            if content is not None:
                events.write_bytes(content)
            audit = {}
            table = build_aligned_feature_table(spec, audit=audit)
            self.assertEqual(audit["fixations"], expected)
            self.assertEqual(audit["duplicates"], 1)
            self.assertEqual(audit["backward"], 1)
            self.assertAlmostEqual(table.gaze_horizontal_gaze_variability.iloc[0],
                                   np.std(np.arange(1, 60)))
            self.assertEqual(list(table.stress_label), [1, 5])
            self.assertEqual(list(table.window_start_ns), [0, 10**9])
            self.assertEqual(list(table.window_end_ns), [60 * 10**9, 61 * 10**9])

    def test_timing_only_gaze(self):
        spec = make_ride(self.source(), gaze="time")
        audit = {}
        table = build_aligned_feature_table(spec, audit=audit)
        self.assertEqual(audit["gaze"], "timing_only")
        self.assertTrue(audit["gaze_ordered"])
        self.assertNotIn("gaze_hz", audit)
        self.assertFalse(any(c.startswith("gaze_") for c in table))

    def test_short_or_unusable_streams(self):
        source = self.source()
        a = make_ride(source, seconds=59)
        b = make_ride(source, "P002", phone=False, gaze="time")
        for spec in (a, b):
            self.assertTrue(build_aligned_feature_table(spec).empty)
        self.assertEqual(self.cli("empty", "--all-sessions", source=source), 1)

    def test_no_carry_forward_and_blink_crossing_boundary(self):
        spec = make_ride(self.source(), seconds=121)
        event = spec.participant_root / "eye_tracker" / spec.condition / "blinks.csv"
        event.write_text("start_ride_time_ns,duration [ms]\n59999000000,220\n")
        table = build_aligned_feature_table(spec)
        self.assertTrue(pd.isna(table.stress_label.iloc[-1]))
        self.assertEqual(table.blink_duration.iloc[0], 220)

    def test_watch_pulse(self):
        spec = make_ride(self.source(), phone=False, gaze=False)
        watch = spec.participant_root / "smartwatch" / spec.condition
        watch.mkdir(parents=True)
        for name, hz in [("bvp", 64), ("temp", 1), ("eda", 4)]:
            t = np.arange(61 * hz + 1)
            pd.DataFrame(dict(ride_time_us=t * (10**6 // hz), value=np.sin(t*2*np.pi/hz))).to_csv(
                watch / (name + ".csv"), index=False)
        table = build_aligned_feature_table(spec)
        self.assertAlmostEqual(table.hrv_mean_ibi.iloc[0], 1000)
        self.assertIn("eda_area_under_scr", table)
        self.assertFalse(any(c.endswith("total_power") for c in table))

    def test_sensor_only_ride_in_both_modes(self):
        spec = make_ride(self.source(), status="unavailable")
        for include in (False, True):
            table = build_aligned_feature_table(spec, include_provisional=include)
            self.assertTrue(table.stress_label.isna().all())
            self.assertTrue(table.mobile_acc_acc_mean.notna().all())
            self.assertTrue(table.ratings_used.eq(0).all())

    def test_provisional_is_opt_in(self):
        spec = make_ride(self.source(), status="provisional")
        default = build_aligned_feature_table(spec)
        other = build_aligned_feature_table(spec, include_provisional=True)
        self.assertTrue(default.stress_label.isna().all())
        self.assertEqual(list(other.stress_label), [1, 5])
        keep = [c for c in default if c not in {"stress_label", "ratings_used"}]
        pd.testing.assert_frame_equal(default[keep], other[keep])

    def test_single_session_and_existing_output(self):
        source = self.source()
        make_ride(source)
        args = ["--participant-id", "P001", "--condition", "roadway"]
        self.assertEqual(self.cli("run", *args, source=source/"raw_data"), 0)
        self.assertEqual(self.cli("run", *args, source=source), 2)

    def test_missing_or_inconsistent_summary(self):
        source = self.source()
        make_ride(source, status="provisional")
        manifest = source / SUMMARY
        content = manifest.read_text()
        manifest.write_text(content.replace(",3,0", ",3,1"))
        self.assertEqual(self.cli("incorrect", "--all-sessions", source=source), 2)
        manifest.write_text(content + content.splitlines()[-1] + "\n")
        self.assertEqual(self.cli("duplicate", "--all-sessions", source=source), 2)
        manifest.unlink()
        self.assertEqual(self.cli("missing", "--all-sessions", source=source), 2)

    def test_missing_required_ratings_does_not_stop_other_rides(self):
        source = self.source()
        first = make_ride(source)
        make_ride(source, "P002")
        (first.participant_root / "video_feedback" / "roadway" / "video_feedback.csv").unlink()
        self.assertEqual(self.cli("bad", "--all-sessions", source=source), 1)
        self.assertTrue((self.root/"runs/bad/P002_roadway_aligned_features.csv").exists())

    def test_invalid_timestamp_rejected(self):
        spec = make_ride(self.source())
        path = spec.participant_root / "accelerometer" / "roadway" / "accelerometer.csv"
        for t in ("-1", "1.5", "1000000000000000000"):
            path.write_text(f"ride_time_ns,x,y,z\n{t},1,2,3\n")
            with self.assertRaises(ValueError):
                load_session_data(spec)

    def test_zip_all_statuses_and_archive_mismatch(self):
        source = self.source()
        for i, status in enumerate(("reconstructed", "provisional", "unavailable"), start=1):
            make_ride(source, f"P{i:03d}", status=status)
        path = self.root/"sample.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in source.rglob("*.csv"):
                z.write(p, "nested/" + p.relative_to(source).as_posix())
        for mode, expected, extra in [("default", 2, []), ("sensitivity", 4, ["--include-provisional"])]:
            self.assertEqual(self.cli(mode, "--all-sessions", *extra, source=path), 0)
            report = json.loads((self.root/"runs"/mode/"verification.json").read_text())
            self.assertEqual(report["status_counts"], {"ok": 3})
            self.assertEqual(report["labeled_windows"], expected)
            self.assertEqual(report["windows"], 6)
        self.assertEqual(self.cli("wrong", "--verify-v3", source=path), 1)
        check = json.loads((self.root/"runs/wrong/verification.json").read_text())
        self.assertFalse(check["source"]["archive_matches"])
        self.assertEqual(check["v3_result"], "REVIEW_REQUIRED")


if __name__ == "__main__":
    unittest.main()
