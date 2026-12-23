"""Inventory and measurement checks in original file order."""
from collections import Counter
import numpy as np


def inventory(spec, row):
    """Category presence counts any matching CSV. Count newline-only eye files separately."""
    condition = spec.condition
    row["eye_csv"] = row["newline_eye"] = row["newline_saccades"] = 0
    for folder, name in [("accelerometer","phone"), ("smartwatch","watch"), ("eye_tracker","eye")]:
        path = spec.participant_root / folder / condition
        files = [x for x in path.iterdir() if x.is_file() and not x.name.startswith(".")
                 and x.name.lower().endswith(".csv")] if path.is_dir() else []
        row[name+"_present"] = int(bool(files))
        if name == "eye":
            row["eye_csv"] = len(files)
            for x in files:
                with x.open("rb") as f:
                    if f.read(4) in (b"\n", b"\r\n", b"\r"):
                        row["newline_eye"] += 1
                        row["newline_saccades"] += int(x.name == "saccades.csv")
    row["all_present"] = row["phone_present"] * row["eye_present"] * row["watch_present"]


def original_order(key, df, idx, row):
    if key == "labels":
        row["duplicates"] = int(df.duplicated().sum())
        row["backward"] = int((idx[1:] < idx[:-1]).sum())
        row["ratings"] = len(df)
    if key in ("bvp", "mobile_acc", "gaze"):
        row[key+"_ordered"] = int(len(idx)>1 and (idx[1:] > idx[:-1]).all())
        if key == "gaze":
            xy = ["gaze x [px]", "gaze y [px]"]
            if not all(c in df for c in xy):
                return
            if "worn" in df:
                good = np.isfinite(df[xy]).all(axis=1) & df["worn"].eq(1)
                row["gaze_valid_pct"] = 100.0 * float(good.mean())
        else:
            cols = ["x","y","z"] if key=="mobile_acc" else ["value"]
            row[key+"_finite"] = int(np.isfinite(df[cols]).all().all())
        if row[key+"_ordered"]:
            row[key+"_hz"] = (len(df)-1)*1e9/(int(idx.asi8[-1])-int(idx.asi8[0]))


def compare(rows):
    def vals(k): return [r[k] for r in rows if k in r]
    def stats(k):
        x=vals(k)
        return [len(x), *[round(float(v), 2) for v in (min(x), np.median(x), max(x))]] if x else [0]
    per_person = Counter(r["participant_id"] for r in rows)
    seen, expected = {}, {}
    def add(k, actual, target):
        seen[k] = actual
        expected[k] = target
    add("participants", len(per_person), 37)
    add("sessions", len(rows), 66)
    add("two_conditions", sum(v==2 for v in per_person.values()), 29)
    add("one_condition", sum(v==1 for v in per_person.values()), 8)
    for k in ("roadway","sidewalk"):
        add(k, vals("condition").count(k), 33)
    for k, target in {"phone_present":65, "watch_present":64, "eye_present":65, "all_present":62,
                      "eye_csv":390, "newline_eye":13, "newline_saccades":7,
                      "ratings":7486, "duplicates":1, "backward":5,
                      "mobile_acc_ordered":65, "gaze_ordered":65, "bvp_ordered":64,
                      "mobile_acc_finite":65, "bvp_finite":64}.items():
        add(k, sum(vals(k)), target)
    add("rides_with_backward", sum(x>0 for x in vals("backward")), 4)
    add("rides_with_newline", sum(x>0 for x in vals("newline_eye")), 7)
    add("timing_only_gaze", vals("gaze").count("timing_only"), 1)
    for k, target in {"ratings":[65,11,64,806],"mobile_acc_hz":[65,11.08,19.94,19.95],
                      "bvp_hz":[64,63.86,64,64],"gaze_hz":[64,198.94,199.50,199.71],
                      "gaze_valid_pct":[64,51.30,99.98,100]}.items():
        add(k+"_n_min_median_max", stats(k), target)
    add("status_counts", dict(Counter(vals("timing_status"))),
        {"reconstructed": 61, "provisional": 4, "unavailable": 1})
    add("provisional_rows", sum(r.get("ratings", 0) for r in rows if r.get("timing_status") == "provisional"), 339)
    add("labeled_sessions", len(vals("ratings")), 65)
    add("coordinate_files", len(vals("gaze_valid_pct")), 64)
    return {"observed":seen, "expected":expected,
            "mismatches":[k for k,v in expected.items() if v!=seen[k]]}
