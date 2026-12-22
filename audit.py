"""Validate the version 3 archive and its ride-level timing summary."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
from pathlib import Path
import re
import zipfile

from metrics import original_order

ARCHIVE_SHA256 = "402c65cd5b82fbe440bd638b02977fed7bfaa5b97b6f526d0bee3bf5e3bc028d"
SUMMARY = "ride_timing_summary.csv"
FIELDS = ("participant_id", "condition", "timing_status", "timing_method",
          "video_source", "route_motion_check", "rating_rows", "default_include")
METHODS = {
    "reconstructed": {"gps_route_motion", "marker_motion", "scene_frame",
                      "gps_eye_imu", "gps_phone", "route_phone", "video_eye_motion"},
    "provisional": {"marker_phone_start"},
    "unavailable": {"none"},
}


@contextmanager
def dataset(source: Path):
    """Read a single v3 tree directly. No extraction is necessary."""
    if source.is_dir():
        root = source.parent if source.name == "raw_data" else source
        if not (root / "raw_data").is_dir() or not (root / SUMMARY).is_file():
            raise ValueError("Select the folder containing raw_data and the v3 timing summary")
        yield root
        return
    with zipfile.ZipFile(source) as z:
        files = [name for name in z.namelist() if not name.endswith("/")]
        if len(files) != len({n.casefold() for n in files}):
            raise ValueError("Duplicate file names in archive")
        if any("\\" in n or n.startswith("/") or ".." in n.split("/") for n in files):
            raise ValueError("Invalid path in archive")
        prefixes = [n[:-len(SUMMARY)] for n in files if n.split("/")[-1] == SUMMARY]
        if len(prefixes) != 1 or any(not n.startswith(prefixes[0]) for n in files):
            raise ValueError("Expected one v3 data tree and timing summary")
        yield zipfile.Path(z, at=prefixes[0])


def identify(path: Path):
    if path.is_dir():
        return {"type": "directory", "archive_matches": None}
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    return {"type": "ZIP", "sha256": value, "archive_matches": value == ARCHIVE_SHA256}


def timing_summary(root):
    """Validate before reading streams. Missing metadata must never enable a rating."""
    info = {}
    with (root / SUMMARY).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or []) != FIELDS:
            raise ValueError("Unexpected timing summary columns")
        for row in reader:
            key = row["participant_id"], row["condition"]
            if not re.fullmatch(r"P[0-9]{3}", key[0]) or key[1] not in {"roadway", "sidewalk"}:
                raise ValueError("Invalid participant code or condition")
            if key in info or None in row or None in row.values():
                raise ValueError("Duplicate or incomplete timing row")
            status = row["timing_status"]
            if row["timing_method"] not in METHODS.get(status, set()):
                raise ValueError("Inconsistent timing status or method")
            row["rating_rows"] = int(row["rating_rows"])
            if row["rating_rows"] < 0 or (row["rating_rows"] == 0) != (status == "unavailable"):
                raise ValueError("Inconsistent rating count")
            if row["default_include"] != str(int(status == "reconstructed")):
                raise ValueError("Inconsistent default rating policy")
            if row["video_source"] not in {"action_camera", "scene_camera", "unverified"}:
                raise ValueError("Unknown video source")
            if (row["video_source"] == "unverified") != (status == "unavailable"):
                raise ValueError("Inconsistent video status")
            expected = ({"ambiguous", "candidate"} if row["timing_method"] == "gps_route_motion"
                        else {"not_applicable"})
            if row["route_motion_check"] not in expected:
                raise ValueError("Unexpected motion comparison")
            info[key] = row
    return info


def session_info(spec):
    return timing_summary(spec.dataset_root)[spec.participant_id, spec.condition]
