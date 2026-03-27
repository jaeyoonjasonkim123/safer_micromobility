#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from feature_extraction import SessionSpec, build_aligned_feature_table, discover_labeled_sessions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create aligned window-level feature tables from the released raw e-scooter dataset."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to the dataset root that contains raw_data/ and README.md.",
    )
    parser.add_argument("--participant-id", type=str, help="Participant ID such as P2025001.")
    parser.add_argument("--condition", type=str, choices=["roadway", "sidewalk"], help="Ride condition.")
    parser.add_argument(
        "--all-sessions",
        action="store_true",
        help="Process every labeled session discovered under raw_data/*/video_feedback/*/video_feedback.csv.",
    )
    parser.add_argument("--window-length", type=int, default=60, help="Window length in seconds. Default: 60.")
    parser.add_argument("--step-size", type=int, default=1, help="Window step size in seconds. Default: 1.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where aligned feature CSV files will be written.",
    )
    return parser.parse_args()


def _session_output_path(output_dir: Path, participant_id: str, condition: str) -> Path:
    return output_dir / f"{participant_id}_{condition}_aligned_features.csv"


def _process_one(dataset_root: Path, output_dir: Path, participant_id: str, condition: str, window_length: int, step_size: int) -> None:
    spec = SessionSpec(
        dataset_root=dataset_root,
        participant_id=participant_id,
        condition=condition,
    )
    df = build_aligned_feature_table(spec, window_length=window_length, step_size=step_size)
    output_path = _session_output_path(output_dir, participant_id, condition)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Wrote {output_path} ({len(df)} windows)")


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()

    if args.all_sessions:
        sessions = discover_labeled_sessions(dataset_root)
        for participant_id, condition in sessions:
            _process_one(
                dataset_root=dataset_root,
                output_dir=output_dir,
                participant_id=participant_id,
                condition=condition,
                window_length=args.window_length,
                step_size=args.step_size,
            )
        return

    if not args.participant_id or not args.condition:
        raise SystemExit("Use --all-sessions or provide both --participant-id and --condition.")

    _process_one(
        dataset_root=dataset_root,
        output_dir=output_dir,
        participant_id=args.participant_id,
        condition=args.condition,
        window_length=args.window_length,
        step_size=args.step_size,
    )


if __name__ == "__main__":
    main()
