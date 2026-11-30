from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from staged_sfm.config import DEFAULT_CAMERA_MODEL, DEFAULT_COLMAP_BATCH
from staged_sfm.pipeline import run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="staged-sfm",
        description="Run adaptive masked structure-from-motion reconstruction.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run adaptive reconstruction")
    run_parser.add_argument("--images", type=Path, required=True)
    run_parser.add_argument("--masks", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="CPU worker limit for feature extraction (default: 8; matcher/mapper use COLMAP auto)",
    )
    run_parser.add_argument(
        "--colmap-batch",
        type=Path,
        default=DEFAULT_COLMAP_BATCH,
        help="CUDA-enabled COLMAP.bat (defaults to COLMAP_BATCH or the local install)",
    )
    run_parser.add_argument(
        "--camera-model",
        default=DEFAULT_CAMERA_MODEL,
        help=(
            "COLMAP camera model identifier for all input images "
            "(default: EQUIRECTANGULAR)"
        ),
    )
    run_parser.add_argument(
        "--gpu-index",
        type=int,
        default=0,
        help="CUDA device index used for feature extraction and matching (default: 0)",
    )
    run_parser.add_argument(
        "--initial-seed-count",
        type=int,
        default=8,
        help="number of uniformly spaced initial seed frames (default: 8)",
    )
    run_parser.add_argument(
        "--min-selected-frames",
        type=int,
        default=16,
        help="minimum candidate frames after adaptive selection (default: 16)",
    )
    run_parser.add_argument(
        "--split-min-width",
        type=int,
        default=4,
        help="stop recursively splitting intervals at this index width (default: 4)",
    )
    run_parser.add_argument(
        "--match-min-inliers",
        type=int,
        default=30,
        help="minimum two-view inliers for an accepted pair (default: 30)",
    )
    run_parser.add_argument(
        "--coverage-radius",
        type=int,
        default=4,
        help="maximum temporal index distance for coverage checks (default: 4)",
    )
    run_parser.add_argument(
        "--resume",
        action="store_true",
        help="resume an incomplete run in the existing output directory",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = run_pipeline(
            args.images,
            args.masks,
            args.output,
            args.threads,
            args.colmap_batch,
            args.gpu_index,
            args.initial_seed_count,
            args.min_selected_frames,
            args.split_min_width,
            args.match_min_inliers,
            args.coverage_radius,
            args.resume,
            args.camera_model,
        )
    except Exception as error:
        print(f"staged-sfm failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    coverage = report["coverage"]
    print(
        f"Run finished: {report['registered_image_count']}/"
        f"{report['selected_image_count']} selected registered from "
        f"{report['input_image_count']} inputs; single_model="
        f"{report['connectivity']['registered_images_connected']}; coverage="
        f"{coverage['fraction']:.1%}/{coverage['target_fraction']:.1%}; "
        f"quality_targets_met={report['quality_targets_met']}; report: "
        f"{args.output.resolve() / 'report.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
