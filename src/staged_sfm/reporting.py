from __future__ import annotations

import csv
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Sequence

__all__ = [
    "_capture_native_output",
    "_utc_now",
    "_write_csv",
    "_write_json",
    "_write_summary",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


@contextmanager
def _capture_native_output(path: Path) -> Generator[None, None, None]:
    sys.stdout.flush()
    sys.stderr.flush()
    with path.open("w", encoding="utf-8") as capture:
        saved_stdout = os.dup(1)
        saved_stderr = os.dup(2)
        try:
            os.dup2(capture.fileno(), 1)
            os.dup2(capture.fileno(), 2)
            try:
                yield
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved_stdout, 1)
                os.dup2(saved_stderr, 2)
        finally:
            os.close(saved_stdout)
            os.close(saved_stderr)


def _write_summary(path: Path, report: dict) -> None:
    selection = report.get("frame_selection", {})
    coverage = report.get("coverage", {})
    connectivity = report.get("connectivity", {})
    lines = [
        f"staged-sfm v{report['implementation_version']} adaptive reconstruction",
        f"Status: {report['status']}",
        f"COLMAP CLI: {report.get('colmap_cli_version', 'not recorded')}",
        f"Input images: {report['input_image_count']}",
        f"Initial seeds: {len(selection.get('seed_frames', []))}",
        f"Selected candidates: {len(selection.get('selected_frames', []))} "
        f"(minimum {selection.get('minimum_selected_frames', 'n/a')}, "
        f"met: {selection.get('minimum_met', 'n/a')})",
        f"Registered images: {report.get('registered_image_count', 0)}",
        f"Selected but unregistered: {len(report.get('registration_failures', []))}",
        f"Models: {len(report.get('models', []))}",
        f"Single connected model target met: {connectivity.get('target_met', 'not measured')}",
    ]
    for model in report.get("models", []):
        lines.append(
            "Model {id}: {registered_images} registered, {points} points, "
            "{mean_reprojection_error_px:.6f} px mean reprojection error".format(
                **model
            )
        )
    for stage, accelerator in report.get("accelerators", {}).items():
        lines.append(f"{stage.replace('_', ' ').title()}: {accelerator}")
    lines.append(
        f"Selected pair graph connected (>={connectivity.get('pair_acceptance_threshold_inliers', 'n/a')} "
        f"inliers): {connectivity.get('connected', 'not measured')}"
    )
    if coverage.get("measured"):
        lines.append(
            f"Temporal coverage: {coverage['covered_frames']}/"
            f"{report['input_image_count']} ({coverage['fraction']:.1%}), "
            f"target {coverage['target_fraction']:.1%}, "
            f"met: {coverage.get('target_met', 'not measured')}"
        )
    else:
        lines.append(
            f"Temporal coverage: not measured ({coverage.get('reason', 'unknown')})"
        )
    lines.append(
        f"Judged pairs: {len(report.get('pair_judgments', []))}; "
        f"unresolved intervals: {len(selection.get('unresolved_intervals', []))}"
    )
    if coverage.get("expansion_stop_reason"):
        lines.append(f"Adaptive expansion stopped: {coverage['expansion_stop_reason']}")
    lines.append("Stage timings:")
    for stage in report["stages"]:
        lines.append(f"  {stage['stage']}: {stage['elapsed_seconds']:.3f} s")
    lines.append(f"Total elapsed: {report.get('total_elapsed_seconds', 0):.3f} s")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
