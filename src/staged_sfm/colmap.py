from __future__ import annotations

import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Sequence

from staged_sfm.config import MAX_IMAGE_ID

__all__ = [
    "_analyze_cli_models",
    "_check_colmap_cuda",
    "_colmap_command_line",
    "_convert_model_to_text",
    "_image_pair_id",
    "_model_paths",
    "_read_database_metrics",
    "_read_pair_judgments",
    "_read_text_model_image_names",
    "_read_text_model_metrics",
    "_run_colmap_command",
    "_start_gpu_sampler",
    "_stop_gpu_sampler",
]


def _colmap_command_line(
    batch_path: Path, command: str, arguments: Sequence[str]
) -> str:
    return (
        f"call {subprocess.list2cmdline([str(batch_path)])} {command} "
        f"{subprocess.list2cmdline(list(arguments))}"
    )


def _run_colmap_command(
    batch_path: Path,
    command: str,
    arguments: Sequence[str],
    log_path: Path,
) -> None:
    command_line = _colmap_command_line(batch_path, command, arguments)
    with log_path.open("w", encoding="utf-8") as log_file:
        completed = subprocess.run(
            command_line,
            shell=True,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(
            f"COLMAP {command} exited with code {completed.returncode}. "
            f"See {log_path}.\n" + "\n".join(tail)
        )


def _check_colmap_cuda(batch_path: Path, log_path: Path) -> str:
    if not batch_path.is_file():
        raise FileNotFoundError(f"COLMAP batch file not found: {batch_path}")
    _run_colmap_command(batch_path, "-h", (), log_path)
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    version = next((line.strip() for line in lines if line.startswith("COLMAP ")), "")
    if not version:
        raise RuntimeError(f"Could not determine COLMAP version; see {log_path}")
    if "with CUDA" not in version:
        raise RuntimeError(
            f"GPU mode requires a CUDA-enabled COLMAP build; found: {version}"
        )
    return version


def _start_gpu_sampler(
    output_root: Path, gpu_index: int
) -> tuple[subprocess.Popen, tuple, dict]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        raise FileNotFoundError("GPU mode requires nvidia-smi on PATH")
    query = [
        nvidia_smi,
        f"--id={gpu_index}",
        "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    baseline = subprocess.run(
        query,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if baseline.returncode != 0 or not baseline.stdout.strip():
        raise RuntimeError(
            f"Could not query GPU {gpu_index}: {baseline.stderr.strip()}"
        )

    samples_path = output_root / "gpu_samples.csv"
    samples_path.write_text(
        "timestamp,utilization_gpu_percent,utilization_memory_percent,"
        "memory_used_mib,memory_free_mib,power_draw_watts\n",
        encoding="ascii",
    )
    stderr_path = output_root / "logs" / "nvidia-smi-stderr.log"
    samples_file = samples_path.open("a", encoding="ascii")
    stderr_file = stderr_path.open("w", encoding="utf-8")
    try:
        sampler = subprocess.Popen(
            [
                nvidia_smi,
                f"--id={gpu_index}",
                "--query-gpu=timestamp,utilization.gpu,utilization.memory,"
                "memory.used,memory.free,power.draw",
                "--format=csv,noheader,nounits",
                "--loop-ms=1000",
            ],
            stdout=samples_file,
            stderr=stderr_file,
        )
    except Exception:
        samples_file.close()
        stderr_file.close()
        raise
    metadata = {
        "gpu_index": gpu_index,
        "device": baseline.stdout.strip(),
        "samples": "device-wide nvidia-smi, one-second sampling; includes other processes",
        "memory_scope": "whole-device MiB, not process-local allocation",
    }
    return sampler, (samples_file, stderr_file), metadata


def _stop_gpu_sampler(sampler_state: tuple | None) -> None:
    if sampler_state is None:
        return
    sampler, files = sampler_state
    try:
        if sampler.poll() is None:
            sampler.terminate()
            try:
                sampler.wait(timeout=10)
            except subprocess.TimeoutExpired:
                sampler.kill()
                sampler.wait()
    finally:
        for file in files:
            file.close()


def _image_pair_id(image_id1: int, image_id2: int) -> int:
    if image_id1 == image_id2:
        raise ValueError("An image pair must contain two different image IDs")
    if not 0 < image_id1 < MAX_IMAGE_ID or not 0 < image_id2 < MAX_IMAGE_ID:
        raise ValueError("COLMAP image IDs must be positive and below MAX_IMAGE_ID")
    first, second = sorted((image_id1, image_id2))
    return first * MAX_IMAGE_ID + second


def _read_pair_judgments(
    database_path: Path,
    pairs: Sequence[tuple[str, str]],
    min_inliers: int,
) -> list[dict]:
    with sqlite3.connect(database_path) as connection:
        image_ids = {
            str(name): int(image_id)
            for image_id, name in connection.execute(
                "SELECT image_id, name FROM images"
            )
        }
        judgments: list[dict] = []
        for image1, image2 in pairs:
            if image1 not in image_ids or image2 not in image_ids:
                raise RuntimeError(
                    f"Image missing from COLMAP database: {image1}, {image2}"
                )
            pair_id = _image_pair_id(image_ids[image1], image_ids[image2])
            match_row = connection.execute(
                "SELECT rows FROM matches WHERE pair_id = ?", (pair_id,)
            ).fetchone()
            geometry_row = connection.execute(
                "SELECT rows FROM two_view_geometries WHERE pair_id = ?",
                (pair_id,),
            ).fetchone()
            inliers = int(geometry_row[0]) if geometry_row is not None else 0
            judgments.append(
                {
                    "image1": image1,
                    "image2": image2,
                    "raw_matches": int(match_row[0]) if match_row is not None else 0,
                    "geometric_verified": geometry_row is not None,
                    "inliers": inliers,
                    "accepted": inliers >= min_inliers,
                }
            )
    return judgments


def _read_database_metrics(database_path: Path) -> dict:
    with sqlite3.connect(database_path) as connection:
        image_rows = connection.execute(
            "SELECT image_id, name FROM images ORDER BY image_id"
        ).fetchall()
        keypoint_rows = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(rows), 0) FROM keypoints"
        ).fetchone()
        match_rows = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(rows), 0) FROM matches"
        ).fetchone()
        geometry_rows = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(rows), 0) FROM two_view_geometries"
        ).fetchone()

    return {
        "images": len(image_rows),
        "keypoint_images": int(keypoint_rows[0]),
        "keypoints_total": int(keypoint_rows[1]),
        "matched_pairs": int(match_rows[0]),
        "raw_matches_total": int(match_rows[1]),
        "verified_pairs": int(geometry_rows[0]),
        "geometric_inliers_total": int(geometry_rows[1]),
    }


def _model_paths(model_root: Path) -> dict[int, Path]:
    return {
        int(path.name): path
        for path in sorted(model_root.iterdir(), key=lambda item: item.name)
        if path.is_dir() and path.name.isdecimal()
    }


def _read_text_model_image_names(images_path: Path) -> set[str]:
    lines = images_path.read_text(encoding="utf-8").splitlines()
    names: set[str] = set()
    line_index = 0
    while line_index < len(lines):
        image_record = lines[line_index].strip()
        if not image_record or image_record.startswith("#"):
            line_index += 1
            continue
        fields = image_record.split(maxsplit=9)
        if len(fields) != 10:
            raise RuntimeError(
                f"Invalid COLMAP image record in {images_path}: {image_record}"
            )
        names.add(fields[9])
        line_index += 2
    return names


def _read_text_model_metrics(model_path: Path) -> dict:
    images_path = model_path / "images.txt"
    points_path = model_path / "points3D.txt"
    registered_names = _read_text_model_image_names(images_path)
    points = 0
    observations = 0
    reprojection_error_total = 0.0
    for line in points_path.read_text(encoding="utf-8").splitlines():
        point_record = line.strip()
        if not point_record or point_record.startswith("#"):
            continue
        fields = point_record.split()
        track_fields = len(fields) - 8
        if len(fields) < 8 or track_fields % 2:
            raise RuntimeError(
                f"Invalid COLMAP 3D point record in {points_path}: {point_record}"
            )
        points += 1
        observations += track_fields // 2
        reprojection_error_total += float(fields[7])

    return {
        "registered_images": len(registered_names),
        "registered_image_names": sorted(registered_names),
        "frames": len(registered_names),
        "points": points,
        "observations": observations,
        "mean_track_length": observations / points if points else 0.0,
        "mean_reprojection_error_px": (
            reprojection_error_total / points if points else 0.0
        ),
    }


def _convert_model_to_text(
    colmap_batch: Path,
    model_path: Path,
    text_path: Path,
    log_path: Path,
) -> None:
    text_path.mkdir(parents=True, exist_ok=True)
    _run_colmap_command(
        colmap_batch,
        "model_converter",
        (
            "--input_path",
            str(model_path),
            "--output_path",
            str(text_path),
            "--output_type",
            "TXT",
        ),
        log_path,
    )


def _analyze_cli_models(
    colmap_batch: Path,
    models_by_id: dict[int, Path],
    sparse_root: Path,
    text_root: Path,
    logs_root: Path,
) -> list[dict]:
    models: list[dict] = []
    model_ids = set(models_by_id)
    for existing_path in sparse_root.iterdir():
        if (
            existing_path.is_dir()
            and existing_path.name.isdecimal()
            and int(existing_path.name) not in model_ids
        ):
            shutil.rmtree(existing_path)
    for model_id, source_path in sorted(models_by_id.items()):
        model_path = sparse_root / str(model_id)
        if model_path.exists():
            if not model_path.is_dir():
                raise RuntimeError(f"Expected a model directory at {model_path}")
            shutil.rmtree(model_path)
        shutil.copytree(source_path, model_path)
        required_files = ("cameras.bin", "images.bin", "points3D.bin")
        missing = [name for name in required_files if not (model_path / name).is_file()]
        if missing:
            raise RuntimeError(
                f"COLMAP model {model_id} is missing binary files: {', '.join(missing)}"
            )

        text_path = text_root / str(model_id)
        _convert_model_to_text(
            colmap_batch,
            model_path,
            text_path,
            logs_root / f"model_converter_{model_id}.log",
        )
        model_metrics = _read_text_model_metrics(text_path)
        _run_colmap_command(
            colmap_batch,
            "model_analyzer",
            ("--path", str(model_path)),
            logs_root / f"model_analyzer_{model_id}.log",
        )
        models.append(
            {
                "id": int(model_id),
                "path": str(Path("sparse") / str(model_id)),
                **model_metrics,
            }
        )
    return models
