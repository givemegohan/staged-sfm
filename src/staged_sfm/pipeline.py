from __future__ import annotations

import json
import logging
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Sequence, TypeVar

from staged_sfm import __version__
from staged_sfm.adaptive_mapping import run_adaptive_mapping
from staged_sfm.colmap import (
    _analyze_cli_models,
    _check_colmap_cuda,
    _read_database_metrics,
    _read_pair_judgments,
    _run_colmap_command,
    _start_gpu_sampler,
    _stop_gpu_sampler,
)
from staged_sfm.config import (
    COVERAGE_TARGET,
    DEFAULT_CAMERA_MODEL,
    DEFAULT_COLMAP_BATCH,
)
from staged_sfm.inputs import _stage_masks, discover_inputs
from staged_sfm.reporting import (
    _capture_native_output,
    _utc_now,
    _write_csv,
    _write_json,
    _write_summary,
)
from staged_sfm.selection import (
    _bridge_intervals,
    _canonical_pair,
    _fill_minimum_frames,
    _uniform_seed_indices,
)

StageResult = TypeVar("StageResult")


def run_pipeline(
    images_root: Path,
    masks_root: Path,
    output_root: Path,
    num_threads: int = 8,
    colmap_batch: Path = DEFAULT_COLMAP_BATCH,
    gpu_index: int = 0,
    initial_seed_count: int = 8,
    min_selected_frames: int = 16,
    split_min_width: int = 4,
    match_min_inliers: int = 30,
    coverage_radius: int = 4,
    resume: bool = False,
    camera_model: str = DEFAULT_CAMERA_MODEL,
) -> dict:
    if num_threads < 1:
        raise ValueError(f"Thread count must be positive: {num_threads}")
    if gpu_index < 0:
        raise ValueError(f"GPU index must be non-negative: {gpu_index}")
    if split_min_width < 1:
        raise ValueError(f"Minimum split width must be positive: {split_min_width}")
    if match_min_inliers < 1:
        raise ValueError(f"Minimum match inliers must be positive: {match_min_inliers}")
    if coverage_radius < 0:
        raise ValueError(f"Coverage radius must be non-negative: {coverage_radius}")
    camera_model = camera_model.strip()
    if not camera_model:
        raise ValueError("Camera model must not be empty")
    images_root = images_root.resolve()
    masks_root = masks_root.resolve()
    output_root = output_root.resolve()
    frames = discover_inputs(images_root, masks_root)
    if min_selected_frames < 2 or min_selected_frames > len(frames):
        raise ValueError(
            "Minimum selected frames must be between 2 and the input count "
            f"({len(frames)}): {min_selected_frames}"
        )
    seed_indices = _uniform_seed_indices(len(frames), initial_seed_count)
    if output_root.exists() and not resume:
        raise FileExistsError(
            f"Output directory already exists; choose a new path: {output_root}"
        )
    if resume and not output_root.is_dir():
        raise FileNotFoundError(
            f"Cannot resume because output directory does not exist: {output_root}"
        )
    for input_root in (images_root, masks_root):
        try:
            output_root.relative_to(input_root)
        except ValueError:
            continue
        raise ValueError(
            f"Output directory must not be inside an input directory: {input_root}"
        )

    if not resume:
        output_root.mkdir(parents=True)
    logs_root = output_root / "logs"
    sparse_root = output_root / "sparse"
    logs_root.mkdir(exist_ok=resume)
    sparse_root.mkdir(exist_ok=resume)
    pair_batches_root = output_root / "pair_batches"
    pair_batches_root.mkdir(exist_ok=resume)

    report_path = output_root / "report.json"
    resume_report: dict | None = None
    resume_colmap_version: str | None = None
    resume_pair_entries: list[dict] = []
    if resume:
        if not report_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume without a prior report: {report_path}"
            )
        if not (output_root / "database.db").is_file():
            raise FileNotFoundError(
                f"Cannot resume without the COLMAP database: {output_root / 'database.db'}"
            )
        pair_cache_path = output_root / "pair_cache.json"
        if not pair_cache_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume without the pair cache: {pair_cache_path}"
            )
        loaded_resume_report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_resume_report, dict):
            raise ValueError(f"Invalid resume report: {report_path}")
        resume_report = loaded_resume_report
        resume_colmap_version = resume_report.get("colmap_cli_version")
        resume_pair_entries = json.loads(pair_cache_path.read_text(encoding="utf-8"))[
            "pairs"
        ]

    logger = logging.getLogger(f"staged_sfm.run.{output_root.name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(logs_root / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)

    stage_records: list[dict] = []
    pair_cache: dict[tuple[str, str], dict] = {}
    matching_batch_number = 0
    selected_indices = set(seed_indices)
    auxiliary_frames: list[dict] = []
    report = {
        "status": "running",
        "implementation_version": __version__,
        "device_requested": f"CUDA GPU {gpu_index} for extraction/matching; CPU for mapping and bundle adjustment",
        "colmap_batch": str(colmap_batch.resolve()),
        "colmap_cli_version": None,
        "gpu": None,
        "accelerators": {
            "feature_extraction": f"pending CUDA GPU {gpu_index}",
            "matching": f"pending CUDA GPU {gpu_index}",
            "mapping": "CPU (COLMAP CLI incremental mapper)",
            "bundle_adjustment": "CPU (COLMAP CLI bundle_adjuster)",
        },
        "started_at": _utc_now(),
        "input_images_root": str(images_root),
        "input_masks_root": str(masks_root),
        "input_image_count": len(frames),
        "configuration": {
            "camera_model": camera_model,
            "camera_mode": "SINGLE",
            "mask_polarity": "white=use, black=exclude",
            "max_num_features": 8192,
            "max_image_size": -1,
            "pair_selection": "scheduled pair lists via CUDA COLMAP matches_importer",
            "mapper": "incremental",
            "mapping_backend": "COLMAP CLI mapper with image_list_path",
            "bundle_adjustment_backend": "COLMAP CLI bundle_adjuster (CPU)",
            "initial_seed_count": initial_seed_count,
            "min_selected_frames": min_selected_frames,
            "split_min_width": split_min_width,
            "match_min_inliers": match_min_inliers,
            "coverage_radius": coverage_radius,
            "coverage_target": COVERAGE_TARGET,
            "thread_limits": {
                "feature_extraction": num_threads,
                "matching": -1,
                "mapping": -1,
            },
            "gpu_index": gpu_index,
        },
        "frame_selection": {
            "strategy": (
                "uniform seeds, recursive bisection of failed adjacent intervals, "
                "minimum-frame floor, then adaptive expansion to connectivity "
                "and temporal-coverage targets"
            ),
            "seed_frames": [frames[index].image_name for index in seed_indices],
            "auxiliary_frames": [],
            "selected_frames": [frames[index].image_name for index in seed_indices],
            "selected_indices": seed_indices,
            "minimum_selected_frames": min_selected_frames,
            "minimum_met": None,
            "unresolved_intervals": [],
        },
        "stages": stage_records,
        "resume_count": 0,
        "models": [],
        "pair_judgments": [],
        "connectivity": None,
        "coverage": {
            "measured": False,
            "fraction": None,
            "target_fraction": COVERAGE_TARGET,
            "radius_frames": coverage_radius,
            "target_met": None,
            "expansion_stop_reason": None,
            "reason": "Coverage is measured after adaptive mapping.",
        },
        "error": None,
    }
    previous_elapsed = 0.0
    stage_prefix = ""
    if resume:
        assert resume_report is not None
        compatible = (
            resume_report.get("status") != "completed"
            and resume_report.get("implementation_version") == __version__
            and resume_report.get("input_images_root") == str(images_root)
            and resume_report.get("input_masks_root") == str(masks_root)
            and resume_report.get("input_image_count") == len(frames)
            and resume_report.get("colmap_batch") == str(colmap_batch.resolve())
            and resume_report.get("configuration") == report["configuration"]
        )
        if not compatible:
            logger.removeHandler(handler)
            handler.close()
            raise ValueError(
                "Existing run is complete or incompatible with the requested "
                "inputs, software, device, or parameters"
            )
        stage_records = list(resume_report.get("stages", []))
        report = resume_report
        report["stages"] = stage_records
        report["status"] = "running"
        report["finished_at"] = None
        report["error"] = None
        report["resume_count"] = int(report.get("resume_count", 0)) + 1
        stage_prefix = f"resume_{report['resume_count']:03d}_"
        previous_elapsed = float(report.get("total_elapsed_seconds", 0.0))
        saved_selection = report.get("frame_selection", {})
        saved_indices = saved_selection.get("selected_indices", [])
        if (
            not isinstance(saved_indices, list)
            or any(
                not isinstance(index, int) or index < 0 or index >= len(frames)
                for index in saved_indices
            )
            or not set(seed_indices).issubset(saved_indices)
        ):
            logger.removeHandler(handler)
            handler.close()
            raise ValueError("Existing report contains invalid selected-frame state")
        selected_indices = set(saved_indices)
        auxiliary_frames = list(saved_selection.get("auxiliary_frames", []))
        valid_names = {frame.image_name for frame in frames}
        for entry in resume_pair_entries:
            if entry["image1"] not in valid_names or entry["image2"] not in valid_names:
                logger.removeHandler(handler)
                handler.close()
                raise ValueError(
                    "Existing pair cache contains images outside the current input"
                )
            entry["accepted"] = int(entry["inliers"]) >= match_min_inliers
            entry["purposes"] = list(entry.get("purposes", []))
            entry.setdefault("batch", "")
            pair_cache[_canonical_pair(entry["image1"], entry["image2"])] = entry
        existing_batches = [
            int(match.group(1))
            for path in pair_batches_root.glob("batch_*.txt")
            if (match := re.fullmatch(r"batch_(\d+)\.txt", path.name))
        ]
        matching_batch_number = max(existing_batches, default=0)
    run_started = time.perf_counter()

    def persist_progress() -> None:
        report["total_elapsed_seconds"] = round(
            previous_elapsed + time.perf_counter() - run_started, 3
        )
        _write_json(report_path, report)
        _write_csv(
            output_root / "stage_metrics.csv",
            (
                "stage",
                "started_at",
                "finished_at",
                "elapsed_seconds",
                "exit_code",
                "status",
                "error",
                "log",
            ),
            stage_records,
        )

    def persist_pair_cache() -> None:
        pair_judgments = sorted(
            pair_cache.values(),
            key=lambda item: (item["image1"].casefold(), item["image2"].casefold()),
        )
        report["pair_judgments"] = pair_judgments
        _write_json(output_root / "pair_cache.json", {"pairs": pair_judgments})
        _write_csv(
            output_root / "pair_judgments.csv",
            (
                "image1",
                "image2",
                "raw_matches",
                "geometric_verified",
                "inliers",
                "accepted",
                "purposes",
                "batch",
            ),
            [
                {
                    **judgment,
                    "purposes": ";".join(judgment["purposes"]),
                }
                for judgment in pair_judgments
            ],
        )
        persist_progress()

    def run_stage(
        name: str,
        action: Callable[[], StageResult],
        capture_native_output: bool = True,
    ) -> StageResult:
        started_at = _utc_now()
        timer = time.perf_counter()
        record = {
            "stage": name,
            "started_at": started_at,
            "finished_at": None,
            "elapsed_seconds": 0.0,
            "exit_code": None,
            "status": "running",
            "error": "",
            "log": str(Path("logs") / f"{name}.log"),
        }
        stage_records.append(record)
        persist_progress()
        logger.info("Starting stage: %s", name)
        try:
            output_context = (
                _capture_native_output(logs_root / f"{name}.log")
                if capture_native_output
                else nullcontext()
            )
            with output_context:
                result = action()
            record["status"] = "completed"
            record["exit_code"] = 0
        except Exception as error:
            record["status"] = "failed"
            record["exit_code"] = 1
            record["error"] = f"{type(error).__name__}: {error}"
            logger.exception("Stage failed: %s", name)
            raise
        finally:
            record["finished_at"] = _utc_now()
            record["elapsed_seconds"] = round(time.perf_counter() - timer, 3)
            logger.info(
                "Finished stage %s in %.3f seconds (exit %s)",
                name,
                record["elapsed_seconds"],
                record["exit_code"],
            )
            persist_progress()
        return result

    def ensure_pairs(requested_pairs: Sequence[tuple[str, str]], purpose: str) -> None:
        nonlocal matching_batch_number
        new_pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for first, second in requested_pairs:
            if first == second:
                continue
            key = _canonical_pair(first, second)
            if key in seen:
                continue
            seen.add(key)
            existing = pair_cache.get(key)
            if existing is None:
                new_pairs.append(key)
            elif purpose not in existing["purposes"]:
                existing["purposes"].append(purpose)

        if new_pairs:
            matching_batch_number += 1
            batch_path = pair_batches_root / f"batch_{matching_batch_number:04d}.txt"
            for first, second in new_pairs:
                if any(character.isspace() for character in first + second):
                    raise ValueError(
                        "COLMAP pair-list matching does not support whitespace "
                        f"in image names: {first!r}, {second!r}"
                    )
            batch_path.write_text(
                "".join(f"{first} {second}\n" for first, second in new_pairs),
                encoding="utf-8",
            )
            stage_name = f"matching_batch_{matching_batch_number:04d}"
            run_stage(
                stage_name,
                lambda: _run_colmap_command(
                    colmap_batch,
                    "matches_importer",
                    (
                        "--database_path",
                        str(output_root / "database.db"),
                        "--match_list_path",
                        str(batch_path),
                        "--match_type",
                        "pairs",
                        "--FeatureMatching.use_gpu",
                        "1",
                        "--FeatureMatching.gpu_index",
                        str(gpu_index),
                    ),
                    logs_root / f"{stage_name}.log",
                ),
                capture_native_output=False,
            )
            judgments = _read_pair_judgments(
                output_root / "database.db", new_pairs, match_min_inliers
            )
            batch_relative_path = batch_path.relative_to(output_root).as_posix()
            for judgment in judgments:
                key = tuple(
                    sorted(
                        (judgment["image1"], judgment["image2"]),
                        key=str.casefold,
                    )
                )
                pair_cache[key] = {
                    **judgment,
                    "purposes": [purpose],
                    "batch": batch_relative_path,
                }
        persist_pair_cache()

    gpu_sampler = None
    try:
        persist_pair_cache()
        manifest = _stage_masks(frames, output_root)
        _write_csv(
            output_root / "dataset_manifest.csv",
            ("image", "mask", "colmap_mask", "image_bytes", "mask_bytes"),
            manifest,
        )
        logger.info("Staged %s masks", len(manifest))
        persist_progress()

        colmap_version = run_stage(
            f"{stage_prefix}colmap_cuda_check",
            lambda: _check_colmap_cuda(
                colmap_batch,
                logs_root / "colmap_cuda_check.log",
            ),
            capture_native_output=False,
        )
        report["colmap_cli_version"] = colmap_version
        if (
            resume
            and resume_colmap_version is not None
            and resume_colmap_version != colmap_version
        ):
            raise ValueError(
                "Existing run is incompatible with the installed COLMAP CLI version"
            )
        sampler_process, sampler_files, gpu_metadata = _start_gpu_sampler(
            output_root, gpu_index
        )
        gpu_sampler = (sampler_process, sampler_files)
        report["gpu"] = gpu_metadata
        report["accelerators"]["feature_extraction"] = (
            f"CUDA GPU {gpu_index} (COLMAP CLI)"
        )
        report["accelerators"]["matching"] = f"CUDA GPU {gpu_index} (COLMAP CLI)"
        logger.info("Using CUDA-enabled %s", colmap_version)
        persist_progress()

        database_path = output_root / "database.db"
        image_list_path = output_root / "image_list.txt"
        image_list_path.write_text(
            "".join(f"{frame.image_name}\n" for frame in frames),
            encoding="ascii",
        )

        run_stage(
            f"{stage_prefix}feature_extraction",
            lambda: _run_colmap_command(
                colmap_batch,
                "feature_extractor",
                (
                    "--database_path",
                    str(database_path),
                    "--image_path",
                    str(images_root),
                    "--image_list_path",
                    str(image_list_path),
                    "--ImageReader.camera_model",
                    camera_model,
                    "--ImageReader.single_camera",
                    "1",
                    "--ImageReader.mask_path",
                    str(output_root / "masks"),
                    "--FeatureExtraction.use_gpu",
                    "1",
                    "--FeatureExtraction.gpu_index",
                    str(gpu_index),
                    "--FeatureExtraction.num_threads",
                    str(num_threads),
                    "--FeatureExtraction.max_image_size",
                    "-1",
                    "--SiftExtraction.max_num_features",
                    "8192",
                ),
                logs_root / "feature_extraction.log",
            ),
            capture_native_output=False,
        )

        def image_pairs_from_indices(
            pairs: Sequence[tuple[int, int]],
        ) -> list[tuple[str, str]]:
            return [
                (frames[first].image_name, frames[second].image_name)
                for first, second in pairs
            ]

        bridge_additions, unresolved_intervals = _bridge_intervals(
            list(zip(seed_indices, seed_indices[1:], strict=False)),
            frames,
            selected_indices,
            pair_cache,
            ensure_pairs,
            split_min_width,
            "bridge",
        )
        auxiliary_frames.extend(bridge_additions)

        floor_additions = _fill_minimum_frames(
            sorted(selected_indices), len(frames), min_selected_frames
        )
        floor_pairs: list[tuple[int, int]] = []
        for index, left, right in floor_additions:
            selected_indices.add(index)
            auxiliary_frames.append(
                {
                    "index": index,
                    "image_name": frames[index].image_name,
                    "reason": "minimum_frame_floor_largest_gap",
                    "interval": [
                        frames[left].image_name,
                        frames[right].image_name,
                    ],
                }
            )
            floor_pairs.extend(((left, index), (index, right)))
        ensure_pairs(image_pairs_from_indices(floor_pairs), "minimum_floor")

        mapping_stages_root = output_root / "mapping_stages"
        mapping_stages_root.mkdir(exist_ok=resume)
        mapping_outcome = run_adaptive_mapping(
            frames=frames,
            selected_indices=selected_indices,
            min_selected_frames=min_selected_frames,
            auxiliary_frames=auxiliary_frames,
            unresolved_intervals=unresolved_intervals,
            pair_cache=pair_cache,
            report=report,
            match_min_inliers=match_min_inliers,
            output_root=output_root,
            mapping_stages_root=mapping_stages_root,
            coverage_radius=coverage_radius,
            colmap_batch=colmap_batch,
            database_path=database_path,
            images_root=images_root,
            logs_root=logs_root,
            split_min_width=split_min_width,
            ensure_pairs=ensure_pairs,
            persist_progress=persist_progress,
            run_stage=run_stage,
        )
        mapping_models = mapping_outcome.mapping_models
        mapping_round = mapping_outcome.mapping_round
        selected_names = mapping_outcome.selected_names
        selection_connectivity = mapping_outcome.selection_connectivity
        covered_names = mapping_outcome.covered_names
        registered_names = mapping_outcome.registered_names
        expansion_stop_reason = mapping_outcome.expansion_stop_reason
        adjusted_model_root = (
            mapping_stages_root / f"round_{mapping_round:03d}_adjusted"
        )

        def adjust_reconstructions() -> dict[int, Path]:
            adjusted_models: dict[int, Path] = {}
            adjustment_logs: list[str] = []
            for model_id, model_path in sorted(mapping_models.items()):
                adjusted_path = adjusted_model_root / str(model_id)
                adjusted_path.mkdir(parents=True, exist_ok=True)
                adjustment_log = logs_root / f"bundle_adjustment_model_{model_id}.log"
                _run_colmap_command(
                    colmap_batch,
                    "bundle_adjuster",
                    (
                        "--input_path",
                        str(model_path),
                        "--output_path",
                        str(adjusted_path),
                        "--BundleAdjustmentCeres.use_gpu",
                        "0",
                    ),
                    adjustment_log,
                )
                adjustment_logs.append(adjustment_log.name)
                adjusted_models[model_id] = adjusted_path
            (logs_root / f"{stage_prefix}global_bundle_adjustment.log").write_text(
                "COLMAP CLI bundle_adjuster completed for model logs:\n"
                + "".join(f"- {name}\n" for name in adjustment_logs),
                encoding="utf-8",
            )
            return adjusted_models

        adjusted_models = run_stage(
            f"{stage_prefix}global_bundle_adjustment",
            adjust_reconstructions,
            capture_native_output=False,
        )
        models = run_stage(
            f"{stage_prefix}model_analysis",
            lambda: _analyze_cli_models(
                colmap_batch,
                adjusted_models,
                sparse_root,
                output_root / "model_text",
                logs_root,
            ),
        )
        registered_names = {
            image_name
            for model in models
            for image_name in model["registered_image_names"]
        }
        all_names = [frame.image_name for frame in frames]
        database_metrics = run_stage(
            f"{stage_prefix}database_analysis",
            lambda: _read_database_metrics(database_path),
        )
        report["connectivity"] = {
            **selection_connectivity,
            "model_component_count": len(models),
            "registered_images_connected": len(models) == 1
            and len(registered_names) > 0,
            "target_met": len(models) == 1 and len(registered_names) > 0,
        }
        report["coverage"]["expansion_stop_reason"] = expansion_stop_reason
        report["quality_targets_met"] = bool(
            report["connectivity"]["target_met"]
            and report["coverage"]["fraction"] >= COVERAGE_TARGET
        )
        report.update(
            {
                "status": "completed",
                "finished_at": _utc_now(),
                "models": models,
                "database": database_metrics,
                "attempted_pair_count": len(pair_cache),
                "coverage": {
                    **report["coverage"],
                    "uncovered_images": sorted(set(all_names) - covered_names),
                },
                "pair_judgments": sorted(
                    pair_cache.values(),
                    key=lambda item: (
                        item["image1"].casefold(),
                        item["image2"].casefold(),
                    ),
                ),
                "selected_image_count": len(selected_indices),
                "registered_image_count": len(registered_names),
                "registered_images": sorted(registered_names),
                "unregistered_images": sorted(set(all_names) - registered_names),
                "not_selected_images": sorted(set(all_names) - set(selected_names)),
                "registration_failures": [
                    {
                        "image_name": name,
                        "reason": (
                            "selected candidate was not registered by the "
                            "incremental mapper"
                        ),
                        "diagnostic_logs": [
                            str(
                                Path("logs")
                                / f"incremental_mapping_round_{round_index:03d}.log"
                            )
                            for round_index in range(mapping_round + 1)
                        ],
                    }
                    for name in sorted(set(selected_names) - registered_names)
                ],
            }
        )
        persist_pair_cache()
    except Exception as error:
        report["status"] = "failed"
        report["finished_at"] = _utc_now()
        report["error"] = f"{type(error).__name__}: {error}"
        persist_progress()
        _write_summary(output_root / "summary.txt", report)
        logger.exception("Run failed")
        raise
    else:
        report["total_elapsed_seconds"] = round(
            previous_elapsed + time.perf_counter() - run_started, 3
        )
        _write_json(report_path, report)
        _write_summary(output_root / "summary.txt", report)
        logger.info("Run completed in %.3f seconds", report["total_elapsed_seconds"])
        return report
    finally:
        _stop_gpu_sampler(gpu_sampler)
        logger.removeHandler(handler)
        handler.close()
