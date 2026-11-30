from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

from staged_sfm.colmap import (
    _convert_model_to_text,
    _model_paths,
    _read_text_model_image_names,
    _run_colmap_command,
)
from staged_sfm.config import COVERAGE_TARGET
from staged_sfm.inputs import InputFrame
from staged_sfm.selection import (
    _bridge_intervals,
    _canonical_pair,
    _connected_components,
    _coverage_expansion_indices,
)


def _run_selected_images(
    *,
    colmap_batch: Path,
    database_path: Path,
    images_root: Path,
    mapping_output: Path,
    selected_image_list: Path,
    selected_names: Sequence[str],
    log_path: Path,
) -> dict[int, Path]:
    mapping_output.mkdir(parents=True, exist_ok=True)
    selected_image_list.parent.mkdir(parents=True, exist_ok=True)
    selected_image_list.write_text(
        "".join(f"{name}\n" for name in selected_names),
        encoding="ascii",
    )
    _run_colmap_command(
        colmap_batch,
        "mapper",
        (
            "--database_path",
            str(database_path),
            "--image_path",
            str(images_root),
            "--output_path",
            str(mapping_output),
            "--Mapper.image_list_path",
            str(selected_image_list),
            "--Mapper.random_seed",
            "0",
            "--Mapper.ba_use_gpu",
            "0",
        ),
        log_path,
    )
    return _model_paths(mapping_output)


@dataclass
class MappingOutcome:
    mapping_models: dict[int, Path]
    mapping_round: int
    selected_names: list[str]
    selection_connectivity: dict
    covered_names: set[str]
    registered_names: set[str]
    expansion_stop_reason: str


def run_adaptive_mapping(
    *,
    frames: Sequence[InputFrame],
    selected_indices: set[int],
    min_selected_frames: int,
    auxiliary_frames: list[dict],
    unresolved_intervals: list[dict],
    pair_cache: dict[tuple[str, str], dict],
    report: dict,
    match_min_inliers: int,
    output_root: Path,
    mapping_stages_root: Path,
    coverage_radius: int,
    colmap_batch: Path,
    database_path: Path,
    images_root: Path,
    logs_root: Path,
    split_min_width: int,
    ensure_pairs: Callable[[Sequence[tuple[str, str]], str], None],
    persist_progress: Callable[[], None],
    run_stage: Callable[..., Any],
) -> MappingOutcome:
    def refresh_selection_report() -> tuple[list[str], dict]:
        selected = [frames[index].image_name for index in sorted(selected_indices)]
        selection_judgments = [
            judgment
            for judgment in pair_cache.values()
            if any(
                purpose in judgment["purposes"]
                for purpose in (
                    "bridge",
                    "minimum_floor",
                    "component_bridge",
                    "coverage_expansion",
                )
            )
        ]
        connectivity = _connected_components(
            selected, selection_judgments, match_min_inliers
        )
        report["connectivity"] = connectivity
        report["frame_selection"].update(
            {
                "auxiliary_frames": auxiliary_frames,
                "selected_frames": selected,
                "selected_indices": sorted(selected_indices),
                "minimum_met": len(selected_indices) >= min_selected_frames,
                "unresolved_intervals": unresolved_intervals,
            }
        )
        if len(selected_indices) < min_selected_frames:
            report["frame_selection"]["minimum_unmet_reason"] = (
                "input frames exhausted before reaching the requested floor"
            )
        return selected, connectivity

    selected_names, selection_connectivity = refresh_selection_report()
    persist_progress()

    def registered_image_names(
        model_image_names: dict[int, set[str]],
    ) -> set[str]:
        return {
            image_name for names in model_image_names.values() for image_name in names
        }

    def inspect_mapping_models(
        models_by_id: dict[int, Path],
    ) -> dict[int, set[str]]:
        text_root = mapping_stages_root / f"round_{mapping_round:03d}_text"
        model_image_names: dict[int, set[str]] = {}
        for model_id, model_path in sorted(models_by_id.items()):
            text_path = text_root / str(model_id)
            _convert_model_to_text(
                colmap_batch,
                model_path,
                text_path,
                logs_root / f"model_converter_round_{mapping_round:03d}_{model_id}.log",
            )
            model_image_names[model_id] = _read_text_model_image_names(
                text_path / "images.txt"
            )
        if not model_image_names:
            raise RuntimeError(
                f"COLMAP incremental mapping produced no reconstruction "
                f"in round {mapping_round}"
            )
        return model_image_names

    def measure_temporal_coverage(
        registered_names: set[str],
    ) -> tuple[set[str], list[int]]:
        registered_indices = [
            index
            for index, frame in enumerate(frames)
            if frame.image_name in registered_names
        ]
        coverage_candidates: dict[int, list[int]] = {}
        for index, frame in enumerate(frames):
            if frame.image_name in registered_names:
                continue
            neighbors = sorted(
                (
                    registered_index
                    for registered_index in registered_indices
                    if abs(registered_index - index) <= coverage_radius
                ),
                key=lambda registered_index: (
                    abs(registered_index - index),
                    registered_index,
                ),
            )
            if neighbors:
                coverage_candidates[index] = neighbors

        covered_names = set(registered_names)
        max_neighbor_rank = max(
            (len(neighbors) for neighbors in coverage_candidates.values()),
            default=0,
        )
        for rank in range(max_neighbor_rank):
            coverage_pairs: list[tuple[str, str]] = []
            candidate_indices: list[int] = []
            for index, neighbors in coverage_candidates.items():
                if frames[index].image_name in covered_names or rank >= len(neighbors):
                    continue
                candidate_indices.append(index)
                coverage_pairs.append(
                    (
                        frames[index].image_name,
                        frames[neighbors[rank]].image_name,
                    )
                )
            ensure_pairs(coverage_pairs, "coverage")
            for index in candidate_indices:
                if any(
                    pair_cache[
                        _canonical_pair(
                            frames[index].image_name,
                            frames[neighbor].image_name,
                        )
                    ]["accepted"]
                    for neighbor in coverage_candidates[index][: rank + 1]
                ):
                    covered_names.add(frames[index].image_name)
        return covered_names, registered_indices

    existing_rounds = [
        int(match.group(1))
        for path in mapping_stages_root.glob("round_*")
        if (match := re.fullmatch(r"round_(\d+)", path.name))
    ]
    mapping_round = max(existing_rounds, default=-1) + 1
    covered_names: set[str] = set()
    registered_names: set[str] = set()
    coverage_fraction = 0.0
    expansion_stop_reason = "input_exhausted_before_targets_met"
    while True:
        mapping_output = mapping_stages_root / f"round_{mapping_round:03d}"
        stage_name = f"incremental_mapping_round_{mapping_round:03d}"
        selected_image_list = (
            output_root / "mapping_image_lists" / f"round_{mapping_round:03d}.txt"
        )
        mapping_action = partial(
            _run_selected_images,
            colmap_batch=colmap_batch,
            database_path=database_path,
            images_root=images_root,
            mapping_output=mapping_output,
            selected_image_list=selected_image_list,
            selected_names=selected_names,
            log_path=logs_root / f"{stage_name}.log",
        )

        mapping_models = run_stage(
            stage_name, mapping_action, capture_native_output=False
        )
        if not mapping_models:
            raise RuntimeError(
                f"COLMAP incremental mapping produced no reconstruction "
                f"in round {mapping_round}"
            )
        model_image_names = run_stage(
            f"inspect_mapping_round_{mapping_round:03d}",
            lambda mapping_models=mapping_models: inspect_mapping_models(
                mapping_models
            ),
        )
        registered_names = registered_image_names(model_image_names)
        unresolved_intervals = []
        component_additions: list[dict] = []
        if len(model_image_names) > 1:
            image_components: dict[str, int] = {}
            for model_id, image_names in model_image_names.items():
                image_components.update(
                    {image_name: int(model_id) for image_name in image_names}
                )
            registered_boundaries = [
                (index, image_components[frames[index].image_name])
                for index in range(len(frames))
                if frames[index].image_name in image_components
            ]
            component_intervals = [
                (left_index, right_index)
                for (left_index, left_component), (
                    right_index,
                    right_component,
                ) in zip(
                    registered_boundaries,
                    registered_boundaries[1:],
                    strict=False,
                )
                if left_component != right_component
            ]
            accepted_pairs_before = {
                pair for pair, judgment in pair_cache.items() if judgment["accepted"]
            }
            component_additions, component_unresolved = _bridge_intervals(
                component_intervals,
                frames,
                selected_indices,
                pair_cache,
                ensure_pairs,
                split_min_width,
                "component_bridge",
            )
            auxiliary_frames.extend(component_additions)
            unresolved_intervals.extend(component_unresolved)
            accepted_pairs_after = {
                pair for pair, judgment in pair_cache.items() if judgment["accepted"]
            }
            new_accepted_pairs = accepted_pairs_after - accepted_pairs_before
            if (
                component_intervals
                and not component_additions
                and not component_unresolved
            ):
                unresolved_intervals.extend(
                    {
                        "left": frames[left].image_name,
                        "right": frames[right].image_name,
                        "reason": "mapper_components_remain_disconnected",
                    }
                    for left, right in component_intervals
                )
            if component_additions or new_accepted_pairs:
                selected_names, selection_connectivity = refresh_selection_report()
                persist_progress()
                mapping_round += 1
                continue
        else:
            component_intervals = []

        selected_names, selection_connectivity = refresh_selection_report()
        covered_names, registered_indices = measure_temporal_coverage(registered_names)
        coverage_fraction = len(covered_names) / len(frames)
        connected_model = len(model_image_names) == 1 and bool(registered_names)
        report["connectivity"] = {
            **selection_connectivity,
            "model_component_count": len(model_image_names),
            "registered_images_connected": connected_model,
            "target_met": connected_model,
        }
        report["coverage"] = {
            "measured": True,
            "fraction": coverage_fraction,
            "covered_frames": len(covered_names),
            "target_fraction": COVERAGE_TARGET,
            "target_met": coverage_fraction >= COVERAGE_TARGET,
            "radius_frames": coverage_radius,
            "expansion_stop_reason": None,
            "uncovered_images": sorted(
                set(frame.image_name for frame in frames) - covered_names
            ),
        }
        persist_progress()

        if connected_model and coverage_fraction >= COVERAGE_TARGET:
            expansion_stop_reason = "coverage_and_connectivity_targets_met"
            break

        covered_indices = {
            index
            for index, frame in enumerate(frames)
            if frame.image_name in covered_names
        }
        coverage_additions = _coverage_expansion_indices(
            len(frames),
            selected_indices,
            covered_indices,
            coverage_radius,
            COVERAGE_TARGET,
        )
        if coverage_additions:
            anchors = registered_indices or sorted(selected_indices)
            expansion_pairs: list[tuple[str, str]] = []
            for index in coverage_additions:
                nearest_anchors = sorted(
                    anchors,
                    key=lambda anchor: (abs(anchor - index), anchor),
                )[:2]
                anchor_names = [frames[anchor].image_name for anchor in nearest_anchors]
                auxiliary_frames.append(
                    {
                        "index": index,
                        "image_name": frames[index].image_name,
                        "reason": "coverage_target_expansion",
                        "interval": anchor_names,
                    }
                )
                selected_indices.add(index)
                expansion_pairs.extend(
                    (frames[index].image_name, anchor_name)
                    for anchor_name in anchor_names
                )
            ensure_pairs(expansion_pairs, "coverage_expansion")
            selected_names, selection_connectivity = refresh_selection_report()
            persist_progress()
            mapping_round += 1
            continue

        if not connected_model:
            if not unresolved_intervals:
                unresolved_intervals = [
                    {
                        "reason": "mapper_components_remain_disconnected",
                        "component_count": len(model_image_names),
                    }
                ]
        if coverage_fraction < COVERAGE_TARGET:
            expansion_stop_reason = "no_unselected_frames_can_improve_coverage"
        else:
            expansion_stop_reason = "no_bridge_candidates_can_connect_models"
        report["frame_selection"]["unresolved_intervals"] = unresolved_intervals
        persist_progress()
        break
    return MappingOutcome(
        mapping_models=mapping_models,
        mapping_round=mapping_round,
        selected_names=selected_names,
        selection_connectivity=selection_connectivity,
        covered_names=covered_names,
        registered_names=registered_names,
        expansion_stop_reason=expansion_stop_reason,
    )
