from __future__ import annotations

from typing import Callable, Sequence

from staged_sfm.config import COVERAGE_TARGET
from staged_sfm.inputs import InputFrame

__all__ = [
    "_bridge_intervals",
    "_canonical_pair",
    "_connected_components",
    "_coverage_expansion_indices",
    "_fill_minimum_frames",
    "_uniform_seed_indices",
]


def _connected_components(
    image_names: Sequence[str],
    pair_judgments: Sequence[dict],
    min_inliers: int = 30,
) -> dict:
    adjacency = {name: set() for name in image_names}
    for pair in pair_judgments:
        if pair["accepted"]:
            first = pair["image1"]
            second = pair["image2"]
            adjacency[first].add(second)
            adjacency[second].add(first)

    visited: set[str] = set()
    component_sizes: list[int] = []
    for image_name in image_names:
        if image_name in visited:
            continue
        pending = [image_name]
        visited.add(image_name)
        component_size = 0
        while pending:
            current = pending.pop()
            component_size += 1
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
        component_sizes.append(component_size)

    return {
        "connected": len(component_sizes) <= 1,
        "component_count": len(component_sizes),
        "component_sizes": sorted(component_sizes, reverse=True),
        "pair_acceptance_threshold_inliers": min_inliers,
    }


def _uniform_seed_indices(frame_count: int, seed_count: int) -> list[int]:
    if frame_count < 2:
        raise ValueError("At least two input frames are required")
    if seed_count < 2 or seed_count > frame_count:
        raise ValueError(
            f"Initial seed count must be between 2 and {frame_count}: {seed_count}"
        )
    return [
        index * (frame_count - 1) // (seed_count - 1) for index in range(seed_count)
    ]


def _fill_minimum_frames(
    selected_indices: Sequence[int], frame_count: int, minimum: int
) -> list[tuple[int, int, int]]:
    selected = set(selected_indices)
    if minimum < 2:
        raise ValueError(f"Minimum selected frames must be at least 2: {minimum}")
    if minimum > frame_count:
        raise ValueError(
            f"Minimum selected frames cannot exceed input count {frame_count}: {minimum}"
        )
    additions: list[tuple[int, int, int]] = []
    while len(selected) < minimum:
        ordered = sorted(selected)
        gaps = [
            (right - left, left, right)
            for left, right in zip(ordered, ordered[1:], strict=False)
            if right - left > 1
        ]
        if not gaps:
            break
        _, left, right = max(gaps, key=lambda gap: (gap[0], -gap[1]))
        midpoint = (left + right) // 2
        selected.add(midpoint)
        additions.append((midpoint, left, right))
    return additions


def _canonical_pair(first: str, second: str) -> tuple[str, str]:
    if first.casefold() <= second.casefold():
        return first, second
    return second, first


def _bridge_intervals(
    intervals: Sequence[tuple[int, int]],
    frames: Sequence[InputFrame],
    selected_indices: set[int],
    pair_cache: dict[tuple[str, str], dict],
    ensure_pairs: Callable[[Sequence[tuple[str, str]], str], None],
    split_min_width: int,
    purpose: str,
) -> tuple[list[dict], list[dict]]:
    additions: list[dict] = []
    unresolved: list[dict] = []
    pending = list(dict.fromkeys(intervals))
    while pending:
        image_pairs = [
            (frames[left].image_name, frames[right].image_name)
            for left, right in pending
        ]
        ensure_pairs(image_pairs, purpose)
        next_intervals: list[tuple[int, int]] = []
        for left, right in pending:
            pair_key = _canonical_pair(
                frames[left].image_name, frames[right].image_name
            )
            if pair_cache[pair_key]["accepted"]:
                continue

            width = right - left
            if width > split_min_width:
                midpoint = (left + right) // 2
                if midpoint not in selected_indices:
                    selected_indices.add(midpoint)
                    additions.append(
                        {
                            "index": midpoint,
                            "image_name": frames[midpoint].image_name,
                            "reason": "failed_interval_midpoint",
                            "interval": [
                                frames[left].image_name,
                                frames[right].image_name,
                            ],
                        }
                    )
                next_intervals.extend(((left, midpoint), (midpoint, right)))
                continue

            available = [
                index
                for index in range(left + 1, right)
                if index not in selected_indices
            ]
            for index in available:
                selected_indices.add(index)
                additions.append(
                    {
                        "index": index,
                        "image_name": frames[index].image_name,
                        "reason": "terminal_interval_density",
                        "interval": [
                            frames[left].image_name,
                            frames[right].image_name,
                        ],
                    }
                )
            chain = [
                left,
                *sorted(
                    index
                    for index in range(left + 1, right)
                    if index in selected_indices
                ),
                right,
            ]
            if len(chain) == 2:
                unresolved.append(
                    {
                        "left": frames[left].image_name,
                        "right": frames[right].image_name,
                        "reason": "minimum_interval_width_reached",
                    }
                )
                continue
            next_intervals.extend(zip(chain, chain[1:], strict=False))
        pending = list(dict.fromkeys(next_intervals))
    return additions, unresolved


def _coverage_expansion_indices(
    frame_count: int,
    selected_indices: set[int],
    covered_indices: set[int],
    coverage_radius: int,
    target_fraction: float = COVERAGE_TARGET,
) -> list[int]:
    if frame_count < 1:
        raise ValueError(f"Frame count must be positive: {frame_count}")
    if coverage_radius < 0:
        raise ValueError(f"Coverage radius must be non-negative: {coverage_radius}")
    if not 0.0 <= target_fraction <= 1.0:
        raise ValueError(f"Coverage target must be between 0 and 1: {target_fraction}")

    projected_coverage = {
        index for index in covered_indices if 0 <= index < frame_count
    }
    selected = set(selected_indices)
    target_count = int(frame_count * target_fraction)
    if target_count < frame_count * target_fraction:
        target_count += 1

    additions: list[int] = []
    while len(projected_coverage) < target_count:
        best_index: int | None = None
        best_gain = 0
        for candidate in range(frame_count):
            if candidate in selected:
                continue
            left = max(0, candidate - coverage_radius)
            right = min(frame_count, candidate + coverage_radius + 1)
            gain = sum(index not in projected_coverage for index in range(left, right))
            if gain > best_gain:
                best_index = candidate
                best_gain = gain
        if best_index is None:
            break
        selected.add(best_index)
        additions.append(best_index)
        projected_coverage.update(
            range(
                max(0, best_index - coverage_radius),
                min(frame_count, best_index + coverage_radius + 1),
            )
        )
    return additions
