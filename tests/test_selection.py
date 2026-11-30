import unittest
from pathlib import Path
from typing import Sequence

from staged_sfm.inputs import InputFrame
from staged_sfm.selection import (
    _bridge_intervals,
    _canonical_pair,
    _connected_components,
    _coverage_expansion_indices,
    _fill_minimum_frames,
    _uniform_seed_indices,
)


class ConnectivityTests(unittest.TestCase):
    def test_reports_disconnected_pair_graph(self) -> None:
        result = _connected_components(
            ["a.jpg", "b.jpg", "c.jpg"],
            [
                {"image1": "a.jpg", "image2": "b.jpg", "accepted": True},
                {"image1": "a.jpg", "image2": "c.jpg", "accepted": False},
                {"image1": "b.jpg", "image2": "c.jpg", "accepted": False},
            ],
        )

        self.assertFalse(result["connected"])
        self.assertEqual(result["component_sizes"], [2, 1])


class FrameSelectionTests(unittest.TestCase):
    def test_uniform_seeds_include_endpoints_and_requested_count(self) -> None:
        self.assertEqual(
            _uniform_seed_indices(128, 8),
            [0, 18, 36, 54, 72, 90, 108, 127],
        )

    def test_minimum_floor_splits_largest_gaps_deterministically(self) -> None:
        seeds = _uniform_seed_indices(128, 8)
        additions = _fill_minimum_frames(seeds, 128, 16)

        self.assertEqual(
            [index for index, _, _ in additions],
            [117, 9, 27, 45, 63, 81, 99, 122],
        )
        self.assertEqual(len(set(seeds) | {index for index, _, _ in additions}), 16)

    def test_frame_counts_cannot_exceed_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "Initial seed count"):
            _uniform_seed_indices(8, 9)
        with self.assertRaisesRegex(ValueError, "cannot exceed input count"):
            _fill_minimum_frames([0, 7], 8, 9)

    def test_failed_interval_is_bisected_until_both_halves_connect(self) -> None:
        frames = [
            InputFrame(
                image_path=Path(f"frame_{index:03}.jpg"),
                mask_path=Path(f"frame_{index:03}.png"),
                image_name=f"frame_{index:03}.jpg",
                mask_name=f"frame_{index:03}.png",
            )
            for index in range(9)
        ]
        accepted = {
            _canonical_pair("frame_000.jpg", "frame_008.jpg"): False,
            _canonical_pair("frame_000.jpg", "frame_004.jpg"): True,
            _canonical_pair("frame_004.jpg", "frame_008.jpg"): True,
        }
        cache: dict[tuple[str, str], dict] = {}

        def judge_pairs(pairs: Sequence[tuple[str, str]], purpose: str) -> None:
            for first, second in pairs:
                key = _canonical_pair(first, second)
                cache.setdefault(
                    key,
                    {
                        "accepted": accepted[key],
                        "purposes": [purpose],
                    },
                )

        selected = {0, 8}
        additions, unresolved = _bridge_intervals(
            [(0, 8)],
            frames,
            selected,
            cache,
            judge_pairs,
            split_min_width=4,
            purpose="bridge",
        )

        self.assertEqual([item["index"] for item in additions], [4])
        self.assertEqual(selected, {0, 4, 8})
        self.assertEqual(unresolved, [])

    def test_failed_terminal_interval_uses_available_frames_without_a_cap(self) -> None:
        frames = [
            InputFrame(
                image_path=Path(f"frame_{index:03}.jpg"),
                mask_path=Path(f"frame_{index:03}.png"),
                image_name=f"frame_{index:03}.jpg",
                mask_name=f"frame_{index:03}.png",
            )
            for index in range(5)
        ]
        accepted = {
            _canonical_pair("frame_000.jpg", "frame_004.jpg"): False,
            _canonical_pair("frame_000.jpg", "frame_001.jpg"): True,
            _canonical_pair("frame_001.jpg", "frame_002.jpg"): True,
            _canonical_pair("frame_002.jpg", "frame_003.jpg"): True,
            _canonical_pair("frame_003.jpg", "frame_004.jpg"): True,
        }
        cache: dict[tuple[str, str], dict] = {}

        def judge_pairs(pairs: Sequence[tuple[str, str]], purpose: str) -> None:
            for first, second in pairs:
                key = _canonical_pair(first, second)
                cache.setdefault(
                    key, {"accepted": accepted[key], "purposes": [purpose]}
                )

        selected = {0, 4}
        additions, unresolved = _bridge_intervals(
            [(0, 4)],
            frames,
            selected,
            cache,
            judge_pairs,
            split_min_width=4,
            purpose="bridge",
        )

        self.assertEqual([item["index"] for item in additions], [1, 2, 3])
        self.assertEqual(selected, {0, 1, 2, 3, 4})
        self.assertEqual(unresolved, [])


class CoverageExpansionTests(unittest.TestCase):
    def test_selects_frames_until_projected_coverage_reaches_target(self) -> None:
        selected = {0, 19}
        covered = {0, 19}
        radius = 2
        additions = _coverage_expansion_indices(
            frame_count=20,
            selected_indices=selected,
            covered_indices=covered,
            coverage_radius=radius,
            target_fraction=0.95,
        )

        projected = set(covered)
        for index in additions:
            projected.update(range(max(0, index - radius), min(20, index + radius + 1)))

        self.assertGreaterEqual(len(projected), 19)
        self.assertTrue(set(additions).isdisjoint(selected))

    def test_returns_no_additions_when_coverage_target_is_already_met(self) -> None:
        self.assertEqual(
            _coverage_expansion_indices(
                frame_count=10,
                selected_indices={0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
                covered_indices=set(range(10)),
                coverage_radius=4,
            ),
            [],
        )
