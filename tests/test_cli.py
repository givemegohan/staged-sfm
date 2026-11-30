import unittest

from staged_sfm.cli import _build_parser


class CliParserTests(unittest.TestCase):
    def test_adaptive_frame_count_parameters_have_expected_defaults(self):
        args = _build_parser().parse_args(
            ["run", "--images", "images", "--masks", "masks", "--output", "output"]
        )

        self.assertEqual(args.initial_seed_count, 8)
        self.assertEqual(args.min_selected_frames, 16)
        self.assertEqual(args.camera_model, "EQUIRECTANGULAR")

    def test_adaptive_frame_count_parameters_can_be_overridden(self):
        args = _build_parser().parse_args(
            [
                "run",
                "--images",
                "images",
                "--masks",
                "masks",
                "--output",
                "output",
                "--initial-seed-count",
                "12",
                "--min-selected-frames",
                "24",
                "--camera-model",
                "PINHOLE",
            ]
        )

        self.assertEqual(args.initial_seed_count, 12)
        self.assertEqual(args.min_selected_frames, 24)
        self.assertEqual(args.camera_model, "PINHOLE")
