import tempfile
import unittest
from pathlib import Path

from staged_sfm.colmap import (
    _colmap_command_line,
    _image_pair_id,
    _read_text_model_metrics,
)


class ColmapModelTests(unittest.TestCase):
    def test_image_pair_id_matches_colmap_database_encoding(self) -> None:
        self.assertEqual(_image_pair_id(1, 2), 2_147_483_649)
        self.assertEqual(_image_pair_id(2, 1), 2_147_483_649)
        self.assertEqual(_image_pair_id(12, 127), 25_769_803_891)

    def test_image_pair_id_rejects_invalid_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "different image IDs"):
            _image_pair_id(3, 3)
        with self.assertRaisesRegex(ValueError, "below MAX_IMAGE_ID"):
            _image_pair_id(1, 2_147_483_647)

    def test_reads_registered_names_and_sparse_model_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory)
            (model_path / "images.txt").write_text(
                "# image records\n"
                "# points follow each image record\n"
                "1 1 0 0 0 0 0 0 1 folder/frame one.jpg\n"
                "0 0 -1\n"
                "2 1 0 0 0 0 0 0 1 frame_two.jpg\n"
                "\n",
                encoding="utf-8",
            )
            (model_path / "points3D.txt").write_text(
                "# point records\n"
                "1 0 0 0 255 255 255 0.1 1 0 2 0\n"
                "2 0 0 0 0 0 0 0.3 2 1\n",
                encoding="utf-8",
            )

            metrics = _read_text_model_metrics(model_path)

        self.assertEqual(
            metrics["registered_image_names"],
            ["folder/frame one.jpg", "frame_two.jpg"],
        )
        self.assertEqual(metrics["registered_images"], 2)
        self.assertEqual(metrics["points"], 2)
        self.assertEqual(metrics["observations"], 3)
        self.assertEqual(metrics["mean_track_length"], 1.5)
        self.assertAlmostEqual(metrics["mean_reprojection_error_px"], 0.2)


class GpuCommandTests(unittest.TestCase):
    def test_colmap_batch_command_preserves_quoted_paths_and_gpu_flags(self) -> None:
        command = _colmap_command_line(
            Path(r"C:\Program Files\COLMAP\COLMAP.bat"),
            "feature_extractor",
            (
                "--database_path",
                r"C:\output folder\database.db",
                "--FeatureExtraction.use_gpu",
                "1",
                "--FeatureExtraction.gpu_index",
                "0",
            ),
        )

        self.assertIn('"C:\\Program Files\\COLMAP\\COLMAP.bat"', command)
        self.assertIn('"C:\\output folder\\database.db"', command)
        self.assertIn("--FeatureExtraction.use_gpu 1", command)
        self.assertIn("--FeatureExtraction.gpu_index 0", command)
