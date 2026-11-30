import tempfile
import unittest
from pathlib import Path

from staged_sfm.inputs import _stage_masks, discover_inputs


class InputDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.images = self.root / "images"
        self.masks = self.root / "masks"
        self.images.mkdir()
        self.masks.mkdir()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_mask_is_staged_using_colmap_image_name_suffix(self) -> None:
        image_path = self.images / "nested" / "frame_00128.jpg"
        mask_path = self.masks / "nested" / "frame_00128.png"
        image_path.parent.mkdir()
        mask_path.parent.mkdir()
        image_path.write_bytes(b"jpeg")
        mask_path.write_bytes(b"mask")

        frames = discover_inputs(self.images, self.masks)
        output = self.root / "output"
        manifest = _stage_masks(frames, output)

        staged_mask = output / "masks" / "nested" / "frame_00128.jpg.png"
        self.assertEqual(staged_mask.read_bytes(), b"mask")
        self.assertEqual(manifest[0]["colmap_mask"], "nested/frame_00128.jpg.png")

    def test_missing_mask_is_reported(self) -> None:
        (self.images / "frame_00128.jpg").write_bytes(b"jpeg")

        with self.assertRaisesRegex(ValueError, "No PNG mask"):
            discover_inputs(self.images, self.masks)

    def test_extra_mask_is_reported(self) -> None:
        (self.images / "frame_00128.jpg").write_bytes(b"jpeg")
        (self.masks / "frame_00128.png").write_bytes(b"mask")
        (self.masks / "unmatched.png").write_bytes(b"mask")

        with self.assertRaisesRegex(ValueError, "without matching JPEG"):
            discover_inputs(self.images, self.masks)
