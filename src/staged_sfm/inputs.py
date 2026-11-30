from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Sequence

__all__ = ["InputFrame", "_stage_masks", "discover_inputs"]


@dataclass(frozen=True)
class InputFrame:
    image_path: Path
    mask_path: Path
    image_name: str
    mask_name: str


def discover_inputs(images_root: Path, masks_root: Path) -> list[InputFrame]:
    images_root = images_root.resolve()
    masks_root = masks_root.resolve()
    if not images_root.is_dir():
        raise ValueError(f"Image directory does not exist: {images_root}")
    if not masks_root.is_dir():
        raise ValueError(f"Mask directory does not exist: {masks_root}")

    image_paths = sorted(
        (
            path
            for path in images_root.rglob("*")
            if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg"}
        ),
        key=lambda path: path.relative_to(images_root).as_posix().casefold(),
    )
    if not image_paths:
        raise ValueError(f"No JPEG images found under: {images_root}")

    mask_by_stem: dict[str, Path] = {}
    for mask_path in masks_root.rglob("*"):
        if not mask_path.is_file() or mask_path.suffix.casefold() != ".png":
            continue
        key = mask_path.relative_to(masks_root).with_suffix("").as_posix().casefold()
        if key in mask_by_stem:
            raise ValueError(f"Multiple masks match the same frame stem: {key}")
        mask_by_stem[key] = mask_path

    frames: list[InputFrame] = []
    image_stems: set[str] = set()
    for image_path in image_paths:
        relative_image = image_path.relative_to(images_root)
        key = relative_image.with_suffix("").as_posix().casefold()
        image_stems.add(key)
        mask_path = mask_by_stem.get(key)
        if mask_path is None:
            raise ValueError(
                f"No PNG mask found for image: {relative_image.as_posix()}"
            )
        frames.append(
            InputFrame(
                image_path=image_path,
                mask_path=mask_path,
                image_name=relative_image.as_posix(),
                mask_name=mask_path.relative_to(masks_root).as_posix(),
            )
        )

    extra_masks = sorted(set(mask_by_stem) - image_stems)
    if extra_masks:
        raise ValueError(
            f"Masks without matching JPEG images: {', '.join(extra_masks[:5])}"
        )
    return frames


def _stage_masks(frames: Sequence[InputFrame], output_root: Path) -> list[dict]:
    staged_root = output_root / "masks"
    manifest: list[dict] = []
    for frame in frames:
        relative_colmap_mask = PurePosixPath(frame.image_name + ".png")
        destination = staged_root.joinpath(*relative_colmap_mask.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(frame.mask_path, destination)
        manifest.append(
            {
                "image": frame.image_name,
                "mask": frame.mask_name,
                "colmap_mask": relative_colmap_mask.as_posix(),
                "image_bytes": frame.image_path.stat().st_size,
                "mask_bytes": frame.mask_path.stat().st_size,
            }
        )
    return manifest
