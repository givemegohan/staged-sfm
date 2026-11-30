from __future__ import annotations

import os
from pathlib import Path

COVERAGE_TARGET = 0.95
DEFAULT_CAMERA_MODEL = "EQUIRECTANGULAR"
MAX_IMAGE_ID = 2_147_483_647
DEFAULT_COLMAP_BATCH = Path(
    os.environ.get(
        "COLMAP_BATCH",
        "COLMAP.bat",
    )
)
