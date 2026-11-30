# staged-sfm

Adaptive sparse structure-from-motion for masked image sequences. The camera
model is selected per run; EQUIRECTANGULAR is the default.

## Motivation

Object-focused 3D capture can prioritize dense detail in a small area, while
reconstructing an entire space depends more on broad coverage and connectivity
across the environment. Very sparse image sequences can fragment into
disconnected reconstructions in conventional COLMAP workflows, so a common
workaround is to register a dense sequence first and thin it afterward.
Exhaustive matching considers up to N(N-1)/2 image pairs, making its matching
workload grow quadratically with the number of images. staged-sfm was created
to adaptively schedule pair tests and assemble a sparse sequence that can
still connect the space and meet coverage goals.

## Pipeline

The tool extracts SIFT features for all input images once, using the
CUDA-enabled COLMAP CLI. It then tests only the image pairs selected by the
bridge scheduler through COLMAP's pair-list matcher, also on the requested
GPU. Failed intervals are recursively bisected. The scheduler always reaches
the requested minimum candidate count, then iteratively adds frames where
needed to connect mapper components and reach at least 95% temporal coverage.
There is no fixed auxiliary-frame cap; expansion stops when both targets are
met or no unselected frame can make further progress, and unmet targets remain
explicit in the report.

All reconstruction stages use one CUDA-enabled COLMAP CLI; PyCOLMAP is not a
runtime dependency. Feature extraction and scheduled pair matching explicitly
use the requested CUDA device. Each mapper pass receives only the selected
candidate names through `Mapper.image_list_path`; mapper and final bundle
adjustment explicitly use CPU. The CLI version and CUDA build are checked,
and the program fails rather than silently switching required GPU stages to
CPU. GPU telemetry is recorded as whole-device usage and may include other
processes.

## Environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

Set `COLMAP_BATCH` to the CUDA-enabled `COLMAP.bat` path, or pass it with
`--colmap-batch`. If neither is set, the CLI expects `COLMAP.bat` in the
current working directory. The CLI must include the commands used by the
pipeline (`feature_extractor`, `matches_importer`, `mapper`, `bundle_adjuster`,
`model_converter`, and `model_analyzer`); `nvidia-smi` must be available on
`PATH`.

## Run

```powershell
.\.venv\Scripts\staged-sfm.exe run `
  --images .\data\images `
  --masks .\data\masks `
  --output .\runs\adaptive-example `
  --camera-model EQUIRECTANGULAR `
  --initial-seed-count 8 `
  --min-selected-frames 16 `
  --colmap-batch C:\path\to\COLMAP.bat `
  --gpu-index 0
```

`--initial-seed-count` defaults to 8 and must be between 2 and the input frame
count. Seeds include the first and last frames and are spaced uniformly.
`--camera-model` passes a COLMAP camera model identifier to feature extraction.
The default is `EQUIRECTANGULAR`; use a model supported by the installed COLMAP
build. A single model is shared across all images in a run.
`--min-selected-frames` defaults to 16. It is a floor on selected candidates,
not a guarantee that every candidate will register; both counts are reported
separately. Additional candidates are selected adaptively without a fixed
total-frame budget until the connectivity and coverage targets are met or the
input is exhausted.

Other tunable parameters are `--split-min-width` (4 frame-index steps),
`--match-min-inliers` (30), and `--coverage-radius` (4 temporal indices).
After each mapping pass, coverage is measured by matching each unregistered
frame to nearby registered frames within that radius. Uncovered regions trigger
additional candidate selection, pair matching, and mapping passes; coverage
matches are cached and reused.

The output directory must not already exist. Each run stores the COLMAP
feature/match database, copied masks, explicit pair-batch text files, a cached
pair-judgment JSON/CSV, stage timing CSV, GPU samples, input manifest, logs,
`report.json`, a text summary, selected-image lists and mapping-stage models,
text model exports, and COLMAP-compatible sparse model files under `sparse\`.
Staged masks are stored under the exact directory name `masks\`, which is also
the folder name expected by LichtFeld Studio.

To continue an interrupted or failed run, repeat the same command with
`--resume`; the input paths, software versions, GPU, and all parameters must
match the saved report. The feature extractor resumes against the existing
COLMAP database, and cached pair judgments are reused. Completed runs cannot be
resumed; choose a new output directory for a fresh run.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Code quality checks

Install the development tools into the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Run the local quality gate before submitting changes. It checks Ruff linting
and formatting, Pyright type diagnostics, and the unit tests:

```powershell
.\scripts\check_quality.ps1
```

The same checks run in GitHub Actions for Python 3.13 and 3.14.

## License

This project's code is licensed under the MIT License; see [LICENSE](./LICENSE).
COLMAP and other external tools are not included and remain subject to their
respective licenses.
