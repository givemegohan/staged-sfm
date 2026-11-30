$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$ruff = Join-Path $repoRoot ".venv\Scripts\ruff.exe"
$pyright = Join-Path $repoRoot ".venv\Scripts\pyright.exe"

foreach ($tool in @($python, $ruff, $pyright)) {
    if (-not (Test-Path $tool -PathType Leaf)) {
        throw "Required quality tool is missing: $tool. Install the project with .venv\Scripts\python.exe -m pip install -e `".[dev]`"."
    }
}

Push-Location $repoRoot
try {
    & $ruff check src tests
    if ($LASTEXITCODE -ne 0) { throw "Ruff lint failed with exit code $LASTEXITCODE" }

    & $ruff format --check src tests
    if ($LASTEXITCODE -ne 0) { throw "Ruff format check failed with exit code $LASTEXITCODE" }

    & $pyright
    if ($LASTEXITCODE -ne 0) { throw "Pyright failed with exit code $LASTEXITCODE" }

    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
