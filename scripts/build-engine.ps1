param(
    [switch]$IncludeML,
    [switch]$IncludeResearchModel,
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $BinDir = Join-Path $RepoRoot "apps\desktop\src-tauri\binaries"
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

    $PyArgs = @(
        "-m", "PyInstaller", "--noconfirm", "--onefile", "--console",
        "--paths", ".",
        "--name", "porgan-engine-x86_64-pc-windows-msvc",
        "--add-data", "assets;assets",
        "--distpath", $BinDir,
        "--exclude-module", "torch",
        "--exclude-module", "torchvision",
        "--exclude-module", "torchaudio",
        "--exclude-module", "torch_directml",
        "--exclude-module", "scipy",
        "--exclude-module", "librosa",
        "--exclude-module", "sklearn",
        "--exclude-module", "safetensors",
        "--exclude-module", "mir_eval",
        "--exclude-module", "dgl"
    )
    if ($IncludeML) {
        Write-Host "[1/2] Building Python sidecar (porgan-engine WITH numpy + onnxruntime CPU)..."
        $PyArgs += @(
            "--collect-binaries", "onnxruntime",
            "--collect-submodules", "onnxruntime",
            "--hidden-import", "onnxruntime",
            "--hidden-import", "numpy",
            "--exclude-module", "matplotlib",
            "--exclude-module", "pandas",
            "--exclude-module", "PIL",
            "--exclude-module", "pytest"
        )
        if ($IncludeResearchModel) {
            $ModelDir = Join-Path $RepoRoot "artifacts\models\porgan_structure_ml\research\v0.4.0"
            if (-not (Test-Path (Join-Path $ModelDir "model.onnx")) -or -not (Test-Path (Join-Path $ModelDir "model_manifest.json"))) {
                throw "Missing v0.4.0 research model files in $ModelDir"
            }
            Write-Host "      Bundling research ONNX model v0.4.0 into sidecar..."
            $PyArgs += @("--add-data", "artifacts\models\porgan_structure_ml\research\v0.4.0;artifacts\models\porgan_structure_ml\research\v0.4.0")
        }
    } else {
        Write-Host "[1/2] Building Python sidecar (porgan-engine stdlib-only A0 baseline)..."
        $PyArgs += @("--exclude-module", "numpy", "--exclude-module", "onnxruntime")
    }
    $PyArgs += "engine\cli.py"

    & $PythonExe @PyArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[2/2] Smoke-testing porgan-engine..."
    & (Join-Path $BinDir "porgan-engine-x86_64-pc-windows-msvc.exe") default-paths
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}
