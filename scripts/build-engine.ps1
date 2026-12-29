param(
    [switch]$IncludeML,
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
        $PyArgs += @("--collect-binaries", "onnxruntime", "--hidden-import", "onnxruntime", "--hidden-import", "numpy")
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
