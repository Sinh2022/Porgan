param(
    [switch]$IncludeML,
    [switch]$IncludeResearchModel,
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
$StageDir = $null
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
        Write-Host "[1/2] Building Python sidecar (porgan-engine WITH numpy + onnxruntime CPU + vault crypto)..."
        $PyArgs += @(
            "--collect-binaries", "onnxruntime",
            "--collect-submodules", "onnxruntime",
            "--collect-binaries", "cryptography",
            "--collect-submodules", "cryptography",
            "--hidden-import", "onnxruntime",
            "--hidden-import", "numpy",
            "--hidden-import", "cryptography",
            "--hidden-import", "qrcode",
            "--exclude-module", "matplotlib",
            "--exclude-module", "pandas",
            "--exclude-module", "PIL",
            "--exclude-module", "pytest"
        )
        $BeatThisOnnx = Join-Path $RepoRoot "artifacts\models\beat_this\beat_this_small0.onnx"
        if (-not (Test-Path $BeatThisOnnx)) {
            throw "Missing Beat This! ONNX model: $BeatThisOnnx"
        }
        $PyArgs += @("--add-data", "$BeatThisOnnx;artifacts\models\beat_this")
        if ($IncludeResearchModel) {
            $ModelDir = Join-Path $RepoRoot "artifacts\models\porgan_structure_ml\research\v0.5.0"
            if (-not (Test-Path (Join-Path $ModelDir "model.onnx.enc")) -or -not (Test-Path (Join-Path $ModelDir "model_manifest.json"))) {
                throw "Missing encrypted v0.5.0 research model files (model.onnx.enc) in $ModelDir"
            }
            $StageDir = Join-Path $env:TEMP ("porgan_stage_v050_" + [guid]::NewGuid().ToString("N"))
            New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
            Get-ChildItem -Path $ModelDir -File | Where-Object { $_.Name -ne "model.onnx" } | ForEach-Object {
                Copy-Item -Path $_.FullName -Destination (Join-Path $StageDir $_.Name) -Force
            }
            Write-Host "      Bundling Beat This! small0 + ENCRYPTED research ONNX model (model.onnx.enc ONLY) v0.5.0 into sidecar..."
            $PyArgs += @("--add-data", "$StageDir;artifacts\models\porgan_structure_ml\research\v0.5.0")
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
    if ($StageDir -and (Test-Path $StageDir)) {
        Remove-Item -Recurse -Force $StageDir -ErrorAction SilentlyContinue
    }
    Pop-Location
}
