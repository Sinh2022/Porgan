param(
    [switch]$IncludeML,
    [switch]$IncludeResearchModel,
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$EngineArgs = @{ PythonExe = $PythonExe }
if ($IncludeML) { $EngineArgs.IncludeML = $true }
if ($IncludeResearchModel) { $EngineArgs.IncludeResearchModel = $true }
& (Join-Path $PSScriptRoot "build-engine.ps1") @EngineArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path $CargoBin) {
    $env:Path = "$CargoBin;$env:Path"
}

$DesktopDir = Join-Path $RepoRoot "apps\desktop"
Push-Location $DesktopDir
try {
    Write-Host "[1/2] Building WinUI 3 Fluent frontend..."
    npm.cmd run build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[2/2] Building Tauri 2.0 release & NSIS installer..."
    $Vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if (Test-Path $Vcvars) {
        cmd /c "call `"$Vcvars`" && npx.cmd tauri build"
    } else {
        npx.cmd tauri build
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}
