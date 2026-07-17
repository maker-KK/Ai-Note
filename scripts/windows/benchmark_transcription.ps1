[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$File,
    [string]$Glossary = "",
    [ValidateRange(1, 5)]
    [int]$Runs = 2,
    [string]$Language = "ko"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Virtual environment missing: $Python" }
if (-not (Test-Path $File)) { throw "Audio file missing: $File" }

Push-Location $ProjectRoot
try {
    & $Python -m scripts.benchmark_transcription `
        --file $File --glossary $Glossary --runs $Runs --language $Language
    if ($LASTEXITCODE -ne 0) { throw "Transcription benchmark failed." }
} finally {
    Pop-Location
}
