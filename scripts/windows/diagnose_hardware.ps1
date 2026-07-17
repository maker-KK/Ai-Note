[CmdletBinding()]
param(
    [string]$WhisperRoot = "$env:LOCALAPPDATA\AiNote\whisper.cpp",
    [string]$ModelDir = "$env:LOCALAPPDATA\AiNote\models"
)

$ErrorActionPreference = "Stop"
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 `
    Name, NumberOfCores, NumberOfLogicalProcessors
$gpus = @(Get-CimInstance Win32_VideoController | Select-Object `
    Name, DriverVersion, AdapterRAM)
$memory = Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1 BatteryStatus

$paths = [ordered]@{
    cpu_cli = Join-Path $WhisperRoot "build-cpu\bin\Release\whisper-cli.exe"
    cpu_server = Join-Path $WhisperRoot "build-cpu\bin\Release\whisper-server.exe"
    vulkan_cli = Join-Path $WhisperRoot "build-vulkan\bin\Release\whisper-cli.exe"
    vulkan_server = Join-Path $WhisperRoot "build-vulkan\bin\Release\whisper-server.exe"
    balanced_model = Join-Path $ModelDir "ggml-large-v3-turbo-q5_0.bin"
    quality_model = Join-Path $ModelDir "ggml-large-v3.bin"
    vad_model = Join-Path $ModelDir "ggml-silero-v6.2.0.bin"
}
$fileInfo = [ordered]@{}
foreach ($entry in $paths.GetEnumerator()) {
    if (Test-Path -LiteralPath $entry.Value) {
        $item = Get-Item -LiteralPath $entry.Value
        $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $entry.Value
        $fileInfo[$entry.Key] = [ordered]@{
            exists = $true
            bytes = [int64]$item.Length
            sha256 = $hash.Hash.ToLowerInvariant()
        }
    } else {
        $fileInfo[$entry.Key] = [ordered]@{ exists = $false }
    }
}

$commit = $null
if ((Test-Path (Join-Path $WhisperRoot ".git")) -and
    (Get-Command git -ErrorAction SilentlyContinue)) {
    $commit = (& git -C $WhisperRoot rev-parse HEAD 2>$null).Trim()
}
$vulkanInfo = Get-Command vulkaninfo -ErrorAction SilentlyContinue
$vulkanSmoke = [ordered]@{
    available = [bool]$vulkanInfo
    succeeded = $null
    exit_code = $null
}
if ($vulkanInfo) {
    & $vulkanInfo.Source --summary *> $null
    $vulkanSmoke.succeeded = $LASTEXITCODE -eq 0
    $vulkanSmoke.exit_code = $LASTEXITCODE
}

[pscustomobject]@{
    windows = [System.Environment]::OSVersion.VersionString
    architecture = $env:PROCESSOR_ARCHITECTURE
    cpu = $cpu
    gpus = $gpus
    total_memory_bytes = [int64]$memory.TotalPhysicalMemory
    battery_status = if ($battery) { $battery.BatteryStatus } else { $null }
    vulkan_sdk = [bool]$env:VULKAN_SDK
    vulkan_smoke = $vulkanSmoke
    whisper_commit = $commit
    files = $fileInfo
} | ConvertTo-Json -Depth 6
