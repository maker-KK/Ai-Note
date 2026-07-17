[CmdletBinding()]
param(
    [string]$WhisperRoot = "$env:LOCALAPPDATA\AiNote\whisper.cpp",
    [string]$WhisperCommit = "fc674574ca27cac59a15e5b22a09b9d9ad62aafe",
    [string]$CmakeGenerator = "",
    [string]$SmokeWav = "",
    [string]$SmokeModel = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PatchPath = Join-Path $ProjectRoot "third_party\whisper.cpp\patches\ai-note-persistent-server.patch"
$LockPath = Join-Path $ProjectRoot "third_party\whisper.cpp\source-lock.json"
$LogDir = Join-Path $ProjectRoot "logs\whisper-build"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$SourceLock = Get-Content -LiteralPath $LockPath -Raw | ConvertFrom-Json
if ($SourceLock.commit -ne $WhisperCommit) {
    throw "WhisperCommit does not match source-lock.json. Update the lock explicitly first."
}
$PatchHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $PatchPath).Hash
if ($PatchHash -ne $SourceLock.patch_sha256) {
    throw "whisper.cpp patch SHA-256 does not match source-lock.json."
}

foreach ($command in @("git", "cmake")) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
        throw "$command is required and was not found on PATH."
    }
}

function Resolve-CmakeGenerator([string]$BuildDirectory) {
    if ($CmakeGenerator) { return $CmakeGenerator }
    $cache = Join-Path $BuildDirectory "CMakeCache.txt"
    if (Test-Path $cache) {
        $line = Get-Content $cache | Where-Object { $_ -like "CMAKE_GENERATOR:INTERNAL=*" } | Select-Object -First 1
        if ($line) { return ($line -split "=", 2)[1] }
    }
    $help = (& cmake --help) -join "`n"
    foreach ($candidate in @("Visual Studio 18 2026", "Visual Studio 17 2022")) {
        if ($help -match [regex]::Escape($candidate)) { return $candidate }
    }
    throw "No supported Visual Studio CMake generator was found."
}

if (-not (Test-Path (Join-Path $WhisperRoot ".git"))) {
    New-Item -ItemType Directory -Force -Path (Split-Path $WhisperRoot -Parent) | Out-Null
    & git clone https://github.com/ggml-org/whisper.cpp.git $WhisperRoot
    if ($LASTEXITCODE -ne 0) { throw "whisper.cpp clone failed." }
}

Push-Location $WhisperRoot
try {
    $current = (& git rev-parse HEAD).Trim()
    if ($current -ne $WhisperCommit) {
        if ((& git status --porcelain)) {
            throw "whisper.cpp has local changes. Clean them before changing the pinned commit."
        }
        & git fetch origin $WhisperCommit
        if ($LASTEXITCODE -ne 0) { throw "Failed to fetch pinned whisper.cpp commit." }
        & git checkout --detach $WhisperCommit
        if ($LASTEXITCODE -ne 0) { throw "Failed to checkout pinned whisper.cpp commit." }
    }

    & git apply --reverse --check $PatchPath 2>$null
    $patchAlreadyApplied = $LASTEXITCODE -eq 0
    if (-not $patchAlreadyApplied) {
        & git apply --check $PatchPath
        if ($LASTEXITCODE -ne 0) { throw "AI Note server patch does not apply cleanly." }
        & git apply $PatchPath
        if ($LASTEXITCODE -ne 0) { throw "AI Note server patch failed." }
    }

    if (-not $SmokeWav) {
        $SmokeWav = Join-Path $WhisperRoot "samples\jfk.wav"
    }
    if (-not $SmokeModel) {
        $SmokeModel = Join-Path $env:LOCALAPPDATA "AiNote\models\ggml-large-v3-turbo-q5_0.bin"
    }
    if (-not (Test-Path -LiteralPath $SmokeWav) -or
        -not (Test-Path -LiteralPath $SmokeModel)) {
        throw "CPU smoke inputs are required. Run download_models.ps1 or supply SmokeWav and SmokeModel."
    }

    $CpuBuild = Join-Path $WhisperRoot "build-cpu"
    $CpuGenerator = Resolve-CmakeGenerator $CpuBuild
    & cmake -S $WhisperRoot -B $CpuBuild -G $CpuGenerator -A x64 `
        -DGGML_NATIVE=ON -DGGML_LTO=ON -DGGML_VULKAN=OFF -DGGML_HIP=OFF `
        -DWHISPER_BUILD_SERVER=ON
    if ($LASTEXITCODE -ne 0) { throw "CPU CMake configure failed." }
    & cmake --build $CpuBuild --config Release --parallel
    if ($LASTEXITCODE -ne 0) { throw "CPU build failed." }

    $CpuBin = Join-Path $CpuBuild "bin\Release"
    & "$CpuBin\whisper-cli.exe" -h *> $null
    if ($LASTEXITCODE -ne 0) { throw "CPU whisper-cli.exe validation failed." }
    & "$CpuBin\whisper-server.exe" -h *> $null
    if ($LASTEXITCODE -ne 0) { throw "CPU whisper-server.exe validation failed." }

    $CpuSmokePrefix = Join-Path $env:TEMP "ai-note-whisper-cpu-smoke"
    $CpuSmokeLog = Join-Path $LogDir "cpu-smoke.log"
    & "$CpuBin\whisper-cli.exe" -m $SmokeModel -f $SmokeWav -l ko --no-gpu `
        -otxt -of $CpuSmokePrefix 2>&1 | Tee-Object -FilePath $CpuSmokeLog
    if ($LASTEXITCODE -ne 0) { throw "CPU smoke transcription failed." }
    if (-not (Test-Path -LiteralPath "$CpuSmokePrefix.txt") -or
        (Get-Item -LiteralPath "$CpuSmokePrefix.txt").Length -le 0) {
        throw "CPU smoke transcription produced no text output."
    }
    $CpuLogText = Get-Content -LiteralPath $CpuSmokeLog -Raw
    foreach ($feature in @("AVX", "AVX2", "FMA")) {
        if ($CpuLogText -notmatch "$feature\s*=\s*1") {
            throw "CPU smoke log did not confirm $feature support."
        }
    }
    Remove-Item -LiteralPath "$CpuSmokePrefix.txt" -Force -ErrorAction SilentlyContinue

    if (-not $env:VULKAN_SDK) {
        Write-Warning "VULKAN_SDK is not set. Vulkan build skipped; CPU remains usable."
    } else {
        $VulkanBuild = Join-Path $WhisperRoot "build-vulkan"
        $VulkanGenerator = Resolve-CmakeGenerator $VulkanBuild
        & cmake -S $WhisperRoot -B $VulkanBuild -G $VulkanGenerator -A x64 `
            -DGGML_NATIVE=ON -DGGML_LTO=ON -DGGML_VULKAN=ON -DGGML_HIP=OFF `
            -DWHISPER_BUILD_SERVER=ON
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Vulkan CMake configure failed. CPU build remains usable."
        } else {
            & cmake --build $VulkanBuild --config Release --parallel
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "Vulkan build failed. CPU build remains usable."
            } else {
                $VulkanBin = Join-Path $VulkanBuild "bin\Release"
                & "$VulkanBin\whisper-cli.exe" -h *> $null
                $VulkanValid = $LASTEXITCODE -eq 0
                if (-not $VulkanValid) {
                    Write-Warning "Vulkan whisper-cli.exe validation failed. CPU build remains usable."
                }
                & "$VulkanBin\whisper-server.exe" -h *> $null
                if ($LASTEXITCODE -ne 0) {
                    $VulkanValid = $false
                    Write-Warning "Vulkan whisper-server.exe validation failed. CPU build remains usable."
                }
                if ($VulkanValid -and $SmokeWav -and $SmokeModel) {
                    $VulkanSmokePrefix = Join-Path $env:TEMP "ai-note-whisper-vulkan-smoke"
                    & "$VulkanBin\whisper-cli.exe" -m $SmokeModel -f $SmokeWav -l ko `
                        -otxt -of $VulkanSmokePrefix 2>&1 | `
                        Tee-Object -FilePath (Join-Path $LogDir "vulkan-smoke.log")
                    if ($LASTEXITCODE -ne 0 -or
                        -not (Test-Path -LiteralPath "$VulkanSmokePrefix.txt") -or
                        (Get-Item -LiteralPath "$VulkanSmokePrefix.txt").Length -le 0) {
                        Write-Warning "Vulkan audio smoke test failed. CPU build remains usable."
                    }
                    Remove-Item -LiteralPath "$VulkanSmokePrefix.txt" -Force -ErrorAction SilentlyContinue
                }
            }
        }
    }

    Write-Host "whisper.cpp build complete at commit $WhisperCommit"
} finally {
    Pop-Location
}
