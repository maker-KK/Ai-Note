[CmdletBinding()]
param(
    [string]$ModelDir = "$env:LOCALAPPDATA\AiNote\models",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null

$Models = @(
    @{
        Name = "ggml-large-v3-turbo-q5_0.bin"
        Url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"
        ExpectedSha256 = "394221709CD5AD1F40C46E6031CA61BCE88931E6E088C188294C6D5A55FFA7E2"
    },
    @{
        Name = "ggml-large-v3.bin"
        Url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin"
        ExpectedSha256 = "64D182B440B98D5203C4F9BD541544D84C605196C4F7B845DFA11FB23594D1E2"
    },
    @{
        Name = "ggml-silero-v6.2.0.bin"
        Url = "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin"
        ExpectedSha256 = "2AA269B785EEB53A82983A20501DDF7C1D9C48E33AB63A41391AC6C9F7FB6987"
    }
)

foreach ($model in $Models) {
    $destination = Join-Path $ModelDir $model.Name
    $downloaded = $false
    if ((Test-Path $destination) -and -not $Force) {
        Write-Host "Using existing model: $destination"
        $verifyPath = $destination
    } else {
        $partial = "$destination.partial"
        Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
        Write-Host "Downloading $($model.Name)..."
        try {
            Start-BitsTransfer -Source $model.Url -Destination $partial -ErrorAction Stop
        } catch {
            Invoke-WebRequest -Uri $model.Url -OutFile $partial -UseBasicParsing
        }
        if ((Get-Item $partial).Length -le 0) { throw "Downloaded model is empty: $($model.Name)" }
        $verifyPath = $partial
        $downloaded = $true
    }
    $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $verifyPath
    if ($hash.Hash -ne $model.ExpectedSha256) {
        if ($downloaded) {
            Remove-Item -LiteralPath $verifyPath -Force -ErrorAction SilentlyContinue
        }
        throw "$($model.Name) checksum mismatch: expected $($model.ExpectedSha256), got $($hash.Hash)"
    }
    if ($downloaded) {
        Move-Item -LiteralPath $verifyPath -Destination $destination -Force
    }
    Write-Host "$($model.Name) SHA256=$($hash.Hash)"
}
