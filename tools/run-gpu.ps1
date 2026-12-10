param(
    [ValidateSet('Chat', 'Benchmark', 'Generate', 'Devices')]
    [string]$Mode = 'Chat',
    [ValidateSet('f32', 'bf16', 'q8', 'q4')]
    [string]$Weights = 'bf16',
    [string]$Prompt = 'The capital of France is',
    [Nullable[int]]$Adapter,
    [string]$Model,
    [ValidateSet('0.6B', '1.7B')]
    [string]$ModelSize = '0.6B',
    [ValidateRange(0, 65535)]
    [int]$Context = 0,
    [ValidateRange(0, 65535)]
    [int]$MaxNewTokens = 0,
    [ValidateRange(1, 1000)]
    [int]$Trials = 5,
    [ValidateRange(1, 1000)]
    [int]$Warmups = 2,
    [switch]$SpeculativeNgram
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $project 'target\release\infen.exe'
if (-not (Test-Path $exe)) {
    throw 'Build first: cargo build --locked --release --features vulkan --bins -j 2'
}
if ($Mode -eq 'Devices') {
    & $exe devices
    exit $LASTEXITCODE
}
if (-not $Model) {
    $manifestFile = if ($ModelSize -eq '1.7B') { 'reference\qwen3-1.7b-manifest.json' } else { 'reference\checkpoint-manifest.json' }
    $manifest = Get-Content -Raw (Join-Path $PSScriptRoot $manifestFile) | ConvertFrom-Json
    $Model = Join-Path $project "checkpoints\Qwen3-$ModelSize\$($manifest.model.revision)"
}
if (-not ((Test-Path (Join-Path $Model 'model.safetensors')) -or (Test-Path (Join-Path $Model 'model.safetensors.index.json')))) {
    throw "Model not found at $Model. Download the checkpoint first."
}
if ($null -eq $Adapter) {
    $devices = & $exe devices
    if ($LASTEXITCODE -ne 0) { throw 'Vulkan adapter discovery failed.' }
    foreach ($line in $devices) {
        if ($line -match '^\s*(\d+): .*NVIDIA.*RTX 3050') {
            $Adapter = [int]$Matches[1]
            break
        }
    }
    if ($null -eq $Adapter) {
        $devices | Write-Output
        throw 'RTX 3050 not found. Check the NVIDIA driver or select an adapter with -Adapter N.'
    }
}
Write-Host "Using Vulkan adapter $Adapter with $Weights weights."
if ($Context -eq 0) { $Context = if ($Mode -eq 'Chat') { 2048 } else { 512 } }
if ($MaxNewTokens -eq 0) {
    $MaxNewTokens = switch ($Mode) { 'Chat' { 256 }; 'Benchmark' { 64 }; default { 32 } }
}
$extra = @()
if ($SpeculativeNgram) { $extra += '--speculative-ngram' }
switch ($Mode) {
    'Benchmark' {
        $bench = Join-Path $project 'target\release\infen_bench.exe'
        if (-not (Test-Path $bench)) { throw 'Build the infen_bench binary first.' }
        & $bench $Model $Prompt $Trials vulkan $Adapter --weights $Weights --context $Context --max-new-tokens $MaxNewTokens --warmups $Warmups @extra
    }
    'Generate' {
        & $exe generate --model $Model --device vulkan --vulkan-adapter $Adapter --weights $Weights --prompt $Prompt --context $Context --max-new-tokens $MaxNewTokens --timings @extra
    }
    'Chat' {
        & $exe chat --model $Model --device vulkan --vulkan-adapter $Adapter --weights $Weights --context $Context --max-new-tokens $MaxNewTokens --timings @extra
    }
}
exit $LASTEXITCODE
