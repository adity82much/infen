param(
    # Skip the cargo build and install the executable that is already built.
    [switch]$NoBuild,
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'Programs\infen')
)

# Installs infen.exe for the current user so typing `infen` in any new
# PowerShell window opens the launcher. No administrator rights are needed:
# only the user PATH and the user variable INFEN_HOME are changed.

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$built = Join-Path $project 'target\release\infen.exe'

if (-not $NoBuild) {
    Push-Location $project
    try {
        & cargo build --locked --release --features vulkan --bins -j 2
        if ($LASTEXITCODE -ne 0) { throw 'cargo build failed.' }
    } finally { Pop-Location }
}
if (-not (Test-Path $built)) { throw "Build first: $built was not found." }

New-Item -ItemType Directory -Force $InstallDir | Out-Null
$target = Join-Path $InstallDir 'infen.exe'
$previous = Join-Path $InstallDir 'infen.old.exe'
# A leftover copy from an earlier in-use update; harmless if it is still running.
Remove-Item $previous -Force -ErrorAction SilentlyContinue
try {
    Copy-Item $built $target -Force
} catch {
    # Windows cannot overwrite a running executable but can rename it. Open
    # infen windows keep running the old copy; new windows get the new one.
    try {
        Move-Item $target $previous -Force
        Copy-Item $built $target -Force
        Write-Host 'infen was running; the open window keeps the old version until it exits.'
    } catch {
        throw 'Could not replace infen.exe. Close any running infen windows and try again.'
    }
}

# Lets the installed copy find checkpoints\ in this project folder.
[Environment]::SetEnvironmentVariable('INFEN_HOME', $project, 'User')
$env:INFEN_HOME = $project

$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
$entries = @($userPath -split ';' | Where-Object { $_ })
if ($entries -notcontains $InstallDir) {
    [Environment]::SetEnvironmentVariable('Path', (($entries + $InstallDir) -join ';'), 'User')
    Write-Host "Added $InstallDir to your user PATH."
}
if (($env:Path -split ';') -notcontains $InstallDir) { $env:Path = "$env:Path;$InstallDir" }

Write-Host "Installed infen to $InstallDir"
Write-Host "Models are read from $project\checkpoints"
Write-Host ''
Write-Host 'Open a new PowerShell window and type:  infen'
