param(
    [ValidateRange(1, 1000)]
    [int]$Trials = 3,
    [ValidateRange(1, 1000)]
    [int]$Warmups = 2,
    [ValidateRange(1, 65535)]
    [int]$Context = 2048,
    [ValidateRange(1, 65535)]
    [int]$MaxNewTokens = 128,
    [string]$UserPrompt = 'Explain how a CPU and a GPU differ in three short bullet points.'
)

# The Python standard-library runner captures native streams directly, avoiding
# Windows PowerShell 5.1 promoting harmless stderr diagnostics to ErrorRecords.
$ErrorActionPreference = 'Stop'
& python (Join-Path $PSScriptRoot 'compare-models.py') --trials $Trials --warmups $Warmups --context $Context --tokens $MaxNewTokens --prompt $UserPrompt
exit $LASTEXITCODE
