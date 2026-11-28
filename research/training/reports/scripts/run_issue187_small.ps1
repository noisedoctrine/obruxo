# Queue the supplemental Small Music experiment after the running Medium job releases the XPU.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$Recovered,
    [Parameter(Mandatory)][string]$PreviousRun,
    [Parameter(Mandatory)][string]$MidiCheckpoint,
    [Parameter(Mandatory)][string]$MediumRun,
    [int]$RecoveryPid,
    [int]$MediumPid
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path
$runner = Join-Path $PSScriptRoot 'run_issue187_surrogates.py'
$selection = Join-Path $PSScriptRoot '../issue187_pretrained_vital_surrogates/STAGE2_SMALL_SELECTION.json'
$python = Join-Path $env:USERPROFILE 'miniforge3/envs/py312/python.exe'
$upstream = Split-Path -Parent $PreviousRun
$prepared = Join-Path $Output 'prepared'
$smoke = Join-Path $Output 'qualification'
$formal = Join-Path $Output 'formal'
$names = @('generator-residual_mlp', 'generator-transformer', 'latent-residual_mlp', 'latent-transformer')
$deps = @('stable-audio-tools-source', 'stable-audio-3-source', 'stable-audio-deps' |
    ForEach-Object { Join-Path $upstream $_ })
$env:PYTHONPATH = $deps -join [IO.Path]::PathSeparator
$env:HF_HUB_OFFLINE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
$common = @('--selection', $selection, '--prior-run', $PreviousRun, '--recovered', $Recovered)
$train = @('--midi-checkpoint', $MidiCheckpoint, '--prepared-latents', $prepared)

foreach ($path in @($python, $runner, $selection, $Recovered, $PreviousRun, $MidiCheckpoint, $MediumRun) + $deps) {
    if (!(Test-Path -LiteralPath $path)) { throw "Required input unavailable: $path" }
}
$mediumPath = (Resolve-Path -LiteralPath $MediumRun).Path
if ([IO.Path]::GetFullPath($Output) -eq $mediumPath -or
    [IO.Path]::GetFullPath($Output).StartsWith($mediumPath + [IO.Path]::DirectorySeparatorChar,
        [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a separate Small workspace outside the Medium run.'
}
$null = New-Item -Path $Output -ItemType Directory -Force

function Wait-ForProcess([int]$ProcessId) {
    if ($ProcessId -gt 0) {
        $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
        if ($process) { $process.WaitForExit() }
    }
}

function Invoke-Runner([string]$Name, [string[]]$Options, [bool]$Cpu = $false) {
    Write-Output "$(Get-Date -Format o) starting $Name"
    $tag = [datetime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $arguments = (@('-B', '-u', $runner) + $common + $Options |
        ForEach-Object { '"' + $_ + '"' }) -join ' '
    $worker = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $Output "$Name-$tag.log") `
        -RedirectStandardError (Join-Path $Output "$Name-$tag.stderr.log")
    if ($Cpu -and !$worker.HasExited) { $worker.PriorityClass = 'BelowNormal' }
    $worker.WaitForExit()
    if ($worker.ExitCode -ne 0) { throw "$Name exited with code $($worker.ExitCode)" }
}

Write-Output "$(Get-Date -Format o) waiting for verified Vital recovery"
Wait-ForProcess $RecoveryPid
$recovery = Get-Content -LiteralPath (Join-Path $Recovered 'recovery.json') -Raw | ConvertFrom-Json
if (@($recovery.missing).Count -ne 0 -or $recovery.planned -ne $recovery.recovered) {
    throw 'Vital waveform recovery is incomplete. See recovery.json.'
}
Invoke-Runner 'prepare-cpu' @('--output', $prepared, '--prepare-latents') $true
$cache = Get-Content -LiteralPath (Join-Path $prepared 'latent-cache.json') -Raw | ConvertFrom-Json
if ($cache.encoder_device -ne 'cpu' -or $cache.pairs -ne 2174) {
    throw 'The complete CPU cache was not recorded.'
}

Write-Output "$(Get-Date -Format o) CPU preparation complete; waiting for the existing Medium worker to release XPU"
Wait-ForProcess $MediumPid
$medium = Get-Content -LiteralPath (Join-Path $MediumRun 'decisions.json') -Raw | ConvertFrom-Json
if (@($names | Where-Object { $_ -notin $medium.completed_configurations }).Count -ne 0) {
    throw 'The existing Medium comparison has not finished all four configurations.'
}

Invoke-Runner 'qualification-xpu' (@('--output', $smoke, '--smoke') + $train)
$qualification = Join-Path $smoke 'decisions.json'
$qualified = Get-Content -LiteralPath $qualification -Raw | ConvertFrom-Json
if ($qualified.stage2 -ne 'qualified' -or
    @($names | Where-Object { $_ -notin $qualified.qualified_configurations }).Count -ne 0) {
    throw 'Small XPU qualification did not pass for all four configurations.'
}
$formalOptions = @('--output', $formal, '--qualification', $qualification) + $train
Invoke-Runner 'pilot-xpu' ($formalOptions + @('--target-step', '500'))
$pilots = Get-Content -LiteralPath (Join-Path $formal 'stage2.json') -Raw | ConvertFrom-Json
if (@($names | Where-Object { $pilots.$_.updates -lt 500 -or $pilots.$_.stopped }).Count -ne 0) {
    throw 'Small pilot did not reach 500 updates for all four configurations.'
}
Invoke-Runner 'comparison-xpu' ($formalOptions + @('--target-step', '6000'))
$results = Get-Content -LiteralPath (Join-Path $formal 'decisions.json') -Raw | ConvertFrom-Json
if (@($names | Where-Object { $_ -notin $results.completed_configurations }).Count -ne 0) {
    throw 'Small comparison did not finish all four configurations.'
}
Write-Output "$(Get-Date -Format o) Small Stage 2 comparison completed"
