# Share the XPU between the Medium and Small Music comparisons at verified checkpoint boundaries.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$Recovered,
    [Parameter(Mandatory)][string]$PreviousRun,
    [Parameter(Mandatory)][string]$MidiCheckpoint,
    [Parameter(Mandatory)][string]$MediumRun,
    [Parameter(Mandatory)][string]$MediumRecovered,
    [Parameter(Mandatory)][string]$MediumQualification,
    [int]$RecoveryPid,
    [int]$MediumPid
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path
$runner = Join-Path $PSScriptRoot 'run_issue187_surrogates.py'
$selection = Join-Path $PSScriptRoot '../issue187_pretrained_vital_surrogates/STAGE2_SMALL_SELECTION.json'
$mediumSelection = Join-Path $PSScriptRoot '../issue187_pretrained_vital_surrogates/STAGE1_SELECTION.json'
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
$common = @('--prior-run', $PreviousRun)
$smallOptions = @('--selection', $selection, '--recovered', $Recovered)
$mediumOptions = @('--output', $MediumRun, '--selection', $mediumSelection, '--recovered', $MediumRecovered,
    '--midi-checkpoint', $MidiCheckpoint, '--qualification', $MediumQualification)
$train = @('--midi-checkpoint', $MidiCheckpoint, '--prepared-latents', $prepared)

foreach ($path in @($python, $runner, $selection, $mediumSelection, $Recovered, $PreviousRun, $MidiCheckpoint,
        $MediumRun, $MediumRecovered, $MediumQualification) + $deps) {
    if (!(Test-Path -LiteralPath $path)) { throw "Required input unavailable: $path" }
}
$mediumPath = (Resolve-Path -LiteralPath $MediumRun).Path
if ([IO.Path]::GetFullPath($Output) -eq $mediumPath -or
    [IO.Path]::GetFullPath($Output).StartsWith($mediumPath + [IO.Path]::DirectorySeparatorChar,
        [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a separate Small workspace outside the Medium run.'
}
$null = New-Item -Path $Output -ItemType Directory -Force
$schedulePath = Join-Path $Output 'schedule.json'
$mediumHandoff = 2500
$script:mediumReleased = $false
$script:activeFamily = 'medium'
$script:activeTarget = $mediumHandoff

function Set-Schedule([string]$State, [string]$Message) {
    Write-Output "$(Get-Date -Format o) $Message"
    $status = [ordered]@{ state = $State; message = $Message; family = $script:activeFamily
        target = $script:activeTarget; medium_released = $script:mediumReleased
        updated_at = [datetime]::UtcNow.ToString('o') }
    $temp = "$schedulePath.tmp"
    [IO.File]::WriteAllText($temp, ($status | ConvertTo-Json))
    [IO.File]::Move($temp, $schedulePath, $true)
}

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

function Test-Checkpoint([string]$Run, [string]$Name, [int]$Target) {
    $report = Join-Path $Run "arm-$Name.json"
    foreach ($path in @($report, (Join-Path $Run "adapter-$Name-$Target.pt"),
            (Join-Path $Run "validation-$Name-$Target.json"))) {
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
    }
    $arm = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
    $arm.updates -ge $Target -and $null -ne $arm.checkpoints."$Target"
}

function Assert-Round([string]$Run, [int]$Target) {
    $missing = @($names | Where-Object { !(Test-Checkpoint $Run $_ $Target) })
    if ($missing.Count) { throw "Missing $Target-update validation in $Run for $($missing -join ', ')." }
}

function Wait-MediumCheckpoint {
    $process = if ($MediumPid -gt 0) { Get-Process -Id $MediumPid -ErrorAction SilentlyContinue }
    if ($process) {
        $original = Get-CimInstance Win32_Process -Filter "ProcessId = $MediumPid"
        if ($original.Name -ne 'python.exe' -or $original.CommandLine -notlike "*$runner*" -or
            $original.CommandLine -notlike "*$mediumPath*") { throw 'The supplied Medium PID is not the expected runner.' }
        $null = $process.Handle
    }
    while (!(Test-Checkpoint $MediumRun 'generator-transformer' $mediumHandoff)) {
        if (!$process -or $process.HasExited) {
            throw "Medium stopped before saving Transformer at $mediumHandoff updates."
        }
        Start-Sleep -Milliseconds 500
    }
    if ($process -and !$process.HasExited) {
        Stop-Process -InputObject $process
        if (!$process.WaitForExit(20000)) { throw 'The original Medium worker did not release the XPU.' }
    }
    $script:mediumReleased = $true
}

function Invoke-Round([string]$Family, [string]$Run, [string[]]$Options, [int]$Target) {
    $script:activeFamily = $Family
    $script:activeTarget = $Target
    if (@($names | Where-Object { !(Test-Checkpoint $Run $_ $Target) }).Count) {
        Set-Schedule 'training' "$Family to $Target updates."
        $flag = if ($Target -eq 500) { '--target-step' } else { '--round-only' }
        Invoke-Runner "$Family-$Target" ($Options + @($flag, "$Target"))
    }
    Assert-Round $Run $Target
}

try {
    Set-Schedule 'waiting' "Waiting for verified Small CPU preparation and the Medium Transformer checkpoint at $('{0:N0}' -f $mediumHandoff) updates."
    Wait-ForProcess $RecoveryPid
    $recovery = Get-Content -LiteralPath (Join-Path $Recovered 'recovery.json') -Raw | ConvertFrom-Json
    if (@($recovery.missing).Count -ne 0 -or $recovery.planned -ne $recovery.recovered) {
        throw 'Vital waveform recovery is incomplete. See recovery.json.'
    }
    $cachePath = Join-Path $prepared 'latent-cache.json'
    if (!(Test-Path -LiteralPath $cachePath)) {
        Invoke-Runner 'prepare-cpu' ($smallOptions + @('--output', $prepared, '--prepare-latents')) $true
    }
    $cache = Get-Content -LiteralPath $cachePath -Raw | ConvertFrom-Json
    if ($cache.encoder_device -ne 'cpu' -or $cache.pairs -ne 2174) {
        throw 'The complete CPU cache was not recorded.'
    }

    Set-Schedule 'waiting' "Small CPU cache is ready. Waiting for Transformer + Stable Audio 3 Medium to validate at $('{0:N0}' -f $mediumHandoff)."
    Wait-MediumCheckpoint
    $script:activeFamily = 'small'
    $script:activeTarget = 500
    $qualification = Join-Path $smoke 'decisions.json'
    $qualified = if (Test-Path -LiteralPath $qualification) {
        Get-Content -LiteralPath $qualification -Raw | ConvertFrom-Json
    }
    if ($qualified.stage2 -ne 'qualified') {
        Set-Schedule 'qualifying' 'Medium checkpoint saved. Qualifying all four Small configurations on XPU.'
        Invoke-Runner 'qualification-xpu' ($smallOptions + @('--output', $smoke, '--smoke') + $train)
    }
    $qualified = Get-Content -LiteralPath $qualification -Raw | ConvertFrom-Json
    if ($qualified.stage2 -ne 'qualified' -or
        @($names | Where-Object { $_ -notin $qualified.qualified_configurations }).Count -ne 0) {
        throw 'Small XPU qualification did not pass for all four configurations.'
    }
    $formalOptions = $smallOptions + @('--output', $formal, '--qualification', $qualification) + $train
    Invoke-Round 'small' $formal $formalOptions 500
    Invoke-Round 'small' $formal $formalOptions 1500
    foreach ($target in 3000, 4500, 6000) {
        Invoke-Round 'medium' $MediumRun $mediumOptions $target
        Invoke-Round 'small' $formal $formalOptions $target
        Set-Schedule 'validated' "All eight configurations have validated at $target updates."
    }
    Set-Schedule 'complete' 'Combined Stage 2 comparison completed at 6,000 updates.'
}
catch {
    Set-Schedule 'failed' $_.Exception.Message
    throw
}
