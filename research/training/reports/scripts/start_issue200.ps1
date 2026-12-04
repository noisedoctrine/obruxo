param(
    [Parameter(Mandatory)][ValidateSet('assignments', 'components', 'temporal', 'paired-edits', 'shared-source')][string]$Experiment,
    [Parameter(Mandatory)][string]$Workspace,
    [Parameter(Mandatory)][string]$Output,
    [ValidateRange(1, 4)][int]$Workers = 4,
    [string]$Device = 'cpu',
    [string]$FeatureDevice = 'cpu'
)

$ErrorActionPreference = 'Stop'
$assets = (Resolve-Path -LiteralPath $Workspace).Path
$directory = [IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $directory) {
    throw "Choose a new experiment output directory. Already exists: $directory"
}
$bin = Join-Path $assets 'research/modelling/frozen_encoder_retrieval/local_checkpoints/bench-env/Scripts'
$python = Join-Path $bin 'python.exe'
$pythonw = Join-Path $bin 'pythonw.exe'
$runner = Join-Path $PSScriptRoot 'run_issue200.py'
$watcher = Join-Path $PSScriptRoot 'show_issue174_progress.py'
foreach ($path in @($python, $pythonw)) {
    if (!(Test-Path -LiteralPath $path)) { throw "Missing $path" }
}
New-Item -ItemType Directory -Path $directory | Out-Null
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
function Quoted([string]$Value) { '"' + $Value + '"' }
$workerArgs = @{
    FilePath = $python
    ArgumentList = @('-B', (Quoted $runner), $Experiment, '--workspace', (Quoted $assets), '--output',
        (Quoted $directory), '--workers', $Workers, '--device', $Device, '--feature-device', $FeatureDevice)
    WorkingDirectory = $assets
    WindowStyle = 'Hidden'
    PassThru = $true
    RedirectStandardOutput = Join-Path $directory 'worker.log'
    RedirectStandardError = Join-Path $directory 'worker-errors.log'
}
$worker = Start-Process @workerArgs
Set-Content -LiteralPath (Join-Path $directory 'worker.pid') -Value $worker.Id
$display = @('-B', (Quoted $watcher), (Quoted $directory), (Quoted "Issue 200 - $Experiment"))
$monitor = Start-Process -FilePath $pythonw -ArgumentList $display -WorkingDirectory $assets -PassThru -RedirectStandardError (Join-Path $directory 'monitor-errors.log')
Set-Content -LiteralPath (Join-Path $directory 'monitor.pid') -Value $monitor.Id
[pscustomobject]@{ Worker = $worker.Id; Monitor = $monitor.Id; Directory = $directory }
