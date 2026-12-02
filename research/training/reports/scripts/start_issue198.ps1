param(
    [Parameter(Mandatory)][string]$Workspace,
    [Parameter(Mandatory)][string]$Output,
    [ValidateRange(1, 4)][int]$Workers = 4,
    [string]$FeatureDevice = 'cpu'
)

$ErrorActionPreference = 'Stop'
$assets = (Resolve-Path -LiteralPath $Workspace).Path
$directory = [IO.Path]::GetFullPath($Output)
New-Item -ItemType Directory -Force -Path $directory | Out-Null
$pidFile = Join-Path $directory 'worker.pid'
if (Test-Path -LiteralPath $pidFile) {
    $previous = Get-Process -Id ([int](Get-Content -LiteralPath $pidFile)) -ErrorAction SilentlyContinue
    if ($previous) { throw 'The recorded worker PID is still live.' }
}
$checkpoints = Join-Path $assets 'research/modelling/frozen_encoder_retrieval/local_checkpoints'
$bin = Join-Path $checkpoints 'bench-env/Scripts'
$native = Join-Path $env:USERPROFILE 'miniforge3/envs/obruxo-data-generation/Lib/site-packages'
$corpus = Join-Path $assets 'datasets/presetshare/raw/presetshare_files/data'
$runner = Join-Path $PSScriptRoot 'run_issue198.py'
$watcher = Join-Path $PSScriptRoot 'show_issue174_progress.py'
foreach ($required in @($native, $corpus, (Join-Path $bin 'python.exe'), (Join-Path $bin 'pythonw.exe'))) {
    if (!(Test-Path -LiteralPath $required)) { throw "Missing $required" }
}
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:PYTHONIOENCODING = 'utf-8'
function Quoted([string]$Value) { '"' + $Value + '"' }
$batch = @('-B', (Quoted $runner), '--corpus', (Quoted $corpus), '--output', (Quoted $directory),
    '--checkpoint-root', (Quoted $checkpoints), '--native-site', (Quoted $native), '--workers', $Workers,
    '--feature-device', $FeatureDevice)
$worker = Start-Process -FilePath (Join-Path $bin 'python.exe') -ArgumentList $batch -WorkingDirectory $assets -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $directory 'worker.log') -RedirectStandardError (Join-Path $directory 'worker-errors.log')
Set-Content -LiteralPath $pidFile -Value $worker.Id
$watcherPid = Join-Path $directory 'monitor.pid'
$monitor = $null
if (Test-Path -LiteralPath $watcherPid) {
    $monitor = Get-Process -Id ([int](Get-Content -LiteralPath $watcherPid)) -ErrorAction SilentlyContinue
}
if (!$monitor) {
    $display = @('-B', (Quoted $watcher), (Quoted $directory), '"Issue 198 - One pass Vital LFO routing"')
    $monitor = Start-Process -FilePath (Join-Path $bin 'pythonw.exe') -ArgumentList $display -WorkingDirectory $assets -PassThru -RedirectStandardError (Join-Path $directory 'monitor-errors.log')
    Set-Content -LiteralPath $watcherPid -Value $monitor.Id
}
[pscustomobject]@{ Worker = $worker.Id; Monitor = $monitor.Id; Directory = $directory }
