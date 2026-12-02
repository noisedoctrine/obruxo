param([Parameter(Mandatory)][string]$Workspace, [Parameter(Mandatory)][string]$Output)

$ErrorActionPreference = 'Stop'
$assets = (Resolve-Path -LiteralPath $Workspace).Path
$directory = [IO.Path]::GetFullPath($Output)
New-Item -ItemType Directory -Force -Path $directory | Out-Null
$pidFile = Join-Path $directory 'worker.pid'
if (Test-Path -LiteralPath $pidFile) {
    $oldWorker = Get-Process -Id ([int](Get-Content -LiteralPath $pidFile)) -ErrorAction SilentlyContinue
    if ($oldWorker) { throw "An existing process has the recorded worker PID. Check the run before restarting." }
}
$bin = Join-Path $assets 'research/modelling/frozen_encoder_retrieval/local_checkpoints/bench-env/Scripts'
$runner = Join-Path $PSScriptRoot 'run_issue197.py'
$watcher = Join-Path $PSScriptRoot 'show_issue174_progress.py'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '3'
$batch = @('-B', ('"' + $runner + '"'), '--workspace', ('"' + $assets + '"'), '--output', ('"' + $directory + '"'))
$worker = Start-Process -FilePath (Join-Path $bin 'python.exe') -ArgumentList $batch -WorkingDirectory $assets -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $directory 'worker.log') -RedirectStandardError (Join-Path $directory 'worker-errors.log')
Set-Content -LiteralPath $pidFile -Value $worker.Id
$display = @('-B', ('"' + $watcher + '"'), ('"' + $directory + '"'), '"Issue 197 - Editable LFO recovery"')
$monitor = Start-Process -FilePath (Join-Path $bin 'pythonw.exe') -ArgumentList $display -WorkingDirectory $assets -PassThru -RedirectStandardError (Join-Path $directory 'monitor-errors.log')
Set-Content -LiteralPath (Join-Path $directory 'monitor.pid') -Value $monitor.Id
[pscustomobject]@{ Worker = $worker.Id; Monitor = $monitor.Id; Directory = $directory }
