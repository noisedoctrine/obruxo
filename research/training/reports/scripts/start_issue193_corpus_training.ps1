param(
    [Parameter(Mandatory)][string]$Workspace,
    [Parameter(Mandatory)][string]$Output
)

$ErrorActionPreference = 'Stop'
$checkpoint193 = Join-Path $Workspace 'research/modelling/frozen_encoder_retrieval/local_checkpoints'
$runtime193 = Join-Path $checkpoint193 'bench-env/Scripts/python.exe'
$runner193 = Join-Path $PSScriptRoot 'run_issue193_corpus.py'
$corpus193 = Join-Path $Workspace 'datasets/presetshare/raw/presetshare_files/data'
$native193 = Join-Path $env:USERPROFILE 'miniforge3/envs/obruxo-data-generation/Lib/site-packages'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'

# A separately launched preparation process can finish without reloading the corpus.
$prepared193 = Join-Path $Output 'inputs.pt'
if (!(Test-Path -LiteralPath $prepared193)) {
    $pid193 = [int](Get-Content -LiteralPath (Join-Path $Output 'prepare.pid'))
    $preparing193 = Get-Process -Id $pid193 -ErrorAction SilentlyContinue
    if ($null -ne $preparing193) {
        $preparing193.WaitForExit()
    }
}
if (!(Test-Path -LiteralPath $prepared193)) {
    throw 'Preparation ended before writing the frozen dataset. See prepare-errors.log.'
}
& $runtime193 -B $runner193 --phase train --corpus $corpus193 --output $Output --checkpoint-root $checkpoint193 --native-site $native193
exit $LASTEXITCODE
