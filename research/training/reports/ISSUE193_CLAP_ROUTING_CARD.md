# Issue 193 · Audio-to-Vital routing pilot

Can frozen CLAP features support editable route recovery, and do native audio rankings improve the selected decoder over continued supervision? This is a bounded pilot on authored sounds, with no empirical result before the run. [Issue #193](https://github.com/noisedoctrine/obruxo/issues/193)

## Controls and data

Both decoders expose the same three base settings (oscillator level, filter cutoff, amplitude attack), two LFOs (one of three known shape templates, rate, phase), and up to six live modulation connections. Each connection predicts presence, source, destination, and signed amount. Five direct destinations span pitch, amplitude, pan, cutoff, and resonance. An indexed connection can target an earlier direct route's amount. The export positions are 1, 8, 16, 24, 40, and 63. The dataset uses linear mappings, trigger playback, free rate, and no feedback cycles. Other modules use the fixed synth template. The native decoder writes the reviewed float32 field precision.

Freeze 128 training, 24 development, and 32 test roots. Each receives its own held-note input and a second performance drawn from monophonic movement, two notes, or staccato styles. Patch state and MIDI IDs are disjoint. Both decoders train on both views of training roots and receive only the held-note recording at development and test. The authored topology families are shared across splits. The paired test therefore measures generalization to fresh roots and performances within this vocabulary. It says nothing about general PresetShare coverage.

## Comparison and budget

- Reuse the primary checkout's pinned LAION-CLAP checkpoint and the #174 contextual HTSAT grid reduction. The matched two-block decoders use a shared 64-wide projection, batch 16, AdamW at 0.001, and 240 updates per arm with seed 193.
- Select the checkpoint by the number of accepted development renders, then mean original-level changed-MIDI MEL-log1p. Compare route endpoint precision and recall and complete-route recall within 0.15 normalized amount on the same held-out roots. Record legal native renders, paired root-bootstrap intervals, and performance by topology. A source-base render with all routes disabled and a source-patch repeat are evaluation controls.
- From the selected checkpoint, use 30 frozen training roots (five per family) and four candidates per root. Prefer the better native renders in one arm and continue label supervision in the other. Use identical available roots, five epochs, up to 25 updates per arm, and freeze base and LFO outputs in both arms.
- Charge at most 856 native renders in the full experiment before retries. Use two native workers by default and a 30-minute wall-time limit. Keep render outcomes and receipts, feature identity, model checkpoints, and per-case results in the run output. All audio metrics are for native Vital. Whole-patch rankings train the route decoder without plugin gradients.

## Local command

Run from the primary checkout with its pinned bench environment and checkpoint cache. Use a fresh output directory when rebuilding the audio. The worker imports the native package directory after the bench dependencies so CLAP keeps its locked NumPy and SciPy versions.

~~~powershell
$obruxoPrimary = (Get-Location).Path
$obruxoCheckpointRoot = Join-Path $obruxoPrimary 'research/modelling/frozen_encoder_retrieval/local_checkpoints'
$obruxoBench = Join-Path $obruxoCheckpointRoot 'bench-env/Scripts/python.exe'
$obruxoNative = Join-Path $env:USERPROFILE 'miniforge3/envs/obruxo-data-generation/Lib/site-packages'
$obruxoOutput = Join-Path $obruxoPrimary 'tmp/issue193-authored-rebuild'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $obruxoBench -B research/training/reports/scripts/run_issue193_routing.py $obruxoOutput --checkpoint-root $obruxoCheckpointRoot --native-site $obruxoNative --workers 2
~~~

The raw LFO frequency exponent uses a quarter-step grid. This follows native smoke checks at the existing scalar readback tolerance. Dataset identity is written before collection and the training plan is written before fitting. The pilot switches no synth controls outside the stated inventory.

Both decoders use the same ordered six-position route representation at export. The parallel decoder computes all positions together and treats the first empty position as the end of the patch. The curated LFO rate ranges separate the two source identities. Full slot assignment and general graph isomorphism are outside this pilot.
