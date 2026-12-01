# Issue 193 · Corpus modulation routing run card

Can a model recover editable routing from recordings of real Vital patches? Can a graph editor improve its initial guess on new notes, and does hearing the current Vital render help it improve further? The primary comparison holds the initial graph and edit budget fixed and enables current-render feedback. [Issue #193](https://github.com/noisedoctrine/obruxo/issues/193)

## Population and training variations

- Screen the local, read-only PresetShare corpus. Enforce the native Vital 1.5.5 full-corpus contract, five direct destinations and the pilot's signed depth ranges. Permit one layer of depth-to-route links, six routes total and two simultaneously active LFO sources chosen from eight physically available slots. Require linear, non-stereo, non-bipolar routes. Deduplicate exact route-stripped state plus graph labels, merge identical backgrounds and split by normalized author or patch-name fallback. These groups are a conservative leakage control for shared backgrounds and named authors. They are an incomplete census of near-duplicates.
- Keep each real preset's non-routing state and original LFO shapes, providing physical LFO curve/playback features. Remove populated routing state from model conditioning. Normalize native random oscillator/sample phase for repeat renders and use the standard two-second native release tail. Require native source, repeat and codec-restoration renders to agree within the declared MEL tolerance.
- Generate 28 train-only variants per selected root, with distinct MIDI, signed-depth permutations/scaling, and swaps between used LFO sources. On route-free training backgrounds, apply graphs from the training fold's eligible routed presets in three quarters of variations. Keep the remaining variations route-free. Only rendered and accepted target/corruption pairs enter training. Report train-sized corpora in independent presets and eligible native routed roots as well as augmented examples.
- Development and test each use real source routing, capped at 16 native route-free comparison patches plus the assigned eligible routed corpus. Each receives a new input recording with a held note. Development uses a repeated-note and legato transfer. Test uses an arpeggio and two-note chords with independent pitch, velocity and tempo draws assigned by preset and view. To qualify these fixed panels, compare native source, route-free and codec-restored renders before making any predictions.

## Models and budget

All heads use the same cached 16×2,048 frozen LAION-CLAP features, stereo features in 16 time bins, and per-LFO curve/playback features. The Transformer blocks use width 96, four heads and three layers.

| Arm | Model and training objective |
|---|---|
| One-pass edge scorer | Scores fixed typed edges and signed amounts with audio-conditioned attention, weighted presence BCE and masked depth MSE. |
| Autoregressive Transformer | Emits canonical endpoint IDs, signed depths and STOP. Uses masked next-edge cross-entropy and depth MSE. |
| Iterative graph editor | Bidirectional Transformer takes the current routing graph and predicts a repaired graph under synthetic route corruption. Legal decoding takes one route or depth edit at a time, up to four. |
| Editor with Vital feedback | Identical repair model also sees 16 bins of stereo features from the current patch render. Cached corruptions supply training audio. Evaluation renders the actual current graph when it changes. |
| Conditional graph flow | Graph Transformer predicts a reversible discrete replacement process for typed edge presence and a continuous velocity for signed depths. Sampler runs eight steps with a fixed RNG seed and projects the result to a legal graph. |

Two seeds per arm, 193 and 733. Batch size 16. AdamW at 0.0004, gradient clipping at 1.0. Give each live arm a contiguous four-minute slot per round, with two uninterrupted two-minute seed blocks. Rotate starting order between rounds. Keep all model/optimizer states resident and write round recovery checkpoints. Use up to **10,800 seconds** for model training and development selection. Preparation and final evaluation have their own clocks. Reserve sufficient time for development when sizing the final round. Use the first round's edge model per seed as a fixed starting point shared by both editors.

Score each live run against the same development recordings after every full round. Select by mean original-level stereo MEL distance, giving native routed and route-free groups equal weight. A failed render incurs the larger of 0.001 and twice the matched no-route error. A validation improvement must exceed 0.000001. Following two warm-up validations, three further non-improving validations stop that seed independently. Score the best development checkpoint for each seed on the frozen test panel.

## Measures

- Primary audio outcome is the paired change in native stereo multi-resolution MEL distance on both hidden MIDI performances. Report fraction of no-route error recovered, with routed views above an error floor of 0.000001. Report native render survival and route-free behavior.
- Compare the graph editor after four passes with its own initial graph, and feedback versus graph-only after four passes. Report 0, 1, 2 and 4 edits, with surgery on the same synth and MIDI. Pair uncertainty by preset family over fixed checkpoints. Report two seeds separately.
- Report endpoint F1 after exhaustive legal relabeling of identical full LFO definitions. Resolve depth parent references before comparing endpoints. Record signed depth error on matched endpoints, full-route counts with amount tolerance of 0.15 normalized units, and actual nested-route support.
- The primary acoustic target is control of the same patch with editable routes. Underlying patch state is provided. The 24 statically eligible routed roots set the ceiling for independent routed presets across training, development and test. This is an exploratory pilot on that slice of the corpus.

## Reproduce on Windows

Run from the experiment checkout. Set the asset root to the primary checkout containing the local PresetShare data, checkpoint lock and bench environment. Use a new output path for a new run. A populated output path holds the frozen inputs and round recovery artifacts.

~~~powershell
$obruxoAssets = 'C:\Users\angert\Documents\projects\OBRUXO'
$obruxoCheckpoints = Join-Path $obruxoAssets 'research/modelling/frozen_encoder_retrieval/local_checkpoints'
$obruxoBench = Join-Path $obruxoCheckpoints 'bench-env/Scripts/python.exe'
$obruxoCorpus = Join-Path $obruxoAssets 'datasets/presetshare/raw/presetshare_files/data'
$obruxoNativeSite = Join-Path $env:USERPROFILE 'miniforge3/envs/obruxo-data-generation/Lib/site-packages'
$obruxoOutput = Join-Path $obruxoAssets 'tmp/issue193-corpus-full'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $obruxoBench -B research/training/reports/scripts/run_issue193_corpus.py --corpus $obruxoCorpus --checkpoint-root $obruxoCheckpoints --native-site $obruxoNativeSite --output $obruxoOutput
& $obruxoBench -B research/training/reports/scripts/export_issue193_corpus.py $obruxoOutput research/training/reports/issue193_corpus_routing
~~~
