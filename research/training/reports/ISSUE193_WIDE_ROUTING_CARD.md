# Issue 193 · Broad corpus modulation routing run card

Can a model infer editable Vital modulation routes from real recordings? Does editing a common first guess improve transfer to new MIDI, and does hearing the current patch improve those edits? [Issue #193](https://github.com/noisedoctrine/obruxo/issues/193) · [Restricted pilot](issue193_corpus_routing/REPORT.md)

## Scope and eligibility

Use the existing broad Vital 1.5.5 corpus membership and route vocabulary. Predict up to 16 acyclic connections using any of 32 registered sources and 303 direct destinations, and allow references to an earlier route's amount or power. Each route includes signed amount in [-1, 1], power in [-10, 10], and bipolar and stereo flags. Connected zero-depth parents of live routes remain in the graph. Reject active custom remaps, cycles, unresolved dependencies and graphs above the cap. Preserve other source-preset state and actual LFO curves. Fix oscillator and sample random phase for repeatability.

Freeze candidate membership by source identity before any augmentation. Preserve the existing held-out folds. Group name variants by normalized author plus preset family, link exact route-stripped backgrounds, and remove lower-priority occurrences of linked groups across folds. Source and decoded patch audio are rendered under the same pinned native Vital profile with a four-second release tail.

Before training, qualify each development and test preset on an input performance and two transfer performances. Render the original, route-stripped and restored graph. Repeat the original on input MIDI to measure native variation. Reject failed renders or codec-restoration error above the larger of 0.0000005 MEL and twice the repeat error. An individual transfer view counts as audibly routed for the benchmark if its no-route error exceeds 0.00001 MEL, four times repeat error and 1% of original spectral magnitude. This is a spectral evidence threshold.

Proceed to training with at least 40 independently grouped routed test presets with audible change on a hidden view, 30 in development, eight route-free test presets and more than 1,000 accepted training examples. The minimum controls sample coverage. It leaves final precision to the paired intervals. Nested routes are descriptive unless their independent sample supports a separate comparison.

## Training and revisions

Each eligible training source supplies four MIDI views. Two retain native routing. The other views use a signed-depth permutation/scaling or delete a legal leaf. Augmented and native presets are rendered through Vital. Both editors receive the same corrupted graphs, repair labels and training cases. Corruptions cover leaving a graph alone, recovering missing leaf routes, removing spurious routes and repairing inaccurate amounts. The evaluation rollouts start from the actual one-pass prediction.

| Arm | Architecture |
|---|---|
| One-pass route predictor | Frozen CLAP time tokens, stereo features and known route-stripped state. A three-block, width-96 four-head decoder predicts count and parallel typed route slots in canonical dependency order. |
| Graph editor | Same conditioning and Transformer size with the current typed graph. Predict one stop, insertion, deletion or replacement action. |
| Editor with Vital feedback | Same editor also receives sixteen time bins of stereo features from the current patch render on input MIDI. Cache training corruptions and render live states as needed at evaluation. |

Each arm runs seeds 193 and 733. Batch size 16 and AdamW at 0.0004. A round gives each live arm a four-minute training block split into two uninterrupted two-minute seed blocks. Rotate the arm order after each round, retain models and optimizer state in memory and save atomic round recovery. Limit training plus native development checks to three hours. Time qualification, caching and locked evaluation separately.

After each round, evaluate on a fixed development subset with up to 20 audible routed presets and eight route-free presets, selecting by mean stereo MEL error with equal group weight. Calibrate the one-pass nonempty threshold on all qualified development labels with balanced accuracy. Freeze each seed's first-round one-pass predictions as the common editor anchor. Three non-improving development rounds after two warm-up rounds stop each seed independently. The minimum tracked improvement is 0.000001 MEL. Score the best development checkpoint of each seed on both hidden test performances.

## Measures

- Primary acoustic metric is the fraction of aggregate no-route error recovered on audible transfer views. Keep the paired views fixed and test each arm on the same two performances. Failed native predictions incur max(0.003, twice the no-route error).
- Compare graph editing versus its common initial prediction and feedback versus graph-only editing after the same three permitted actions. Show the full per-step trajectory. Paired confidence intervals resample preset families and keep both of their performance views together. Report both training seeds.
- Report endpoint F1 with dependency-aware matching, signed depth errors, complete route recall, nested support, false additions to route-free patches and render failures. The source repacking round trip is the native reference ceiling.

## Windows reproduction

Run in the experiment checkout and set the asset root to the checkout with the ignored corpus, snapshot and CLAP checkpoint lock.

~~~powershell
$obruxoAssets = 'C:\Users\angert\Documents\projects\OBRUXO'
$obruxoBench = Join-Path $obruxoAssets 'research/modelling/frozen_encoder_retrieval/local_checkpoints'
$obruxoPython = Join-Path $obruxoBench 'bench-env/Scripts/python.exe'
$obruxoCorpus = Join-Path $obruxoAssets 'datasets/presetshare/raw/presetshare_files'
$obruxoSnapshot = Join-Path $obruxoAssets 'research/training/outputs/full-curve-corpus-qualified-20261018/snapshot'
$obruxoNative = Join-Path $env:USERPROFILE 'miniforge3/envs/obruxo-data-generation/Lib/site-packages'
$obruxoOutput = Join-Path $obruxoAssets 'tmp/issue193-wide-run'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $obruxoPython -B research/training/reports/scripts/run_issue193_wide.py --corpus $obruxoCorpus --snapshot $obruxoSnapshot --output $obruxoOutput --checkpoint-root $obruxoBench --native-site $obruxoNative
& $obruxoPython -B research/training/reports/scripts/export_issue193_wide.py $obruxoOutput research/training/reports/issue193_wide_routing
~~~
