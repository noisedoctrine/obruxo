# Issue 193 · Three-times routing continuation

The larger and more varied run improved some route-recovery scores, but the full 720-update checkpoints had higher mean sound error than their original checkpoints on fresh test patches. The best development checkpoint was autoregressive at 560 updates. It recovered the most complete routes on test and rendered nearly the same mean audio error as the original autoregressive model.

| Model | Changed-MIDI MEL ↓ | Route endpoint F1 ↑ | Complete routes with depth ↑ | Accepted test renders |
|---|---:|---:|---:|---:|
| Autoregressive, original 240 | 0.001039 | 33.3% | 23 / 289 | 96 / 96 |
| Parallel, original 240 | 0.001000 | 27.7% | 13 / 289 | 96 / 96 |
| Autoregressive, 720 | 0.001140 | 36.0% | 23 / 289 | 96 / 96 |
| Parallel, 720 | 0.001091 | 35.2% | 11 / 289 | 96 / 96 |
| Autoregressive, development-selected 560 | 0.001044 | **39.6%** | **25 / 289** | 95 / 96 |
| Continued labels, 60 updates from 560 | 0.001094 | 36.2% | 22 / 289 | 95 / 96 |
| Native-audio preference, 60 updates from 560 | 0.001013 | 29.9% | 12 / 289 | 96 / 96 |
| Same predicted base and LFOs as 560, routes removed | 0.000988 | 0% | 0 / 289 | 96 / 96 |
| Known source base, routes removed | 0.000795 | 0% | 0 / 289 | 96 / 96 |

MEL-log1p measures spectral distance between a real Vital render and its target. The table reports the mean on the **95 test roots accepted for every arm**. Routing metrics use all 96 predictions and 289 target routes. A complete route matches both endpoints and has signed amount error within 0.15 normalized units. The 96 roots had 192 distinct MIDI performances, one input and one changed performance per patch.

## Findings

- Mean test MEL at update 720 rose by **10.0% for autoregressive** and **9.2% for parallel** on the 96 cases where each original and resumed checkpoint could be paired. The 95% paired intervals for the absolute differences were [−0.000027, +0.000231] and [−0.000013, +0.000198]. Endpoint F1 improved in both, especially parallel. Complete-route recovery stayed low.
- Autoregressive at 560 improved endpoint F1 from 33.3% to 39.6% and complete routes from 23 to 25. Its paired MEL difference versus its original checkpoint was +0.000005 [−0.000110, +0.000123] on 95 roots. The additional data and updates were changed together.
- Native-audio preference had lower mean test MEL than continued labels by 0.000082 [−0.000238, +0.000058], with 42 lower-error cases out of 95 paired cases. It recovered fewer complete routes and ran above its shared starting checkpoint at every measured development step. The pilot leaves an audio-quality advantage uncertain.
- Holding the predicted base and LFOs fixed, adding the predicted routes increased mean MEL by 0.000056 [−0.000057, +0.000167] and helped 38 of 95 paired test patches. The held-note input group had a better mean with routes. Route removal had a better mean in the other four input-style groups. These groups contain 19–20 roots each and are exploratory.
- The 45 test roots with source/destination graph signatures absent from training had higher error for every learned arm than the corresponding arm's full test mean. The study covers a single training seed, one restricted synthesizer template, and authored performance styles. It does not include real-world recordings, a listener panel, or a test of full Vital graph coverage.

All intervals are paired patch-root bootstraps for these frozen checkpoints. They measure variation across roots and their assigned performances. Training seed variation remains unmeasured.

## Native validation curves

![Four native Vital validation curves for the scaled experiment](native-validation-curves.png)

Supervised checkpoints were scored at 240, 400, 560, and 720 updates. The continuation arms started at autoregressive update 560 and were scored at 20, 40, and 60 additional updates. The curves share the **47 development roots with accepted renders at every checkpoint**. One development patch rendered below the silence threshold at two audio-preference checkpoints. Anchor selection used all 48 roots for the supervised scores.

The autoregressive development rebound from update 560 to 720 affected 31 of 47 matched roots. Predicted endpoint graphs changed on 35 roots and route count changed on 25. The mean paired MEL increase was 0.000224 and remained 0.000114 after removing the three largest absolute changes. Both decoders reached their lowest recorded teacher-forced label loss at update 330, earlier than the best sampled native-audio checkpoint. These retrospective checks describe checkpoint sensitivity on this fixed panel. Replication would be needed to identify its cause.

## Input variation

| Split | Patch roots | Distinct MIDI performances | Distinct route graphs |
|---|---:|---:|---:|
| Training | 384 | 768 | 211 |
| Development, fresh | 48 | 96 | 37 |
| Test, fresh | 96 | 192 | 68 |

The new training portion has 256 roots and 512 clips. Across its two views, each of five styles occurs 102–103 times. Test inputs include 20 held notes and 19 each of repeated notes, legato melodies, arpeggios, and two-note chords. Fresh training MIDI spans pitches 35–90, velocities 48–114, and 81 tempos. Input and transfer styles differ for each fresh root. All seven route counts from 0 through 6 are represented in the three splits. The fresh test includes 50 depth routes and 45 patches with unseen graph signatures. Prior evaluation roots and MIDI were excluded.

## Vital control scope

All four trained configurations emit 97 dense outputs over the same 27 editable fields. The continued-label and native-audio arms update route decoder weights and inherit the same base and LFO predictions. The control scope tables use the original actuator inventory. The export records all 979 supported, fixed, and disabled fields per configuration with the scaled experiment identity. [Scope tables by configuration](../issue193_clap_routing/control-tables.md) · [Scaled per-control inventory](controls.jsonl.gz)

## Execution and reproducibility

Both scaled supervised heads started from tensor-identical copies of their original weights and made 480 additional updates. AdamW was restarted because the original run retained weights without optimizer state. The 60-update continuation arms shared the same 72 fresh training roots. Their pool used 360 candidate renders, and 87 of 90 roots yielded distinct candidate rankings.

Vital accepted **2,692 of 2,696 new renders**, including all 800 new source clips. The four near-silent rejections came from one development root and one test root, in two configurations each. Both source renders remained valid. The run reused 256 source receipts and cached CLAP features by audio hash. The measured run took 17 minutes 48 seconds from its first render phase to completion. Four renderer workers and CLAP on XPU reached 8.47 GiB process-tree RSS. The audits reconciled all attempt and outcome IDs, source coverage, test means, and split counts. [Frozen run card](../ISSUE193_SCALING_CARD.md) · [Audited data and per-case results](evidence.json.gz) · [Receipt totals](verification.json) · [Issue #193](https://github.com/noisedoctrine/obruxo/issues/193)

Keep the original checkpoints as the acoustic baselines and the 560 checkpoint as a route-recovery reference. Before another budget increase, test routing on patches where each candidate route has a measured audible effect and compare both endpoint and depth recovery at the same base settings.
