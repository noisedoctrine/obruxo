# Issue 193 · CLAP decoding for editable Vital modulation

Both CLAP decoders recovered some routing on held-out sounds, but recovered few complete routes with accurate depth. The autoregressive checkpoint had the lowest mean reconstruction error of the trained decoders. The paired comparison leaves the two decoder architectures unresolved, and native audio preference training showed no advantage over continued label training in this pilot.

| Configuration | Changed-MIDI MEL ↓ | Route endpoint precision | Route endpoint recall | Complete routes with depth |
|---|---:|---:|---:|---:|
| Autoregressive, supervised | **0.000856** | **47.9%** | 38.5% | 6 / 91 |
| Parallel, supervised | 0.000906 | 45.3% | 42.9% | 3 / 91 |
| Autoregressive, label continuation | 0.001041 | 44.7% | **46.2%** | **8 / 91** |
| Autoregressive, audio preference | 0.001181 | 46.4% | 28.6% | **8 / 91** |
| Best of four autoregressive candidates, selected with target audio | 0.000707 | 51.5% | 37.4% | 5 / 91 |
| Known source base with routes removed | 0.000586 | — | 0% | 0 / 91 |

MEL-log1p measures the difference in log-compressed mel-band energy between the native Vital render and its target. Lower means a closer spectral match. Each row covers the same 32 held-out patch roots, one held-note input and one different scoring performance per root, with 64 distinct MIDI recipes in all. The 91 source routes include 26 patches with live routes and six patches with no routes. Complete-route counts require matching source and destination, including the referred direct route for depth targets, and an absolute error of at most 0.15 on the normalized signed amount.

## Findings

- The autoregressive decoder led on development MEL (0.000896 versus 0.000966) and was selected there for the continuation comparison. Its test mean was 0.000050 below parallel. The paired 95% patch-root bootstrap interval for parallel minus autoregressive was [−0.000154, +0.000245]. Parallel scored lower on 19 of 32 roots and had higher held-out endpoint recall. The smallest test mean alone gives weak evidence for an architectural preference.
- Audio preference had a mean MEL penalty of +0.000139 versus label continuation [−0.000133, +0.000398] and scored lower on 14 of 32 roots. Both used 24 roots and 20 updates from the same checkpoint. Audio preference recovered fewer route endpoints (26 versus 42). Both continuations had higher mean MEL than their shared warm start. The intervals describe variation over held-out roots for one training seed.
- Choosing the best of four candidates with the target audio lowered mean MEL by **17.4%** from the autoregressive first prediction and improved 20 of 32 roots. This is headroom under a target-audio oracle on the scored MIDI. The experiment did not implement an audio-only reranker for inference on a new performance.
- The correct source base with every route removed beat all learned arms by mean MEL. This baseline has access to the source oscillator level, filter cutoff, and attack. The pilot therefore cannot attribute the gap solely to wrong routes. A follow-up that freezes the same base settings for routed and unrouted predictions would measure routing's contribution more directly.
- The test reused the six authored topology families across independent roots and performances. It did not cover general PresetShare patches, custom curves, cycles, effects, another seed, or blind listeners. CLAP follows the existing #174 mono downmix, which limits the information available for stereo pan direction.

## Validation curves for all four runs

![Native Vital changed-MIDI validation for the supervised and continuation runs](native-validation-curves.png)

Both panels show mean original-level MEL-log1p on the same **24 development patch roots and changed MIDI performances**. The right panel starts at the supervised autoregressive checkpoint from update 240. Rings mark the lowest measured point of each curve.

| Configuration | Lowest development MEL | MEL at final update |
|---|---:|---:|
| Autoregressive, supervised | 0.000896 at 240 | 0.000896 |
| Parallel, supervised | **0.000794 at 180** | 0.000966 |
| Autoregressive, continued labels | 0.000896 at start | 0.001011 |
| Autoregressive, native-audio preference | 0.000896 at start | 0.001071 |

Parallel at update 180 had the lowest measured development MEL across all four trajectories. Neither continuation beat its starting checkpoint at any sampled update. The original held-out table compares the fixed terminal checkpoints. The intermediate checkpoints were scored on development only, so the earlier parallel checkpoint's held-out performance remains unknown.

The replay exactly reproduced all four original final checkpoints. It reused the two original supervised development endpoints and added **432 accepted native renders**. The earlier [supervised label-loss figure](validation-curves.png) remains available for diagnosing each training objective. [Native per-case validation evidence](validation-native-curves.json.gz) · [Replay runner](../scripts/run_issue193_validation.py)

## Vital control scope

Each head emits 97 dense outputs over 27 changeable fields. The native connection's source, destination, and amount are three separate fields. Source logits also encode an empty slot. The continuation arms inherit the same base and LFO predictions and update only the route decoder. [Per-configuration scope tables](control-tables.md) · [Exact control inventory](controls.jsonl.gz)

## Execution and reproducibility

The full run used 128 training, 24 development and 32 test patch roots and verified all 368 source waveform receipts. Both frozen-CLAP heads had 243,099 trainable parameters and completed 240 supervised updates. The two continuation arms used the 24 of 30 frozen training roots that produced a distinct ranked candidate pair. Both made 20 updates. The label arm used the patch labels and the audio arm used rankings from the 120 candidate renders. The independent audit reconciled all **856 native attempts and accepted outcomes**, grouped their case records, and recomputed the headline means. All 32 source-patch repeat MEL scores were exactly zero. End-to-end runtime was about **13 minutes**, with peak process-tree RSS **7.05 GiB**. The checkpoint hash matched the pinned LAION-CLAP lock. The original checkpoint was already available locally.

Retain the supervised autoregressive checkpoint as the baseline for routing diagnostics. The scaled follow-up measures what predicted routes contribute when candidate renders share the same base and LFO state. [Scaled follow-up](../issue193_clap_routing_scaled/REPORT.md) · [Experiment card](../ISSUE193_CLAP_ROUTING_CARD.md) · [Run configuration, learning curves and per-case evidence](evidence.json.gz) · [Issue #193](https://github.com/noisedoctrine/obruxo/issues/193)
