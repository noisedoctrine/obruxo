# Issue #187 Stage 3 — Decoder-free SAME-S inversion

Optimizing patch controls directly against SAME-S latents improved native Vital recovery over the previous waveform-loss search on the same frozen checkpoint. It lowered mean MEL-log1p by 34.5% and won on 14 of 16 cases. The direct MLP retained the lowest mean error, with paired uncertainty spanning zero against latent inversion. Median latent search took 0.44 s per case including target encoding.

| Condition | Mean native MEL-log1p ↓ | Mean shared spectral loss ↓ | Mean #173 spectral-and-envelope loss ↓ | MEL improved from start | Median optimization |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared starting patch | 0.02580 | 0.8256 | 1.1376 | — | — |
| #173 direct MLP | **0.01161** | **0.3975** | **0.4701** | 14/16 | 0.63 s |
| SAME-S with waveform loss | 0.02097 | 0.7378 | 0.9620 | 10/16 | 17.64 s |
| SAME-S with latent MSE | 0.01373 | 0.5416 | 0.6261 | **15/16** | **0.37 s** |

Lower MEL-log1p indicates a closer match between the target and the playable patch's native Vital render. The 16 cases cover 14 held-out patch roots and 13 distinct known MIDI performances. Latent inversion reduced mean MEL by 46.8% from the shared start. Its median target encoding time was 0.05 s, and waveform inversion took 40.6× as long on the median paired case even with target encoding included for the latent arm.

### How much changed on the same cases?

| Native metric | Latent minus waveform SAME-S, mean [95% interval] | Latent minus direct MLP, mean [95% interval] |
| --- | ---: | ---: |
| MEL-log1p | −0.00724 [−0.01218, −0.00273] | +0.00212 [−0.00157, +0.00667] |
| Shared spectral loss | −0.1962 [−0.3762, −0.0399] | +0.1442 [−0.0311, +0.3852] |
| #173 spectral-and-envelope loss | −0.3359 [−0.8063, −0.0563] | +0.1560 [−0.0425, +0.4260] |

The latent arm beat waveform SAME-S on the shared spectral and #173 losses in 13 of 16 cases each. It beat the direct MLP in 7 of 16 cases on each of the three native metrics. The intervals use 10,000 paired crossed-cluster bootstrap draws over patch roots and MIDI performances within style. They describe this small panel with one fixed checkpoint per arm.

After the category prefilter, the optimizer reduced predicted latent MSE in all 16 cases (mean 0.04328 to 0.04151). Encoding the recovered **native** Vital renders showed lower latent MSE than the shared starting patch in 11 of 16 cases (mean 0.09275 to 0.06680). Those diagnostics start at different points in the search. Together they show that improving the adapter's latent score is straightforward and that transfer to native audio varies across cases.

## Execution and reproducibility

This follow-up reused the 16 cases from the [matched Vital pilot](STAGE3_MATCHED_16.md), drawn with seed `187` from the held-out #173 recipes. The 6,000-update SAME-S adapter checkpoint, native targets, initial patches, MIDI and earlier comparison results were held fixed. Only the 16 patches from the new arm were rendered. The original [gradient qualification](STAGE3.md) was preserved.

The new arm encodes each native target once with the frozen SAME-S encoder, using the same padding and latent grid as adapter training. It ranks candidates by unweighted mean squared error over latent channels and time. Backpropagation runs through the adapter to the continuous controls. The SAME-S decoder is absent from the search. The adapter scores candidates in batches. The existing optimizer keeps the 24 legal candidates, six refinements, 16 projected Adam updates, learning rate 0.03 and normalized radius 0.15. Both earlier arms use the same search policy and the spectral-and-envelope objective.

The direct MLP was trained to reconstruct spectra and envelopes, with an auxiliary loss on paired control changes. The SAME-S adapter was trained on latent MSE. This follow-up compares the latent and waveform inversion paths for the existing adapter. It changes both the search objective and the gradient path. It uses one checkpoint, one small known-MIDI panel and the same Vital rendering profile as the previous pilot.

Optimization times include the category search and synchronized GPU work. Target encoding is measured separately and included in the combined time. The latent arm reused the pilot's cached MIDI embeddings. Baseline timings come from the previous run on the same Intel Arc 140T and include any MIDI cache misses. Native rendering and scoring are outside both new timers. The comparison measures practical time for the observed implementations, including batched adapter predictions for the new arm.

[Runner](../scripts/run_issue187_latent_inversion.py) · [Per-case scores, latent diagnostics and timings](STAGE3_LATENT_16_CASES.csv)

All 16 new renders passed native QA and matched their saved audio receipts. The local run directory `tmp/stage3-latent-16` contains the case records, patches, timings and float32 renders.

## Vital control scope

All arms use the same 21 changeable controls. Adam updates 13 normalized continuous scalars and the search evaluates eight categorical controls. The shared codec conditions the surrogate with 33 input slots. Existing fixed and disabled controls are unchanged. [Exact per-control inventory](../data/issue173_surrogate_model_selection_controls.jsonl.gz) · [Prior arm scope tables](STAGE3_MATCHED_16.md#vital-control-scope)

<details>
<summary>Residual MLP + SAME-S latent MSE control scope</summary>

| Control family | Changeable / total | Input slots |
| --- | ---: | ---: |
| Global, voice and performance ❌ | 0 / 28 | 0 |
| Chorus, compression, delay, distortion, EQ, FX filter, flanger and phaser ❌ | 0 / 99 | 0 |
| Envelopes ✅ | 4 / 54 | 4 |
| Main filters ✅ | 4 / 32 | 6 |
| LFOs and random sources ❌ | 0 / 136 | 0 |
| Modulation routing and maps ❌ | 0 / 512 | 0 |
| Oscillator phase, warp, frame and routing ❌ | 0 / 69 | 0 |
| Oscillator pitch, level, pan, enable and unison ✅ | 8 / 21 | 12 |
| Reverb ✅ | 3 / 13 | 3 |
| Sampler and sample assets ❌ | 0 / 12 | 0 |
| Oscillator waveform assets ✅ | 2 / 3 | 8 |
| **Total** | **21 / 979** | **33** |

</details>

The subsequent architecture comparison carried the latent path and these same 16 cases into a 64-case evaluation with the direct MLP and three additional pretrained configurations. [64-case follow-up](STAGE3_ARCHITECTURE_64.md)
