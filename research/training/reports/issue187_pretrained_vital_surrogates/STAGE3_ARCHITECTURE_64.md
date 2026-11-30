# Issue #187 Stage 3 — Five frozen surrogates on 64 held-out cases

The direct MLP had the lowest mean native Vital reconstruction error on both primary quality metrics. Transformer + SAME-S was the strongest pretrained candidate by mean accuracy, with paired intervals spanning zero against the direct MLP. Residual MLP + SAME-S was the fastest candidate and had higher mean MEL error than the direct MLP.

| Configuration | Checkpoint updates | Mean native MEL-log1p ↓ | Mean shared #185 loss ↓ | Median search + encoding ↓ | Lowest MEL / 64 | Lowest #185 / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared starting patch | — | 0.02133 | 1.0461 | — | — | — |
| Direct MLP | 4,000 | **0.00831** | **0.4211** | 0.391 s | **26** | **25** |
| Residual MLP + SAME-S | 6,000 | 0.01061 | 0.5231 | **0.232 s** | 14 | 13 |
| Transformer + SAME-S | 6,000 | 0.00921 | 0.4703 | 0.437 s | 9 | 10 |
| Residual MLP + SAME-L | 5,500 | 0.01067 | 0.4926 | 0.474 s | 9 | 9 |
| Transformer + SAME-L | 3,000 | 0.01134 | 0.5795 | 0.669 s | 7 | 9 |

Lower native MEL-log1p means the playable patch's rendered sound more closely matches the target's time-varying mel spectrum. All five arms completed the same 64 cases, spanning 62 held-out patch roots and 24 distinct known MIDI performances. Lowest-loss counts include ties.

![Native Vital quality against median optimization time, including target encoding](STAGE3_ARCHITECTURE_64_ACCURACY_TIME.png)

Each point shows mean native loss and median wall time. Vertical bars give 95% intervals for each arm's mean. The paired contrasts below account for the shared cases.

## Paired results and improvement from the starting patch

| Pretrained configuration | MEL difference vs direct [95% interval] | Lower MEL than direct | #185 difference vs direct [95% interval] | Lower #185 than direct |
| --- | ---: | ---: | ---: | ---: |
| Residual MLP + SAME-S | +0.00230 [+0.00019, +0.00475] | 26/64 | +0.1020 [−0.0036, +0.2201] | 25/64 |
| Transformer + SAME-S | +0.00090 [−0.00025, +0.00212] | 27/64 | +0.0492 [−0.0311, +0.1398] | 22/64 |
| Residual MLP + SAME-L | +0.00236 [+0.00044, +0.00457] | 21/64 | +0.0715 [−0.0159, +0.1572] | 21/64 |
| Transformer + SAME-L | +0.00303 [+0.00091, +0.00585] | 24/64 | +0.1584 [+0.0504, +0.2987] | 18/64 |

Positive differences favor the direct MLP. The intervals use 10,000 crossed-cluster bootstrap draws over roots and MIDI performances within style, with all arms kept paired. They are nominal intervals for these fixed checkpoints. The 48-case extension alone also favored the direct MLP and ranked Transformer + SAME-S first among the pretrained arms on both mean losses. Their extension-only MEL scores were 0.00721 and 0.00805, respectively.

| Configuration | Mean MEL reduction ↑ | Cases improved on MEL | Mean #185 reduction ↑ | Cases improved on #185 |
| --- | ---: | ---: | ---: | ---: |
| Direct MLP | 0.01301 | 57/64 | 0.6250 | 57/64 |
| Residual MLP + SAME-S | 0.01071 | 56/64 | 0.5230 | 50/64 |
| Transformer + SAME-S | 0.01212 | 56/64 | 0.5759 | 51/64 |
| Residual MLP + SAME-L | 0.01065 | 55/64 | 0.5535 | 51/64 |
| Transformer + SAME-L | 0.00998 | 55/64 | 0.4666 | 47/64 |

## Implications for architecture selection

**Transformer + SAME-S is the accuracy-focused pretrained candidate.** Its mean MEL was lower than the residual SAME-S model's by 0.00140, with a paired difference of −0.00140 [−0.00383, +0.00052]. At the same 6,000-update training budget, each won 32 of 64 cases on MEL. The pilot therefore gives a preference by mean quality for these checkpoints, with uncertainty about the effect of backbone choice.

**Residual MLP + SAME-S is the latency-focused candidate.** It was faster than the direct MLP in 61 of 64 cases, and the direct MLP took 1.75× as long on the median paired case. Switching from SAME-S to SAME-L raised median target encoding from about 0.05 s to 0.31 s. The residual SAME-L checkpoint had nearly the same mean MEL as the residual SAME-S checkpoint. The SAME-L comparisons also carry unequal training budgets.

Keep the direct MLP as the system baseline and advance Transformer + SAME-S as the pretrained accuracy candidate. Retain residual SAME-S when the faster search is worth the observed quality trade-off. [All backbone and codec contrasts, including wall time](STAGE3_ARCHITECTURE_64_PAIRED.csv)

## Execution and reproducibility

The panel retained the 16 pilot recipes and their verified direct-MLP and residual-SAME-S latent results. Seed `188` shuffled the held-out #173 case list sorted by case ID. The draw kept the first case for each new patch root until it reached 48 additional cases. This gave the extension 48 roots absent from the pilot and the combined panel 62 roots and 24 known MIDI performances across all four MIDI styles. [16-case latent pilot](STAGE3_LATENT_16.md)

Both SAME-S adapters used their validated 6,000-update checkpoints. SAME-L used the Stage 2 embedded codec and its last validated adapters at 5,500 updates for the residual MLP and 3,000 for the Transformer. The direct MLP used its 4,000-update #173 checkpoint. The SAME-S pair has matched training budgets. SAME-L and cross-codec contrasts compare the available trained systems with their recorded budgets. [Stage 2 checkpoint records](STAGE2_TRAINING_TIME.csv) · [Checkpoint hashes](STAGE3_ARCHITECTURE_64_SUMMARY.json)

Each case shared the same native target, MIDI and default starting patch. All five arms used the same 24 legal categorical candidates, six refinements and 16 projected Adam steps, with learning rate 0.03 and radius 0.15 in normalized control space. The direct MLP used its original spectral-and-envelope objective. The four decoder-based surrogates used raw latent MSE against the frozen encoder output, with Stage 2 padding and frame handling and with the decoders outside the search. Every selected patch was evaluated through actual Vital at original level. MEL uses the whole clip and the shared #185 loss uses the same 16 sampled stereo frames at FFT size 2,048. [Execution script](../scripts/run_issue187_architecture.py)

The Intel Arc 140T timers bracketed the search with XPU synchronization. Each latent arm was charged its codec's full target-encoding time even when the encoded target was reused by the other arm with the same codec. All latent arms used cached MIDI. The direct MLP timer follows the original pilot convention, with target spectral measurements prepared outside the search. The timers exclude model loading, native rendering and evaluation. Two pilot timings per case were carried over from the previous measurements. New arm order rotated across cases.

The combined comparison reused 32 optimized-patch results and completed the other 288. Native Vital rendered 96 shared inputs and 288 optimized patches for this run. New raw audio and its acceptance receipts are saved in `tmp/stage3-architecture-64`. [Per-case metrics and timings](STAGE3_ARCHITECTURE_64_CASES.csv) · [All paired comparisons](STAGE3_ARCHITECTURE_64_PAIRED.csv) · [Summary and provenance](STAGE3_ARCHITECTURE_64_SUMMARY.json)

The [analysis script](../scripts/summarize_issue187_architecture.py) takes the saved run directory and a report output directory. It verifies all fresh audio receipts and regenerates the tables, paired bootstrap data and scatterplot from the case records.

## Vital control scope

All five arms use the same 13 normalized scalars for projected Adam and the same eight categorical controls for legal candidate search. Each arm receives 33 patch input slots. [Exact fixed, disabled and changeable Vital fields](../data/issue173_surrogate_model_selection_controls.jsonl.gz) · [Control scope by family in the matched pilot](STAGE3_MATCHED_16.md#vital-control-scope)

<details>
<summary>Detailed control scope by configuration</summary>

### Direct MLP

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

### Residual MLP + SAME-S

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

### Transformer + SAME-S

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

### Residual MLP + SAME-L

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

### Transformer + SAME-L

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
