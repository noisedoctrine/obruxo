# Issue #187 Stage 3 — Fresh matched Vital inversion pilot

The direct MLP recovered patches whose Vital renders were closer to the target in 13 of 16 cases on MEL-log1p, and it optimized patches much faster than Residual MLP + SAME-S. The pilot supports keeping the direct MLP as the practical baseline for known-MIDI recovery with this codec and search budget.

| Condition | Native MEL-log1p ↓ | Shared spectral loss ↓ | #173 spectral-and-envelope loss ↓ | Mean MEL improvement ↑ | MEL improved | Median optimization wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared starting patch | 0.02580 | 0.8256 | 1.1376 | — | — | — |
| #173 direct residual MLP | **0.01161** | **0.3975** | **0.4701** | **0.01418** | **14/16** | **0.63 s** |
| Residual MLP + SAME-S | 0.02097 | 0.7378 | 0.9620 | 0.00483 | 10/16 | 17.64 s |

Lower native MEL-log1p means the resulting playable patch more closely matches the target's time-varying mel spectrum. All 16 randomly selected cases completed, covering 14 held-out patch roots and 13 distinct known MIDI performances. The direct MLP reduced mean MEL-log1p by 55.0% from initialization. SAME-S reduced it by 18.7%. The direct MLP also had lower shared spectral loss on 12 of 16 cases.

### Paired differences

| Native metric | Mean difference, SAME-S minus direct MLP | 95% paired interval |
| --- | ---: | ---: |
| MEL-log1p | +0.00936 | [+0.00234, +0.01689] |
| Shared spectral loss | +0.3404 | [+0.0669, +0.6899] |
| #173 spectral-and-envelope loss | +0.4919 | [+0.1051, +0.9925] |

The intervals use 10,000 crossed-cluster bootstrap draws over patch roots and MIDI performances within style, retaining each matched comparison. They reflect this small pilot with known MIDI and one checkpoint per arm. The result measures the full search, including the categorical ranking and continuous updates. The earlier [gradient qualification](STAGE3.md) remains a separate diagnostic.

## Execution and reproducibility

Python's `random.Random(187).sample` drew 16 case IDs without replacement from the sorted 192 held-out #173 recipes. Both arms received each case's freshly rendered Vital target and the same known MIDI. One native worker rendered each target, the shared codec-default starting patch and both optimized patches. Audio was measured at its original level.

The #173 direct MLP used its 4,000-update checkpoint. The residual adapter used the previously qualified 6,000-update SAME-S checkpoint. Both arms used the existing #173 spectral-and-envelope objective at the same sampled frames, the same 24 legal category candidates and the same category-specific codec defaults. The search refined the six highest-ranked candidates with 16 projected Adam updates at learning rate 0.03 and radius 0.15 in normalized space. SAME-S decoder noise was fixed across candidates and updates within each case. Both models ran with frozen weights. [Gradient qualification and checkpoint fingerprints](STAGE3.md)

Full-clip MEL-log1p follows the Stage 1 metric. The shared #185 spectral loss uses stereo magnitude at the same 16 sampled 2,048-point frames, averaging spectral convergence and log-magnitude error. The #173 spectral-and-envelope loss measures the same reconstruction objective used for inversion and is provided as a secondary check. All three scores use the final native Vital output.

Optimization wall time starts immediately before the categorical search and ends after the patch is selected and GPU work has synchronized. It includes the SAME-S MIDI encoding for the case, with the embedding reused within that search. The two arms alternated execution order on the same Intel Arc 140T GPU. Checkpoint loading, shared target preparation, native rendering and scoring were outside the timer. First-use overhead is included in the per-case data.

SAME-S took a median of 28.4× longer within a paired case, and it was slower in every case. The middle 50% of optimization times were 0.61–0.65 s for the direct MLP and 16.97–17.91 s for SAME-S. Across the pilot, the two arms took 17.55 s and 287.36 s of optimization time, respectively. Native rendering took 108.95 s and scoring took 18.55 s. All 64 saved audio files matched their fresh native render receipts.

The [experiment runner](../scripts/run_issue187_matched_inversion.py) takes the direct checkpoint, completed SAME-S run, SAME-S qualification decision file, extracted MIDI encoder checkpoint and an output directory. The local run directory `tmp/stage3-matched-16` contains the sampled recipes, checkpoint fingerprints, optimized patches, native waveform receipts and float32 audio. [Per-case scores and wall times](STAGE3_MATCHED_16_CASES.csv)

## Vital control scope

Both arms optimize the same 13 continuous controls and search the same eight categorical controls. The 33 surrogate input slots are the scalar and categorical patch encoding. The optimizer updates the continuous values with the shared audio loss. The categorical candidates are scored and ranked using that loss. All other controls retain the #173 fixed or disabled settings. [Exact per-control inventory](../data/issue173_surrogate_model_selection_controls.jsonl.gz)

<details>
<summary>Direct residual MLP control scope</summary>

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

<details>
<summary>Residual MLP + SAME-S control scope</summary>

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
