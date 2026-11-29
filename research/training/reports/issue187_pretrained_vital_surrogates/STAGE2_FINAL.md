# Issue 187 — Stage 2 results

## Research question and findings

Can a small adapter turn Vital patch controls and MIDI into audio that matches the actual Vital recording? On the shared 256-clip validation panel, both SAME-S arms completed 6,000 updates and achieved MEL-log1p 0.00879 (Residual MLP) and 0.00878 (Transformer). At matched checkpoints, the Transformer improved the SAME-L adapter at 1,500 updates, but the small difference reversed at 3,000. The Stable Audio 3 Medium generator Transformer was better than its MLP at 3,000 updates. Stable Audio 3 Small Music adapters had very high reconstruction error at 1,500 updates and were stopped at the requested partial budgets.

The evidence supports using **SAME-S as the strongest completed Stage 2 decoder path on this validation panel**, with the two backbones effectively tied at 6,000. It does not show that the Transformer consistently improves on the parameter-matched MLP. The Stable Audio 3 Medium generator Transformer is promising at 3,000, but its comparison is shorter and its stereo phase agreement is lower than the MLP's. No arm was evaluated through Stage 3 patch optimization, so a Stage 3 surrogate has not been selected.

The primary metric compares generated audio directly with the held-out Vital waveform for every arm. This common target makes cross-arm waveform scores comparable even though the arms use different pretrained models and native training objectives. Adapter training losses are model-specific and are not used to rank the arms.

## Matched results

All rows use the same 256 clips, 64 Vital patch roots, and 16 MIDI performances at the stated checkpoint. Lower MEL-log1p and #185 spectral loss are better. Higher CCPC and SI-SDR are better. Each clip contributes its original and perturbed patch roles.

### All eight configurations at 1,500 updates

| Trainable adapter + frozen downstream model | MEL-log1p ↓ | #185 spectral loss ↓ | CCPC ↑ (%) | SI-SDR ↑ (dB) | Peak XPU memory (GiB) |
|---|---:|---:|---:|---:|---:|
| Residual MLP + SAME-L | 0.010354 | 0.665937 | 54.47 | −47.63 | 3.36 |
| Transformer + SAME-L | **0.009409** | **0.618466** | 55.39 | −43.57 | 3.36 |
| Residual MLP + Stable Audio 3 Medium | 0.010255 | 0.675346 | 68.84 | −48.26 | 6.08 |
| Transformer + Stable Audio 3 Medium | 0.010295 | 0.646303 | **71.66** | **−48.11** | 6.08 |
| Residual MLP + SAME-S | 0.010273 | 0.666832 | **59.79** | **−38.99** | **0.47** |
| Transformer + SAME-S | **0.009407** | **0.633032** | 56.61 | −39.47 | **0.47** |
| Residual MLP + Stable Audio 3 Small Music | 0.558592 | 35.657478 | 69.80 | −49.56 | 1.33 |
| Transformer + Stable Audio 3 Small Music | 0.480969 | 31.117372 | 73.29 | −48.41 | 1.33 |

At 1,500 updates, the Transformer reduced MEL-log1p relative to the MLP by 9.1% for SAME-L and 8.4% for SAME-S. Paired 95% patch-root bootstrap intervals for the MLP-minus-Transformer difference were +0.000944 [0.000613, 0.001292] for SAME-L and +0.000866 [0.000475, 0.001268] for SAME-S. For Stable Audio 3 Medium, the MEL difference was near zero, −0.000041 [−0.000361, 0.000253]. The Small Music generator scores are orders of magnitude worse on MEL and spectral error at this checkpoint.

### Available configurations at 3,000 updates

| Configuration | MEL-log1p ↓ | #185 spectral loss ↓ | CCPC ↑ (%) | Peak XPU memory (GiB) |
|---|---:|---:|---:|---:|
| Residual MLP + SAME-L | **0.009034** | **0.592056** | 55.17 | 3.36 |
| Transformer + SAME-L | 0.009235 | 0.611694 | 61.44 | 3.36 |
| Residual MLP + Stable Audio 3 Medium | 0.010560 | 0.704397 | **68.36** | 6.08 |
| Transformer + Stable Audio 3 Medium | **0.009575** | **0.621597** | 64.76 | 6.08 |
| Residual MLP + SAME-S | **0.009167** | **0.607614** | 58.79 | 0.47 |
| Transformer + SAME-S | 0.009694 | 0.626684 | 64.25 | 0.47 |

At 3,000, the SAME-L MLP's MEL advantage over its Transformer is small and uncertain: MLP-minus-Transformer −0.000201 [−0.000521, +0.000056]. For Stable Audio 3 Medium, the Transformer improves MEL by 0.000985 [0.000556, 0.001468] and #185 spectral loss by 0.0828, while the MLP has higher CCPC. SAME-S MLP leads its Transformer on MEL by 0.000527 [−0.001323, +0.000113], with an interval that includes zero.

### SAME-S at 6,000 updates

| Configuration | MEL-log1p ↓ | #185 spectral loss ↓ | CCPC ↑ (%) | SI-SDR ↑ (dB) | Peak XPU memory (GiB) |
|---|---:|---:|---:|---:|---:|
| Residual MLP + SAME-S | 0.008789 | **0.603514** | **64.33** | **−36.96** | 0.47 |
| Transformer + SAME-S | **0.008780** | 0.609930 | 62.35 | −37.55 | 0.47 |

The 6,000-update MEL difference is negligible: MLP-minus-Transformer +0.000009 [−0.000264, +0.000297]. The MLP has lower spectral error and higher CCPC and SI-SDR at this checkpoint. The bootstrap interval is over the 64 sampled patch roots, not training seeds or new presets and performances.

## What the comparison establishes

- On this fixed panel, adapters can predict model-conditioned audio with lower MEL-log1p error than their untrained checkpoint. The SAME-S arms show this at 6,000 updates, and the generator arms show large reductions from their initial reconstructions.
- The matched backbone results do not justify a general Transformer preference. SAME-L favors Transformer at 1,500 but slightly favors MLP at 3,000. SAME-S favors Transformer at 1,500 and is nearly tied at 6,000, while spectral, pitch/chroma, and waveform metrics sometimes favor different arms.
- The Stable Audio 3 Medium generator Transformer is a credible candidate at 3,000. At 1,500 its MEL score is tied with the MLP, and at 3,000 its MEL and spectral scores are better while its CCPC is lower. Its observed peak XPU memory is about 6.08 GiB versus 3.36 GiB for its direct SAME-L decoder path.
- SAME-S has the lowest measured Stage 2 memory, about 0.47 GiB for either backbone, and by 6,000 the best completed MEL score among the arms with full runs. This is an empirical result for the selected 256 clips, not a claim that SAME-S is the best overall audio representation.
- The Stage 1 codec reconstruction floor remains substantially lower than adapter-generated audio. The Medium embedded SAME-L codec scored MEL-log1p 0.002504 when reconstructing from true codec latents. The best adapter result here is 0.008780. The remaining gap is prediction/control error, codec information loss, and their interaction.

## Execution status and limits

Training used the frozen SpanSynth-Edit MIDI encoder. The direct Residual MLP and Transformer have 200,704 and 201,152 trainable parameters. The generator-conditioned Residual MLP and Transformer have 233,984 and 234,432 trainable parameters. The MLP and Transformer projection-matrix weights are matched, with total counts differing by 448 parameters (0.22% for direct and 0.19% for generator conditioning). Pretrained audio weights remained frozen. The decoder path predicts codec latents and decodes them; the generator path predicts the frozen diffusion model's native flow target and uses its eight-step sampler for acoustic validation. These different training objectives are reported separately and are not numerically compared as training losses. The complete architecture and tensor dimensions are in [Stage 2 preparation](STAGE2_PREPARATION.md).

The completed and deliberately stopped budgets are:

| Family | Configuration | Highest validated update |
|---|---|---:|
| Medium + SAME-L | Residual MLP | 5,500 (training checkpoint at 5,800) |
| Medium + SAME-L | Transformer | 3,000 |
| Stable Audio 3 Medium | Residual MLP | 3,000 |
| Stable Audio 3 Medium | Transformer | 3,000 |
| Small Music + SAME-S | Residual MLP | 2,500 |
| Small Music + SAME-S | Transformer | 1,500 |
| SAME-S | Residual MLP | 6,000 |
| SAME-S | Transformer | 6,000 |

Residual MLP + SAME-L has a training checkpoint at 5,800, but no validation was run there. Stable Audio 3 Small Music is deliberately partial and should not be ranked against the other configurations as a full-budget arm. The Small Music MLP stopped after its validated 2,500 checkpoint. Its Transformer remains at 1,500.

ViSQOL and CIR are unavailable in these Stage 2 validation records. The existing direct #185 model predicts spectral magnitudes and cannot be compared on waveform MEL, SI-SDR, or CCPC. Its exact checkpoint comparison is available only at selected shared milestones, not at the 1,500, 3,000, or 6,000 tables above. No training-seed replication, fresh validation panel, perceptual listening study, or Stage 3 real-Vital patch optimization was run. The paired bootstrap describes variation over the observed patch roots only.

## Stage 2 disposition

The saved evidence is sufficient to close Stage 2 as an evidence-limited comparison. SAME-S Residual MLP and Transformer are the only configurations completed to 6,000 updates and they are tied on primary MEL-log1p within the measured uncertainty. No Transformer advantage is established. Stable Audio 3 Medium's generator Transformer merits consideration only if its observed quality tradeoff and XPU cost justify a Stage 3 feasibility study. The partial Small Music generator results do not support advancing that arm. A Stage 3 candidate and decision must be selected explicitly before beginning patch optimization.

## Reproducibility artifacts

- [Per-checkpoint metrics and resource costs](STAGE2_CHECKPOINTS.csv)
- [Paired patch-root bootstrap contrasts](STAGE2_PAIRED_INTERVALS.csv)
- [Per-clip metrics for every saved checkpoint](STAGE2_CASE_METRICS.jsonl)
- [Machine-readable combined summary](STAGE2_SUMMARY.json)
- [MEL-log1p learning curves](STAGE2_MEL_CURVES.svg)
- [Summary script](../scripts/summarize_issue187_stage2.py)

The summary uses the saved validation JSON and arm reports in the experiment output directories. It performs no model inference or training. Bootstrap intervals use 5,000 paired resamples of the 64 patch roots with seed 187, retaining all four clip rows per sampled root. MIDI performances are not resampled, and uncertainty does not include training randomness.

