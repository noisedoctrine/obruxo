# Issue 187 — Stage 2 results

## Research question and findings

Can a small adapter turn Vital patch controls and MIDI into audio that matches the actual Vital recording? On the shared 256-clip validation panel, both SAME-S arms completed 6,000 updates and achieved MEL-log1p 0.00879 (Residual MLP) and 0.00878 (Transformer). A targeted CIR check at 5,500 updates found that the Residual MLP + SAME-S had lower timbre similarity than Residual MLP + SAME-L by 0.0304 cosine [95% patch-root interval −0.0522, −0.0117], even though their MEL-log1p scores were nearly tied. This matches the Stage 1 ordering and suggests SAME-S's poorer CIR timbre preservation carries into adapter-predicted audio on this panel. At matched checkpoints, the Transformer improved the SAME-L adapter at 1,500 updates, but the small difference reversed at 3,000. The Stable Audio 3 Medium generator Transformer was better than its MLP at 3,000 updates. Stable Audio 3 Small Music adapters had very high reconstruction error at 1,500 updates and were stopped at the requested partial budgets.

SAME-S has the lowest completed Stage 2 MEL-log1p and XPU memory, with its two backbones effectively tied at 6,000 updates. The targeted CIR comparison finds lower predicted-audio timbre similarity for SAME-S than SAME-L at 5,500 updates, so SAME-S is not the winner on every quality measure. The evidence does not show that the Transformer consistently improves on the parameter-matched MLP. The Stable Audio 3 Medium generator Transformer is promising at 3,000, but its comparison is shorter and its stereo phase agreement is lower than the MLP's. No arm was evaluated through Stage 3 patch optimization, so a Stage 3 surrogate has not been selected.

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

### Targeted CIR/CLAP evaluation at 3,000 updates — blocked

The requested CIR and CLAP comparison cannot be completed from the available artifacts: the four 3,000-update predicted waveform sets and the two Stage 1 true-latent reconstruction sets are not present in the checked experiment output directories. No CIR or CLAP inference was run, and no encoder rankings or agreement claim can be made for these conditions. The existing per-case Stage 2 records do contain MEL-log1p for all four requested 3,000-update arms, so the following is context only; lower MEL-log1p is better.

| Configuration | MEL-log1p ↓ (valid / 256) |
|---|---:|
| Residual MLP + SAME-L | 0.009034 (256 / 256) |
| Transformer + SAME-L | 0.009235 (256 / 256) |
| Residual MLP + SAME-S | 0.009167 (256 / 256) |
| Transformer + SAME-S | 0.009694 (256 / 256) |

Paired patch-root bootstrap contrasts (64 roots, 5,000 resamples, seed 187) show lower MEL error for SAME-L than SAME-S with either backbone: Residual MLP, SAME-S minus SAME-L +0.000133 [95% CI +0.000001 to +0.000259]; Transformer, +0.000459 [+0.000059 to +0.000934]. The MLP point estimate is also lower than the Transformer for each codec, but both intervals include zero: SAME-L, MLP minus Transformer −0.000201 [−0.000521 to +0.000056]; SAME-S, −0.000527 [−0.001323 to +0.000113]. These existing MEL scores cannot establish whether CIR or CLAP agrees. Do not compare absolute cosine values across CIR and CLAP as if they shared a scale.

The missing-artifact check covered the Stage 2 output directories in the original experiment and PR worktrees and the primary checkout's training output directory. The original experiment and PR worktree output folders contained only their `.gitignore`; the primary training output directory had no Issue 187 run directory. A machine-readable blocker and the available MEL contrasts are recorded in [the targeted evaluation status](STAGE2_CIR_CLAP_3000_STATUS.json). Resume the evaluation only when the saved predicted and Stage 1 reconstruction waveforms for the shared 256-clip panel are available.

### SAME-S at 6,000 updates

| Configuration | MEL-log1p ↓ | #185 spectral loss ↓ | CCPC ↑ (%) | SI-SDR ↑ (dB) | Peak XPU memory (GiB) |
|---|---:|---:|---:|---:|---:|
| Residual MLP + SAME-S | 0.008789 | **0.603514** | **64.33** | **−36.96** | 0.47 |
| Transformer + SAME-S | **0.008780** | 0.609930 | 62.35 | −37.55 | 0.47 |

The 6,000-update MEL difference is negligible: MLP-minus-Transformer +0.000009 [−0.000264, +0.000297]. The MLP has lower spectral error and higher CCPC and SI-SDR at this checkpoint. The bootstrap interval is over the 64 sampled patch roots, not training seeds or new presets and performances.

### Targeted timbre comparison: CIR at 5,500 updates

Does SAME-S's lower Stage 1 CIR score also appear when the Stage 2 adapters predict audio? Yes for these two Residual MLP arms on the same 256-clip panel. CIR cosine compares the official locked CIR AST clip embeddings of each prediction and its matched Vital reference; higher is more similar.

| Configuration | Stage 1 true-latent reconstruction CIR ↑ | Stage 2 predicted-audio CIR ↑ (valid / 256) | Stage 2 MEL-log1p ↓ |
|---|---:|---:|---:|
| Residual MLP + SAME-L | 0.5863 [0.5567, 0.6191] | 0.1728 (256 / 256) | 0.009033 |
| Residual MLP + SAME-S | 0.4464 [0.4153, 0.4811] | 0.1424 (256 / 256) | **0.009001** |

The Stage 2 paired difference (SAME-S minus SAME-L) is **−0.0304** CIR cosine [95% patch-root bootstrap interval **−0.0522 to −0.0117**], over 64 matched Vital patch roots and 256 matched clips. Stage 1's SAME-L baseline is the selected embedded autoencoder decoder; both Stage 1 scores are existing true-latent reconstructions. The intervals shown there are also patch-root clustered. Stage 2 MEL differs by only −0.000032 for SAME-S, so MEL alone would not reveal this CIR timbre gap. Both Stage 2 CIR means are much lower than their Stage 1 codec-reconstruction scores: predicting decoder latents adds a substantial timbre mismatch for both arms. The between-arm difference supports persistence of SAME-S's Stage 1 CIR disadvantage, but is limited to one adapter architecture, one checkpoint, one validation panel and no training-seed replication.

The locked CIR reference embeddings were reused across the two configurations. Scoring used the existing saved predicted waveforms and Stage 1 reference audio, the pinned CIR AST checkpoint, and its unchanged mono/resample/feature-extraction path. No training, Vital rendering or other metric rescoring was performed.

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

The targeted CIR result covers only Residual MLP + SAME-L and Residual MLP + SAME-S at 5,500 updates; other Stage 2 arms and checkpoints remain unscored on CIR. ViSQOL is unavailable in these Stage 2 validation records. The existing direct #185 model predicts spectral magnitudes and cannot be compared on waveform MEL, SI-SDR, or CCPC. Its exact checkpoint comparison is available only at selected shared milestones, not at the 1,500, 3,000, or 6,000 tables above. No training-seed replication, fresh validation panel, perceptual listening study, or Stage 3 real-Vital patch optimization was run. The paired bootstrap describes variation over the observed patch roots only.

## Stage 2 disposition

The saved evidence is sufficient to close Stage 2 as an evidence-limited comparison. SAME-S Residual MLP and Transformer are the only configurations completed to 6,000 updates and they are tied on primary MEL-log1p within the measured uncertainty; at the targeted 5,500 checkpoint, SAME-S has slightly lower MEL but lower CIR than SAME-L (paired 95% patch-root interval excludes zero). This is a metric tradeoff rather than a general SAME-S win. No Transformer advantage is established. Stable Audio 3 Medium's generator Transformer merits consideration only if its observed quality tradeoff and XPU cost justify a Stage 3 feasibility study. The partial Small Music generator results do not support advancing that arm. A Stage 3 candidate and decision must be selected explicitly before beginning patch optimization.

## Reproducibility artifacts

- [Per-checkpoint metrics and resource costs](STAGE2_CHECKPOINTS.csv)
- [Paired patch-root bootstrap contrasts](STAGE2_PAIRED_INTERVALS.csv)
- [Per-clip metrics for every saved checkpoint](STAGE2_CASE_METRICS.jsonl)
- [Machine-readable combined summary](STAGE2_SUMMARY.json)
- [Targeted CIR comparison with Stage 1 and MEL context](STAGE2_CIR_COMPARISON.json)
- [Per-case CIR scores for both requested arms](STAGE2_CIR_CASE_METRICS.csv)
- [MEL-log1p learning curves](STAGE2_MEL_CURVES.svg)
- [Summary script](../scripts/summarize_issue187_stage2.py)
- [Locked CIR scoring script](../scripts/score_issue187_cir.py) · [CIR comparison summarizer](../scripts/summarize_issue187_stage2_cir.py)

The summary uses the saved validation JSON and arm reports in the experiment output directories. It performs no model inference or training. Bootstrap intervals use 5,000 paired resamples of the 64 patch roots with seed 187, retaining all four clip rows per sampled root. MIDI performances are not resampled, and uncertainty does not include training randomness.

