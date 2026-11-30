# Issue #187 Stage 3 — Confirmation on 34 unused patch roots

**Keep the direct MLP as the default.** Transformer + SAME-S had a mean MEL-log1p penalty of +0.00022 on the 68 new cases. The upper end of its paired 95% interval was +0.00178, above the predeclared +0.0010 tolerance. It remains the stronger pretrained candidate by mean quality. Residual MLP + SAME-S was faster in 64 of 68 cases and showed larger quality regressions on individual patches.

| Configuration | Mean native MEL-log1p ↓ | Mean shared #185 loss ↓ | MEL improved vs start | Median search + encoding ↓ | P90 search + encoding ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared starting patch | 0.02068 | 1.2267 | — | — | — |
| Direct MLP | **0.00683** | 0.4522 | **63/68** | 0.341 s | 0.485 s |
| Residual MLP + SAME-S | 0.00906 | 0.5181 | 59/68 | **0.237 s** | **0.339 s** |
| Transformer + SAME-S | 0.00705 | **0.4432** | 58/68 | 0.377 s | 0.560 s |

Lower native MEL-log1p means the playable patch's Vital render more closely matches the target's time-varying mel spectrum. All 68 cases from 34 new roots and 24 known MIDI performances completed. Mean MEL fell from initialization by 0.01385 for direct, 0.01162 for residual SAME-S and 0.01363 for Transformer SAME-S. Shared #185 loss improved in 61, 52 and 55 cases, respectively.

![Native Vital reconstruction versus wall time on the 68 confirmation cases](STAGE3_CONFIRMATION_68_ACCURACY_TIME.png)

The plot shows mean loss and median wall time. The vertical bars are the intervals for each arm's mean. The table below uses within-case differences.

## Blind listening on 10 held-out examples

Residual MLP + SAME-S produced the most patches the listener would use with minor edits. It was the only usable option on three examples. The direct MLP was the only usable option on one, both were usable on two, and none of the three candidates was usable on four.

| Configuration | Usable | Chosen closest | Mean native MEL-log1p ↓ | Mean shared #185 loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Direct MLP | 3/10 | 2/10 | **0.00792** | **0.4887** |
| Residual MLP + SAME-S | **5/10** | **4/10** | 0.00896 | 0.6142 |
| Transformer + SAME-S | 0/10 | 1/10 | 0.00873 | 0.5185 |
| No close match | — | 3/10 | — | — |

The listener could mark multiple patches usable and choose the closest even if it still needed substantial work. Each metric's lowest-loss candidate agreed with the listener in five of the seven examples where the listener chose a candidate. Both metrics favored direct MLP on average on these same ten cases. The listening result supports trying Residual MLP + SAME-S as a source of editable starting patches. One listener rating ten cases gives limited evidence for changing the system default.

The panel used seed 187 to draw two cases from each quintile of starting-patch MEL error. It covered ten distinct patch roots, ten distinct MIDI performances and all four MIDI styles, with no selection based on candidate results. The listener heard the target, the shared starting patch and three anonymized candidates in shuffled positions. All clips came from the existing Vital render cache and were checked against their receipts. One common playback gain per example preserved level differences between its five clips. The direct MLP used its 4,000-update checkpoint, and both SAME-S arms used their 6,000-update checkpoints. [Per-example judgments and shuffled assignments](STAGE3_CONFIRMATION_68_LISTENING.csv) · [Control scope](STAGE3_ARCHITECTURE_64.md#vital-control-scope)

## Decision rule

Before rendering began, the confirmation plan set an acceptable mean native MEL-log1p penalty of **+0.0010** for Transformer + SAME-S versus the direct MLP, about 12% of the direct MLP's previous mean. The decision requires the upper bound of the 95% paired MEL interval to be at most +0.0010. A positive lower bound on the paired #185 penalty flags a quality concern on the second metric. Residual SAME-S is evaluated as a speed–quality trade-off using the timing distribution and individual quality regressions.

## Paired results

| Comparison, first minus second | Native MEL difference [95% interval] | First arm lower on MEL | Shared #185 difference [95% interval] | First arm lower on #185 |
| --- | ---: | ---: | ---: | ---: |
| Transformer SAME-S vs direct MLP | +0.00022 [−0.00126, +0.00178] | 36/68 | −0.0090 [−0.1345, +0.1006] | 36/68 |
| Residual SAME-S vs direct MLP | +0.00222 [+0.00022, +0.00500] | 31/68 | +0.0659 [−0.0835, +0.2194] | 29/68 |
| Transformer SAME-S vs residual SAME-S | −0.00201 [−0.00449, −0.00020] | 41/68 | −0.0749 [−0.2116, +0.0219] | 41/68 |

The new-root comparison supports Transformer over residual SAME-S on mean MEL. Against the direct MLP, the Transformer had a smaller point estimate of the MEL penalty than on the 64-case reference panel (+0.00022 versus +0.00090). The #185 interval spans zero. The intervals still allow quality differences that matter for selection. [Per-case wins and all paired results, including wall time](STAGE3_CONFIRMATION_68_PAIRED.csv)

Residual SAME-S cut median and P90 search time by about 30% versus direct. Its two largest MEL regressions were both on root `fresh-095`, across two MIDI performances. All six cases below improved over the shared start with the corresponding SAME-S arm.

| Candidate | Case | Initial MEL | Direct MEL | Candidate MEL | Excess MEL vs direct |
| --- | --- | ---: | ---: | ---: | ---: |
| Residual SAME-S | `fresh-095-1` | 0.05052 | 0.01385 | 0.04115 | +0.02730 |
| Residual SAME-S | `fresh-095-0` | 0.03619 | 0.01582 | 0.03424 | +0.01842 |
| Residual SAME-S | `fresh-046-1` | 0.03562 | 0.00568 | 0.01796 | +0.01228 |
| Transformer SAME-S | `fresh-046-1` | 0.03562 | 0.00568 | 0.01880 | +0.01312 |
| Transformer SAME-S | `fresh-020-0` | 0.01938 | 0.00194 | 0.01078 | +0.00884 |
| Transformer SAME-S | `fresh-042-1` | 0.02432 | 0.00100 | 0.00845 | +0.00745 |

## Execution and reproducibility

The panel contains both held-out MIDI performances for each of the 34 patch roots unused by the [64-case Stage 3 architecture study](STAGE3_ARCHITECTURE_64.md). The 68 new cases use all 24 known MIDI performances across four styles. The confirmation excludes the 64 reference cases. The same performances were available to the reference study, so the independent extension is at the patch-root level.

The direct MLP used its 4,000-update spectral-and-envelope checkpoint. Both SAME-S arms used their 6,000-update checkpoints and optimized latent MSE. All three received each case's same freshly rendered Vital target, shared starting patch and original MIDI. They ranked the same 24 legal categorical candidates, refined the best six for 16 projected Adam steps, and used a learning rate of 0.03 and radius of 0.15 in normalized control space. All optimized patches were rendered through Vital at their original level. [Run script](../scripts/run_issue187_confirmation.py) · [Checkpoint fingerprints](STAGE3_CONFIRMATION_68_SUMMARY.json)

Native MEL-log1p uses the full clip. The shared #185 loss uses the same 16 matched stereo frames at FFT size 2,048. The 95% paired intervals use 10,000 crossed-cluster bootstrap draws over patch roots and MIDI performances within style. Each resampled case retains all three arms. The intervals describe these frozen checkpoints on the held-out known-MIDI panel.

Both latent arms were charged their full SAME-S target-encoding time. Their shared encoder output and existing MIDI cache were reused where available. The direct MLP follows the reference timing convention with spectral target preparation outside its synchronized search timer. The measured optimization times exclude model loading, native rendering and evaluation. The arm order rotates across cases.

The codec exposes 13 continuous controls to Adam and eight categorical controls to the legal search. All three configurations receive the same 33 input slots. [Per-configuration control scope](STAGE3_ARCHITECTURE_64.md#vital-control-scope) · [Exact Vital fields](../data/issue173_surrogate_model_selection_controls.jsonl.gz)

The worker finished in 5 minutes 28 seconds, including checkpoint loading, and all 340 new Vital renders matched their receipts. Raw renders, receipts and timing records are in `tmp/stage3-confirmation-68`. The [analysis script](../scripts/summarize_issue187_architecture.py) verifies the native audio and regenerates the published data and scatterplot. [Per-case measurements](STAGE3_CONFIRMATION_68_CASES.csv) · [Paired intervals and wins](STAGE3_CONFIRMATION_68_PAIRED.csv)
