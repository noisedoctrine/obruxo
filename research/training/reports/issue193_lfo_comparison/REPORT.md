# Editable LFO shape comparison

On **18 held-out controlled Vital patches**, the codebook changed recovered modulation by **-8.5 points (seed 193) and +8.5 points (seed 733)** versus the direct grid. The best learned run recovered **1.2%** of the error caused by muting the LFO, and both heads estimated one known filter LFO. The earlier DDSP checkpoint scored filter correlation **0.691** under the reused evaluator.

## Native Vital

The recovery percentage is the fraction of changed-MIDI stereo MEL error removed relative to muting only the known filter route. The oracle rows store a supplied true shape. A prediction gap compares each model with the true shape encoded in its own representation. All predictions use the same untouched audio input and the same MIDI, LFO rate, phase and route depth.

| Arm | Paired recovery ↑ | Gap to own oracle ↓ | Recovery with failures ↑ | Curve MAE ↓ | Accepted renders |
|---|---:|---:|---:|---:|---:|
| grid:193 | -1.6% | 81.7 pp | -1.6% | 0.3030 | 36 / 36 |
| grid:733 | -7.3% | 87.5 pp | -7.3% | 0.3176 | 36 / 36 |
| code:193 | -10.0% | 73.6 pp | -10.0% | 0.3899 | 36 / 36 |
| code:733 | 1.2% | 62.4 pp | 1.2% | 0.3722 | 36 / 36 |
| true_grid | 80.2% | — | 80.2% | — | 36 / 36 |
| true_code | 63.5% | — | 63.5% | — | 36 / 36 |

A predictor that always returned the mean training curve scored **0.1188 validation MSE** across 14 presets. The lowest MSE among the four saved heads was **0.1336**. All four runs ended with lower training error and higher validation error than at initialization. The first checkpoint eligible for selection came at update 80. [Training and validation from initialization](native-validation-audit.png) · [Replay measurements](native-validation-audit.json)

The primary comparison uses 36 matched audible transfer views. That panel requires both oracles and all four predictions to render successfully. The all-view sensitivity column uses the same failure penalty as PR #194, max(0.003, twice the matched muted error).

- Codebook minus grid, seed 193. -8.5 points, with paired 95% preset-family interval [-32.1, +12.6]. The difference in gaps to the respective oracles was -8.2 points [-32.6, +16.7].
- Codebook minus grid, seed 733. +8.5 points, with paired 95% preset-family interval [-10.2, +26.4]. The difference in gaps to the respective oracles was -25.1 points [-47.0, -5.2].

The Vital audio comparison is inconclusive between the two heads. The grid remains the baseline for testing a better predictor because it preserves more of the supplied modulation and avoids introducing another approximation. The codebook's smaller oracle gap can also reflect its lower starting reference.

The untouched PR #194 retest has 4 presets and 8 matched audible transfer views. grid:193 -72.8%, grid:733 -50.7%, code:193 -3.2%, code:733 -17.7%, true_grid 48.0%, true_code 28.5%. This is an exploratory transfer check.

## DDSP on the original held-out curves

| Arm | Filter correlation ↑ | Curve MAE ↓ | MAE above own oracle ↓ | Multi-resolution STFT loss ↓ |
|---|---:|---:|---:|---:|
| code:193 | 0.353 | 0.2635 | 0.2299 | 1.6438 |
| code:733 | 0.191 | 0.2630 | 0.2294 | 1.6256 |
| code_oracle | 0.971 | 0.0336 | — | 1.4266 |
| grid:193 | 0.659 | 0.1764 | 0.1746 | 1.3524 |
| grid:733 | 0.664 | 0.1733 | 0.1716 | 1.3562 |
| grid_oracle | 0.995 | 0.0017 | — | 1.4116 |
| published_reproduction | 0.691 | 0.1708 | — | 1.3504 |
| shuffled_target | 0.027 | 0.3808 | — | 1.9707 |
| time:193 | -0.001 | 0.3093 | — | 1.8227 |
| time:733 | 0.005 | 0.3093 | — | 1.8363 |

- Codebook minus grid correlation, seed 193. -0.307 with 95% target-curve-bootstrap interval [-0.341, -0.273]. The difference in MAE above the respective oracles was +0.0553 [+0.0423, +0.0675].
- Codebook minus grid correlation, seed 733. -0.474 with 95% target-curve-bootstrap interval [-0.555, -0.399]. The difference in MAE above the respective oracles was +0.0579 [+0.0448, +0.0714].

The 1,024 clips contain 52 distinct target curves. The original model is a frozen reference. The three matched heads use cached features from that same checkpoint, with the wavetable and amplitude outputs held at its predictions. All trainable DDSP heads use audio loss. The native heads share the same 97 original curve targets and curve MSE. Hard code selection is used for inference. The oracle gaps describe prediction at this training budget against one encoding of the supplied shape. A data-efficiency comparison would require matched runs at several training set sizes.

## Dataset and reproducibility

### Exploratory probes

- A same-performance render check attempted 30 training and development families. All conditions rendered for 26. Muting the route cleared the repeat-noise and relative-energy threshold in 20 of those families, and reversing the grid curve cleared it in 18. These numbers measure changes in the input window. [Per-family measurements](input-probes.json)
- Cheap frozen-feature readouts on one clip per family failed to beat the mean target shape in five-fold cross-validation across 126 training families. The 14-family validation panel sometimes favored a regularized readout, including the one that used only playback context. It does not establish an audio benefit. [Readout metrics](feature-probes.json)
- Issue #195 follows up with controlled route presence and destination classification across a larger set of backgrounds. [Probe plan](../ISSUE195_MODULATION_PROBES.md)

| Native cohort | Preset roots | Input examples | Routed and audible test roots |
|---|---:|---:|---:|
| train | 126 | 239 | — |
| dev | 14 | 14 | 12 |
| test | 18 | 18 | 18 |
| untouched | 4 | 4 | 4 |

The controlled settings add one LFO-to-filter route to held-out corpus backgrounds. The original filter route is used in the untouched retest. Native feature conditioning includes the known playback and route settings. The DDSP curves are evaluated on their original time axis.

The shared training budget was charged **85.1 minutes**.

Windows standby interrupted the DDSP runs. Scoring uses the saved best development states. The budget charges a conservative 85.0-minute upper bound for DDSP training from the power-event timestamps. Native training resumed with a clock that excludes standby time. [Interruption and budget receipt](recovery.json)

Stars mark the development-selected checkpoint for each arm and seed. Solid and dashed lines distinguish the two seeds.

![Matched validation curves](validation.png)

[Per-clip measurements](results.json.gz) · [Control scope](CONTROL_SCOPE.md) · [Machine-readable controls](controls.jsonl.gz)
