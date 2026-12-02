# Can audio identify an LFO's destination in Vital?

Frozen CLAP features and a linear classifier identified the added route on **33.7% of 528 clips** from **132 unseen preset families**. Chance was 25%. Cutoff was the clearest result. The evidence supports keeping CLAP as a baseline for single-route recognition. The present readout offers little guidance for building a modulation matrix.

| Audio input to the classifier | Four-way balanced accuracy | 95% family-bootstrap interval |
|---|---:|---:|
| CLAP | 33.7% | 30.7–36.7% |
| LFO-net | 26.9% | 24.8–29.0% |
| Pitch, loudness and brightness trajectories | 26.5% | 24.8–28.2% |
| Mel trajectories | 26.3% | 24.4–28.2% |
| Playback metadata alone | 25.0% | 25.0–25.0% |
| Mel with shuffled training labels | 23.7% | 22.2–25.0% |

Every test family contributed the same MIDI and background under four conditions. The experimental route was off or sent to filter cutoff, oscillator fine tune, or oscillator level. Other routes stayed active. CLAP was selected on 79 validation families after fitting on 311 training families. The selected model beat the simple acoustic features by 7.2 percentage points (paired 95% interval 3.8–10.6). The intervals describe uncertainty across sampled families for these fitted readouts.

## How much did adding a route change the prediction?

The cutoff classifier sometimes guessed cutoff even on the off render. A post hoc paired comparison accounts for that tendency. For each family, compare how often the classifier named a particular destination when that route was present versus when the experimental route was off.

| Destination | Named on its own render | Named on matched off render | Difference in percentage points (95% family interval) |
|---|---:|---:|---:|
| Cutoff | 69/132 | 38/132 | +23.5 (+15.2 to +31.8) |
| Fine tune | 37/132 | 31/132 | +4.5 (−0.8 to +9.8) |
| Oscillator level | 33/132 | 24/132 | +6.8 (0.0 to +13.6) |

The model gave exactly the same answer to all four clips in 56 of the 132 families. Ordered mel features gained 0.9 points over time averages and 3.0 points over shuffled frames. Both paired intervals include zero. The contribution of temporal order within CLAP remains open.

## How sensitive was the audibility estimate?

The planned threshold combined a relative-energy floor with a noise floor estimated from 53 training repeat renders. It classified 47/132 cutoff, 29/132 pitch and 30/132 level interventions as measurable. Only four complete training quartets contributed to the initial depth calibration.

In a post hoc sensitivity check, 17 test families had a direct repeat of their off render. On these same families the pooled threshold flagged 4 cutoff, 5 pitch and 5 level interventions. Substituting four times each patch's own repeat distance, while retaining the relative-energy floor, flagged **15, 13 and 14** respectively. A single repeat per patch gives a noisy estimate. Neither threshold was calibrated to listeners. The claim that most routes were inaudible would go beyond these measurements.

## Transfer and shape

- **More families helped modestly.** Mean CLAP validation accuracy over nested training subsets was 29.0%, 29.4%, 30.2% and 32.3% at 38, 77, 155 and 311 families. The draws share a validation set. Extrapolation to a larger corpus is untested.
- **Changing the LFO shape produced little aggregate shift.** Across 36 families, cutoff/pitch/level recall was 50/39/22% on the original render and 47/42/25% after substitution. These aggregate rates permit individual predictions to change.
- **The extra MIDI performance did not improve the tested combination.** On 35 matched families the sustained-note performance scored 38.6%, the contrasting performance 27.1%, and averaging their classifier scores 32.9%. The classifier had trained on the first performance style.
- **Coarse shape identification was easier than curve reconstruction.** Three-class accuracy was 45.9% against 33.3% chance on 37 families. On 37 substitute curves (25 distinct shapes), the fixed training mean scored 0.1164 MSE, the eight-point readout 0.1245 and the 97-point readout 0.1242. Lower is better. This comparison scores curve coordinates. Audio reconstruction quality of those predictions remains unmeasured.
- **Two simultaneous routes exposed poor edge recall.** Independent detectors trained on single routes returned the exact set on 1/51 renders from 17 families. Per-edge recall was 62% for cutoff, 6% for pitch and 18% for level. This tests direct transfer with the fitted binary decision thresholds. Learning from two-route examples remains open.

## Decision

The next diagnostic should distinguish two explanations for the pitch and level results. A route might produce too little change in the chosen oscillator, or its change might be masked by the unfamiliar background. Use several repeat renders per patch to measure variability, and score the same train/test families using (a) the routed clip alone and (b) the difference from the matched off clip. The paired condition is a diagnostic that uses privileged information. A large paired advantage would justify work on background invariance. Weak results even with the paired input would direct attention to oscillator selection, depth and excitation before increasing model size.

## Execution and reproducibility

The screen yielded 663 eligible families. Complete quartets survived native render checks in 311/398 train, 79/99 validation and 132/166 test families. Across all stages including calibration, 3,928 of 4,884 attempted renders passed. Most rejected renders clipped or had a truncated tail. Estimates apply to families with complete matched renders. The scope is three destinations on the added LFO, with pre-existing patch modulation retained.

[Full probe metrics](metrics.md) · [Per-family predictions](results.json) · [Learning curve](learning-curve.png) · [Selection manifest](manifest.json.gz) · [Render outcomes](renders.jsonl.gz) · [Vital control scope](CONTROL_SCOPE.md)
