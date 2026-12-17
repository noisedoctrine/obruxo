# Can a frozen neural model of Vital teach an inverse model to make playable patches?

**Yes, for spectral reconstruction on this control set.** On 32 unseen PresetShare patches playing different MIDI, Pitch-L reduced mean log-mel error by **26.4%** versus predicting the source parameters directly. It won on 22 patches. Its equal-loudness CLAP distance **increased 13.3%**. We have no listener judgments to resolve that disagreement.

**Next decision** — keep the 23-control template fixed and [test the forward model's gradients](#what-should-the-next-surrogate-have-to-prove). Thirteen of 16 trained variants selected their first checkpoint. For Pitch-L, further optimization reduced training loss while reconstruction in Vital deteriorated on the validation panel.

This is a follow-up to [#205](https://github.com/noisedoctrine/obruxo/issues/205). The final trial narrowed the original proposal to nine objective families under three loudness policies and one label baseline. It does not complete the original 32-objective comparison.

## What transferred to a second performance?

Each model heard four seconds of an **unmodified full preset** playing performance A. We decoded the predicted controls once, loaded them into a shared template and played performances A and B through fresh official Vital 1.6.4 instances. We compared each output with the full preset playing that same MIDI. The inverse model never heard B before prediction.

| Finalist | Original-level log-mel ↓ | Equal-level log-mel ↓ | Absolute loudness error (LU) ↓ | Equal-level CLAP distance ↓ |
|---|---:|---:|---:|---:|
| A1, parameter supervision | 0.4101 | 0.1575 | 8.06 | 0.4156 |
| Pitch-L, matched spectrum and pitch class plus level | **0.3017** | **0.1292** | **6.65** | 0.4709 |
| Adaptive-R, six original-level losses | 0.3463 | 0.1407 | 6.72 | **0.3976** |

All columns use performance B. The primary endpoint was original-level mean absolute log-mel error, averaged over stereo and three FFT sizes (1,024, 2,048 and 4,096). Equal-level scores use constant stereo gain per clip to reach −23 LUFS. CLAP distance is one minus cosine similarity. Scores describe acoustic differences. None measures listener preference directly.

![Pitch-L reduces log-mel error, but Adaptive-R has a better mean CLAP score. Intervals show uncertainty across 32 presets.](scores.png)

- **Pitch-L** reduced original-level error by 16.2–33.6% in a paired 95% bootstrap interval. Removing its three largest absolute wins still left a 22.2% reduction. The three seed means were 0.3014, 0.3012 and 0.3024. At equal loudness it won on 24/32 presets, reducing mean log-mel error by 18.0%.
- **Adaptive-R** reduced original-level mean error by 15.5% but won on only 15/32 presets. Removing its three largest wins left 2.7%. Its pitch-class error fell 19.0% versus A1. The smaller improvement in equal-level CLAP distance has an interval spanning zero.
- **Level remains unresolved.** Pitch-L's average loudness advantage disappeared when we removed the three largest loudness wins. No finalist fell below −60 LUFS on B. One Pitch-L render fell below that threshold on A. On B, resampled mono peaks exceeded unity before CLAP conversion in 29/96 Pitch-L outputs versus 3/96 A1 and 7/96 Adaptive-R. Equal-level conversion reduced those counts to 4, 0 and 0. Check conversion and listen before interpreting CLAP differences.

### Does the input recording matter?

In a **post-hoc diagnostic** we kept the Pitch-L checkpoints fixed and paired each correct prediction with one from another preset. Each seed used a different permutation with no self-pairs. Both candidates played the same B against a shared fresh reference. This required another 224 renders. No results fed back into selection.

![Correct Pitch-L predictions reduced error by 39% compared with shuffled predictions and won on 31 of 32 presets.](swap.png)

The correct prediction won on 31/32 presets at original level and 30/32 after matching loudness. Mean reductions were 39.0% and 27.2%. This supports input specificity beyond level alone. It does not establish recovery of the original settings or human preference. The diagnostic reused the 32 test presets.

## Where did training stop helping?

![Pitch-L training loss fell over four rounds while the best validation score occurred at update 48.](learning.png)

Pitch-L's best observed checkpoint used **192 unique training pairs and 48 updates**. Its training objective fell from 0.612 to 0.520 by update 192, while the score on four fixed validation presets rose from 1.929 to 2.247 (lower is better). Training batches changed as the replay buffer filled. The two curves use different losses, examples and scales. This divergence alone cannot distinguish surrogate error, optimizer overshoot, overfitting or noise in a small validation panel. We did not measure update zero or the first 47 updates.

Only the pitch family admitted all three level policies. At round four, the matched-only variant produced 9/18 near-silent validation renders, against 0/18 with the separate level term. This comparison includes four fixed and two rotating presets across three seeds. Only Pitch-L reached the test set, so the final comparison cannot isolate the contribution of pitch class versus explicit level supervision.

## How did we train the models?

- **Inverse model, audio → controls.** Frozen music CLAP produced 16 temporal vectors. We averaged them to 2,048 values, then trained LayerNorm → linear 128 → GELU → LayerNorm → linear 52. The input always used the original level. No MIDI, preset identity or source controls went into the inverse head.
- **Forward surrogate, controls and MIDI → acoustic features.** A separate MLP took 52 expanded control values and 129 MIDI features (16 time bins of note activity, pitch and register information plus tempo). Two 256-unit hidden layers predicted standardized, compact acoustic features. We trained on 2,048 reachable template renders, alternating random configurations and local perturbations of projected presets. Validation used 64 configurations across 16 MIDI excerpts. A second MLP supplied missing matched features and original loudness. We froze both before training the inverse heads.
- **Supervision.** A1 used masked normalized squared error and categorical cross-entropy against projected source controls. Audio objectives took gradients through the frozen predictors, with hard categorical choices and straight-through softmax gradients. We scaled each distance by the training-only median across adjacent pairs, floored at 0.0001. We used CPU medians verified against sorted distances after the XPU reduction returned invalid values on 16/33 earlier scales. See [trial scales](scales.json).
- **Finalists.** Pitch-L combined 25% matched log-mel, 25% matched pitch-class and 50% absolute original LUFS error after scaling. The level training target had a −60 LUFS floor. Adaptive-R used global CLAP, whole-clip RMS, envelope autocorrelation, stereo width, pitch class and log-mel. We weighted each term inversely to its control-gradient RMS relative to the median, clipped the ratios to 0.1–10 and normalized the weights per head.

### Screening and selection

1. **Qualification.** We tested 27 objectives on 12 development presets with four quieter, four similar-level and four louder starts. Each family used original features (R), matched features (M), or matched features plus an explicit level term (L). We required improvements beyond repeat noise and the median of three equal-displacement random edits on ≥4/12 one-step and ≥7/12 ten-step trials. R used original-level log-mel, M and L used matched log-mel. We recorded transfer separately. This asymmetric screen admitted 5/9 R, 9/9 M and 1/9 L objectives. It may have excluded useful models.
2. **Shared training.** The 15 survivors and A1 used seeds 20501–20503, giving 48 independently optimized heads. The full stream supplied 2,304 preset draws and 768 MIDI excerpts. Each round added 192 pairs with batches of 16, a 128-example prefill and replay from up to 48 batches. AdamW used a learning rate of 0.0004. Each objective's three seeds shared a stopping decision. The ceiling was 12 rounds, minimum four, with patience of three rounds and improvement threshold 0.0001.
3. **Checkpointing.** On the four fixed development presets, we minimized mean changed-MIDI matched log-mel divided by 0.1, plus absolute LU error capped at 60 divided by 10, plus five for outputs below −60 LUFS. Two rotating presets supplied diagnostics only. We compared the six best acoustic variants and A1 on 14 other development presets. We locked the top two acoustic models and A1 before testing.
4. **Final evaluation.** The test used 32 presets × two MIDI performances × three seeds × three finalists = 576 comparisons. Preset identity, author and duplicate MIDI patterns were separated across splits. Each candidate produced four-second 44.1 kHz stereo renders. We counted the preset as the independent unit. Seed repeats share a reference.

## Why prioritize the neural surrogate?

A separate [native gradient diagnostic](native.csv) directly edited template controls with the original forward MLP. There was no inverse head in this step. We used 90 starts across 30 development presets, 30 per loudness group, with one mono and one polyphonic performance per preset. Two additional presets were excluded for weak targets. We used ten signed gradient steps of 0.02 in normalized continuous coordinates, retaining discrete choices.

For log-mel alone (A2), **predicted loss fell for 90/90 edits**. Full-resolution log-mel error in Vital fell for **60/90**, and **54/90** beat both unchanged and median random controls. Only **56/90** reduced error on the other MIDI performance. The predicted loss uses sampled coordinates. Native evaluation uses full spectra. This discrepancy mixes approximation error, gradient quality and metric compression.

The multi-resolution STFT objective (A3) led that earlier screen on changed MIDI with 12.4% lower mean log-mel error, yet loudness error rose from 5.45 to 9.44 LU. Its original-level inverse variant stopped at round four and missed the selection shortlist. Direct control optimization and learning an inverse mapping answer different questions.

## What should the next surrogate have to prove?

Build on the [earlier surrogate experiments](../issue187_pretrained_vital_surrogates/REPORT.md). Keep the same control inventory, target clips, MIDI pairs and seeded starts. Use new development families for confirmation and reserve a fresh test set for any tuned successor.

1. **Measure local direction accuracy.** Compare current and candidate surrogates on identical small positive and negative native edits per active control. Compare predicted changes with both the same compact features extracted from Vital and full-resolution native scores. Record sign agreement outside repeat noise, rank correlation and error by module. Enumerate legal discrete alternatives separately, including LFO destinations.
2. **Test whether better gradients transfer.** Measure one- and ten-step improvements against unchanged, matched random and gain-only controls. Report original and matched spectra, LU error, silence and changed-MIDI transfer by starting level. Include settings visited by the inverse heads, where the surrogate may extrapolate.
3. **Confirm downstream value.** Hold Pitch-L, input features and the update budget fixed. Save early checkpoints before 48 updates. Compare predicted and actual error on the same fixed examples over time. Require replicated native gains with no material increase in silence or level error before widening the control surface.

## Shared Vital control scope

Counts below use fields in the [control inventory](controls.csv). Each fixed wavetable, LFO shape and sample asset counts once. Each route has separate source and destination fields. The first source follows the destination choice. The template starts with oscillator 1 and an eight-keyframe Basic Shapes table. All other settings stay at their recorded template values.

| Family | Changeable | Fields | Dense outputs |
|---|---|---:|---:|
| Oscillator | ✅ | 7 / 87 | 15 |
| Filter | ✅ | 3 / 47 | 4 |
| Envelope | ✅ | 4 / 54 | 4 |
| Modulation | ✅ | 3 / 544 | 20 |
| Distortion | ✅ | 2 / 8 | 3 |
| Reverb | ✅ | 2 / 13 | 3 |
| Delay | ✅ | 2 / 12 | 3 |
| Other FX | ❌ | 0 / 64 | 0 |
| Random and macros | ❌ | 0 / 36 | 0 |
| Voice and global | ❌ | 0 / 24 | 0 |
| Wavetables | ❌ | 0 / 3 | 0 |
| LFO shapes | ❌ | 0 / 8 | 0 |
| Sample | ❌ | 0 / 12 | 0 |
| **Total** | | **23 / 912** | **52** |

Fifteen continuous fields use sigmoids. Eight categorical choices use 37 logits. The template disables oscillators 2–3, the sampler and the unmodeled effects. Full source assets, arbitrary modulation wiring and additional oscillators cannot be recovered directly with this head.

## Recheck the numbers

Run `python research/training/reports/issue205_inverse_objectives/verify.py` with Python 3.12 and NumPy. This checks the exported measurements and recomputes paired summaries. Rerendering or training would additionally require the local corpus, experiment code, weights and plugins.

- [Screen and stopping decisions](screen.csv) and [learning curves](rounds.csv) cover every variant in this trial. The screen counts wins on the original performance after one and ten updates, then on the second performance after ten. Blank fields indicate a stage the model did not enter.
- [Test measurements](heldout.csv) include original and matched errors. [Shuffled controls](swap.csv) identify the donor within each seed. Case labels are anonymized. The [native diagnostic](native.csv) uses a separate case namespace and six representative objectives from the earlier screen. A4 is global CLAP, C4 combines log-mel, CLAP and modulation, C8 uses all 26 metrics and D5 combines matched timbre with original RMS.
- [Verification code](verify.py) averages seeds per preset, then compares means as 100 × (1 − candidate / baseline). Intervals use 20,000 paired bootstrap resamples of presets. They exclude training-seed and model-selection uncertainty and are unadjusted for multiple comparisons. Anonymization permuted the row order, so finite bootstrap endpoints can vary slightly from the original figures.
