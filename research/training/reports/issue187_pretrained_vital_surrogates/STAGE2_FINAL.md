# Issue #187 — Stage 2: pretrained Vital surrogates

[Research overview](REPORT.md) · [Stage 1: frozen codecs](STAGE1_INTERIM.md) · [Technical methodology](STAGE2_PREPARATION.md)

## Primary question: can pretrained audio models improve the Vital forward surrogate?

Stage 2 trains small adapters to predict the sound of a known patch playing known MIDI. Direct decoder adapters achieve competitive MEL scores across SAME-L and SAME-S, but the existing magnitude-predicting MLP (#185) still has lower error on the common spectral metric. Adding a frozen diffusion generator has not improved accuracy enough to justify its cost. The Transformer learns more efficiently per update across the four tested model families, but SAME-S MLP reaches comparable final accuracy in 43% less measured training time.

### Experimental design

| Component | Direct decoder path | Generator conditioning path |
|---|---|---|
| X | Patch controls and MIDI | Patch controls, MIDI; noisy target latents and timestep during training |
| Training Y | Cached audio-derived codec latents | Native flow velocity (noise minus clean scaled latent) |
| Architecture | Adapter → frozen SAME decoder (decoder used for validation) | Adapter → frozen Stable Audio DiT → SAME decoder |
| Training objective | Latent MSE | Rectified-flow velocity MSE |
| Evaluation Y | Original native Vital audio | Original native Vital audio |
| Primary metric | Full-clip MEL-log1p ↓ | Full-clip MEL-log1p ↓ |
| Inference | One latent prediction and decode | Eight-step seeded pingpong sampler and decode |

The adapters share 33 expanded patch features (13 continuous, 20 categorical from 21 actual controls), 768D frozen SpanSynth-Edit MIDI features, 768D causal MIDI history (two-second half-life), and three timing features. Projections are summed at width 64. Both backbones have two blocks and exactly 81,920 backbone matrix weights; the MLP uses GELU FFNs (width 320), the Transformer uses four-head self-attention and SwiGLU (width 128). Total trainable parameters: 200,704 vs 201,152 for decoder paths and 233,984 vs 234,432 for generator paths. Only adapter weights are optimized; no Vital controls are predicted or edited in Stage 2. The same fixed controls and MIDI are inputs across arms. See [architecture, source receipts and qualification](STAGE2_PREPARATION.md) for details.

Training uses 2,046 pairs from 512 roots; validation uses the same 256 clips (64 roots, 16 MIDI performances). Training losses are not directly comparable across paths. All acoustic metrics compare the prediction with actual Vital recordings, not with the codec's reconstruction.

### Main results at matched checkpoints

| Trainable adapter + frozen downstream model | MEL ↓ at 1,500 | MEL ↓ at 3,000 | Last validated update | Peak XPU GiB |
|---|---:|---:|---:|---:|
| Residual MLP + SAME-L | 0.010354 | **0.009034** | 5,500 | 3.36 |
| Transformer + SAME-L | 0.009409 | 0.009235 | 3,000 | 3.36 |
| Residual MLP + SAME-S | 0.010273 | 0.009167 | 6,000 | 0.47 |
| Transformer + SAME-S | **0.009407** | 0.009694 | 6,000 | 0.47 |
| Residual MLP + Stable Audio 3 Medium | 0.010255 | 0.010560 | 3,000 | 6.08 |
| Transformer + Stable Audio 3 Medium | 0.010295 | 0.009575 | 3,000 | 6.08 |
| Residual MLP + Stable Audio 3 Small Music | 0.558592 | — | 2,500 | 1.33 |
| Transformer + Stable Audio 3 Small Music | 0.480969 | — | 1,500 | 1.33 |

SAME-L means Medium's embedded decoder. Stable Audio 3 Medium includes its DiT and that same decoder; Small Music includes its DiT and SAME-S. Dashes denote unrun checkpoints, not failures or zero scores. The MLP + SAME-L also has an unvalidated 5,800-update checkpoint.

## How do quality and training time compare?

The checkpointed `train_seconds` counter sums measured 100-update training blocks. It excludes validation, initialization and checkpoint-save time; it is training-only wall time, not the worker's total elapsed time. The zoomed plots below show nonzero checkpoints of the six viable arms on a logarithmic time axis and linear error axes. Small Music and zero-update checkpoints are excluded only from these views because their much higher errors obscure the differences. The [full MEL plot](STAGE2_MEL_VS_TRAINING_TIME.svg) and [full spectral plot](STAGE2_SPECTRAL_VS_TRAINING_TIME.svg) retain all 69 checkpoints across eight arms.

### SAME-S continuation to 12,000 updates

Both SAME-S adapters were resumed from their existing 6,000-update checkpoints and continued for 6,000 updates in matched 500-update rounds. Validation reused the same 256 native clips (64 patch roots × 16 MIDI performances). MEL and shared #185 spectral loss changed only slightly: Residual MLP improved by 0.000068 MEL and 0.00956 spectral loss; Transformer improved by 0.000102 MEL and 0.01125 spectral loss. At 12,000, Transformer had the lower MEL (0.008678), while Residual MLP retained the lower shared spectral loss (0.593959). This is forward-validation evidence only; the 12,000-update checkpoints were not tested in patch inversion, so it does not establish improved Vital patch recovery.

| SAME-S adapter | 6,000 MEL | 12,000 MEL | 6,000 #185 loss | 12,000 #185 loss | Additional elapsed time |
|---|---:|---:|---:|---:|---:|
| Residual MLP | 0.008789 | 0.008721 | 0.603514 | **0.593959** | 30m 22s |
| Transformer | 0.008780 | **0.008678** | 0.609930 | 0.598675 | 40m 42s |

![Training and validation curves through 12,000 updates](STAGE2_CONTINUATION_12000_CURVES.png)

Training values are 100-update block means; validation is every 500 updates on the same clips. The vertical line marks the original 6,000-update checkpoints. [Curve data](STAGE2_CONTINUATION_12000_CURVES.csv) · [Continuation runner](../scripts/continue_issue187_same_s.py)

![MEL-log1p against cumulative training time](STAGE2_MEL_VS_TRAINING_TIME_ZOOM.svg)

![#185 spectral loss against cumulative training time](STAGE2_SPECTRAL_VS_TRAINING_TIME_ZOOM.svg)

![MEL and spectral loss at a 20-minute training budget](STAGE2_MEL_VS_SPECTRAL_20MIN.svg)

At 20 minutes, the MLP + SAME-S has reached 6,000 updates (MEL 0.008789; spectral loss 0.603514), compared with 3,500 updates for Transformer + SAME-S (0.009115; 0.605938). The MLP is numerically better on both metrics. MLP + SAME-L reaches 3,000 updates with the lowest spectral loss (0.592056), while Transformer + SAME-L ended at 3,000 updates (MEL 0.009235; spectral loss 0.611694). No generator arm has a nonzero validated checkpoint within 20 minutes. The budget is illustrative, not an independently established optimum; each point is the latest measured checkpoint within the budget, not a best-score selection or an interpolated score.

For completeness, the original [all-eight-arm scatter](STAGE2_MEL_VS_SPECTRAL_COMMON_TIME.svg) uses a common measured-time budget of **7 h 12 min 11 s**. This is the slowest first nonzero validation checkpoint across the eight arms (Transformer + Stable Audio 3 Small Music at 500 updates); each point is that arm's latest validated checkpoint at or below the budget. Some runs ended earlier, so their last measured checkpoint remains the point—no metrics are interpolated or extrapolated.

| Latest validated checkpoint within 7 h 12 min 11 s | Training time | Updates | MEL-log1p ↓ | #185 spectral loss ↓ |
|---|---:|---:|---:|---:|
| Residual MLP + SAME-L | 36m 27s | 5,500 | 0.009033 | 0.591048 |
| Transformer + SAME-L | 10m 07s | 3,000 | 0.009235 | 0.611694 |
| Residual MLP + Stable Audio 3 Medium | 6h 38m 05s | 3,000 | 0.010560 | 0.704397 |
| Transformer + Stable Audio 3 Medium | 5h 08m 39s | 3,000 | 0.009575 | 0.621597 |
| Residual MLP + SAME-S | 19m 17s | 6,000 | 0.008789 | 0.603514 |
| Transformer + SAME-S | 33m 58s | 6,000 | **0.008780** | 0.609930 |
| Residual MLP + Stable Audio 3 Small Music | 2h 03m 50s | 2,500 | 0.595622 | 43.029761 |
| Transformer + Stable Audio 3 Small Music | 7h 12m 11s | 500 | 0.588248 | 40.394450 |

The two SAME-S arms reached 6,000 updates in 19m 17s (MLP) and 33m 58s (Transformer). Their MEL scores are effectively tied (Transformer lower by 0.0000095); the MLP's #185 loss is lower by 0.006416. On this run, the MLP reached comparable final validation quality in 43% less training time (about 14m 40s less). This favors MLP + SAME-S when training wall time is the bottleneck, despite the Transformer learning faster per update. It describes these single-seed runs and does not establish a general speed or quality advantage. The Medium generator arms required roughly five to seven hours for 3,000 updates, while direct decoder adapters required minutes for thousands of updates.

The source CSV records the exact checkpoint update, `train_seconds`, both metrics, valid clip count, and codec revision. The extraction validates each arm JSON metric against the saved checkpoint and matching validation file. The plots can be regenerated from the CSV with [the plotting script](../scripts/plot_issue187_stage2_training_time.py); the underlying time extraction is in [the checkpoint extraction script](../scripts/extract_issue187_stage2_training_time.py). [Download the checkpoint-level CSV](STAGE2_TRAINING_TIME.csv).

## Does a pretrained surrogate beat the existing direct MLP?

![Shared spectral loss at matched updates](STAGE2_BASELINE_SPECTRAL.svg)

The existing #185 direct MLP predicts stereo magnitude spectra, so waveform MEL, CIR, SI-SDR and CCPC cannot be compared directly. The common #185 loss uses equal-weight spectral convergence and log-magnitude MAE at the same sampled FFT frames. The best pretrained arm is chosen separately at each shared checkpoint.

At every shared milestone the direct MLP has lower spectral error. At 4,000 updates, its 0.5416 is better than the best pretrained result, 0.5894 (Residual MLP + SAME-S), by 8.8% relative to the direct MLP's error. This is a meaningful comparison of the trained systems, not an isolated architecture comparison: #185 optimizes a spectral objective, whereas these adapters optimize latent or flow targets. Forward error also does not establish which system provides better patch gradients.

[Direct MLP report](../issue185_direct_flow_mlp/REPORT.md)

## Which adapter learns more efficiently?

![Transformer relative MEL error reduction at every shared checkpoint](STAGE2_ADAPTER_ADVANTAGE.svg)

Positive values indicate lower error for the Transformer at the same number of optimizer updates. Across nonzero matched checkpoints the Transformer wins 23 of 27: SAME-L 5/6; SAME-S 10/12; Stable Audio 3 Medium 5/6; Stable Audio 3 Small Music 3/3.

The two decoder families show the same early pattern: the Transformer wins all five checkpoints from 500 to 2,500. At 1,500 the MEL reductions are 9.1% for SAME-L and 8.4% for SAME-S (paired MLP-minus-Transformer differences +0.000944 [0.000613, 0.001292] and +0.000866 [0.000475, 0.001268]). The MLP leads at 3,000 in both families, but both intervals include zero. Medium's generator Transformer is 9.3% better at 3,000 (paired difference +0.000985 [0.000556, 0.001468]). Small Music favors the Transformer numerically at all shared nonzero checkpoints, but both arms have very poor absolute accuracy.

By 6,000 the SAME-S MLP and Transformer are tied on MEL (0.008789 vs 0.008780; MLP-minus-Transformer +0.000009 [−0.000264, +0.000297]). At that point the MLP has slightly lower shared spectral loss (0.603514 vs 0.609930), STFT-log1p (0.006861 vs 0.007222), higher CCPC (64.33% vs 62.35%) and SI-SDR (−36.96 vs −37.55 dB).

The broader evidence favors Transformer learning efficiency per update, not necessarily per second or at convergence. The checkpoints are correlated observations from single-seed runs, not independent replications. The measured time comparison instead favors the SAME-S MLP as a practical candidate; the experiment does not establish better inverse-synthesis gradients. Both receive rich temporal input, and the MLP spends more of its equal parameter budget on feedforward transformations; these are plausible explanations for the narrowing gap, not tested causes.

[Full learning curves](STAGE2_MEL_CURVES.svg) · [Checkpoint data](STAGE2_CHECKPOINTS.csv)

## Which codec produces the better surrogate?

SAME-S reaches nearly the same MEL error as SAME-L and is substantially faster in measured forward passes: at 2,500 updates, latency is 68/83 ms per clip for SAME-S MLP/Transformer versus 1,241/966 ms for SAME-L. These are forward-only validation timings, not complete optimization times. Peak XPU memory is also lower (0.47 GiB versus 3.36 GiB). At matched MLP checkpoints of 4,000, 5,000 and 5,500, SAME-S scores 0.009071, 0.008769 and 0.009001, against SAME-L's 0.009075, 0.009001 and 0.009033. The stronger true-latent reconstruction quality of SAME-L does not translate into a clear late-training MEL advantage.

| Codec | Stage 1 MEL (actual latents) | Stage 2 MEL (predicted latents, MLP at 5,500) |
|---|---:|---:|
| SAME-L embedded | 0.002504 | 0.009033 |
| SAME-S | 0.003515 | 0.009001 |

The large gap indicates room to improve prediction, not a mathematical lower bound or proof that one codec's latents are easier to predict.

### Do CIR and CLAP agree with MEL?

The learned metrics compare the cosine similarity of frozen embeddings of predicted and reference recordings. CIR is trained for instrument identity; CLAP Music for audio-text alignment. Both have retrieval evidence in OBRUXO, but neither is validated as a perceptual reconstruction metric or inverse-synthesis objective. Their absolute cosine scales are not comparable.

| Configuration at 3,000 | MEL ↓ | CIR ↑ | CLAP ↑ |
|---|---:|---:|---:|
| Residual MLP + SAME-L | **0.009034** | 0.1585 | 0.4321 |
| Transformer + SAME-L | 0.009235 | **0.1635** | 0.4521 |
| Residual MLP + SAME-S | 0.009167 | 0.1294 | 0.4706 |
| Transformer + SAME-S | 0.009694 | 0.1417 | **0.4767** |

All 256 cases are valid for each encoder and arm. Codec contrasts are SAME-S minus SAME-L; adapter contrasts are Transformer minus MLP. Positive means worse MEL but better embedding similarity.

| Comparison | MEL-log1p difference [95% CI] | CIR difference [95% CI] | CLAP difference [95% CI] |
|---|---:|---:|---:|
| Codec · Residual MLP | +0.000133 [+0.000001, +0.000259] | −0.029076 [−0.046876, −0.010986] | +0.038577 [+0.026515, +0.050797] |
| Codec · Transformer | +0.000459 [+0.000059, +0.000934] | −0.021861 [−0.044385, −0.003124] | +0.024601 [+0.013042, +0.035867] |
| Adapter · SAME-L | +0.000201 [−0.000056, +0.000521] | +0.005007 [−0.012591, +0.025913] | +0.020059 [+0.000217, +0.040375] |
| Adapter · SAME-S | +0.000527 [−0.000113, +0.001323] | +0.012222 [−0.003748, +0.030787] | +0.006083 [−0.009088, +0.022389] |

CIR and MEL favor SAME-L at 3,000, whereas CLAP favors SAME-S; all codec intervals exclude zero, though the MLP MEL interval only just does. Both embedding encoders favor Transformer in point estimates, but only its CLAP advantage with SAME-L has an interval excluding zero. MEL favors MLP numerically at this checkpoint.

| Reconstruction/prediction | SAME-L CIR ↑ | SAME-S CIR ↑ | SAME-L CLAP ↑ | SAME-S CLAP ↑ |
|---|---:|---:|---:|---:|
| Stage 1 true latents | 0.5863 | 0.4464 | 0.7215 | 0.6445 |
| Stage 2 MLP, 5,500 | 0.1728 | 0.1424 | — | — |

At 5,500 the paired SAME-S minus SAME-L CIR difference is −0.0304 [−0.0522, −0.0117], despite nearly identical MEL. Stage 1 CLAP favors SAME-L by +0.0771 [0.0631, 0.0911], but its Stage 2 ranking reverses at 3,000. Both learned measures drop from Stage 1 to Stage 2. This supports a distinction between codec quality and predicted audio quality; neither encoder resolves which prediction sounds more similar to a listener.

The follow-ups reuse saved waveforms and locked CIR/CLAP checkpoints, mono mixing and resampling (16/48 kHz respectively), no gain normalization, with reference embeddings reused within each encoder. No training or Vital rendering was done for these follow-ups. [3,000-update results](STAGE2_CIR_CLAP_3000.json) · [Per-case results](STAGE2_CIR_CLAP_3000_CASES.csv) · [5,500-update CIR results](STAGE2_CIR_COMPARISON.json) · [Per-case CIR](STAGE2_CIR_CASE_METRICS.csv).

## Does the pretrained diffusion generator help?

At 3,000 the direct SAME-L MLP beats both Medium generator arms in MEL; the generator Transformer is not clearly worse than the direct SAME-L Transformer (difference +0.000340 [−0.000225, +0.000949]), but offers no demonstrated improvement. Medium requires roughly 1.8 times the peak memory of the direct SAME-L decoder. Small Music has around 50 times the direct SAME-S MEL error at 1,500; its root cause is unknown. Both Small Music backbones passed native flow-objective training smoke tests but failed sampler backward with NaN conditioning gradients. Medium sampler backward has not been established. Direct prediction is the better-supported path for Stage 3.

## Conclusion and limits

Stage 2 is complete to the recorded budgets. The pretrained systems have not beaten the existing direct spectral MLP on its common metric. SAME-S offers the clearest forward-latency advantage; SAME-L's CIR advantage conflicts with CLAP. With wall time prioritized over update count, Residual MLP + SAME-S is the provisional practical candidate for Stage 3: essentially tied final MEL, lower shared spectral loss and 43% less measured training time than Transformer + SAME-S. The Transformer retains an advantage per update and in embedding point estimates. This is not an approved selection; full patch-optimization time and native reconstruction accuracy must be measured in Stage 3. No more Stage 2 training is proposed.

Stage 3 must test whether gradients correspond to real changes in Vital audio and whether optimization produces better playable patches than #173. Forward scores alone cannot answer that question. Receipt-compatible baseline native audio remains a comparability blocker; no Stage 3 run or final selection has occurred.

## Reproducibility

The paired intervals use 5,000 bootstrap resamples of 64 patch roots (seed 187), retaining all matched clips per root. They condition on the fixed MIDI panel and exclude training-seed and new-panel uncertainty. ViSQOL is unavailable. SI-SDR measures waveform fidelity after fitted gain, and CCPC measures stereo phase coherence; neither is a perceptual patch-selection objective. No human listening ratings are available.

[All checkpoint metrics](STAGE2_CHECKPOINTS.csv) · [Paired intervals](STAGE2_PAIRED_INTERVALS.csv) · [Per-clip metrics](STAGE2_CASE_METRICS.jsonl) · [Combined summary](STAGE2_SUMMARY.json) · [Technical methodology](STAGE2_PREPARATION.md).

[Stage 2 summary script](../scripts/summarize_issue187_stage2.py) · [CIR/CLAP scoring](../scripts/score_issue187_cir.py) · [3,000-update aggregation](../scripts/summarize_issue187_stage2_cir_clap.py) · [5,500-update aggregation](../scripts/summarize_issue187_stage2_cir.py).
