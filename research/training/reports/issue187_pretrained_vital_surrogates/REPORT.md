# Issue #187 — Pretrained audio models as differentiable Vital surrogates

[Issue #187](https://github.com/noisedoctrine/obruxo/issues/187) · [PR #188](https://github.com/noisedoctrine/obruxo/pull/188)

## Research objective

Can we reuse pretrained audio models to model Vital's sound from patch controls and MIDI, and ultimately optimize those controls to match a target recording? A useful surrogate must not only predict audio accurately but also provide gradients that lead to better patches when rendered by real Vital.

| Stage | Question | Main finding |
|---|---|---|
| [1 — Frozen codec reconstruction](STAGE1_INTERIM.md) | Can pretrained codecs preserve Vital audio? | Open Small leads MEL and CIR; standalone SAME-L is tied on MEL and better on waveform fidelity. SAME-S is much faster. |
| [2 — Forward surrogate prediction](STAGE2_FINAL.md) | Can a small adapter predict Vital audio better than the existing direct spectral MLP? | Not on the common spectral metric. Direct decoder paths outperform or match generator paths at lower cost. |
| [3 — Inverse synthesis](STAGE3_ARCHITECTURE_64.md) | Which surrogate and objective recover better playable patches at the same search budget? | Across 64 cases, direct MLP had the lowest mean native losses. Transformer + SAME-S was the strongest pretrained candidate by mean accuracy. Residual MLP + SAME-S was fastest. |

## Principal findings

**Codec reconstruction is not the same as surrogate prediction.** SAME-S has worse Stage 1 MEL than embedded SAME-L (0.003515 vs 0.002504) but matches it closely in late Stage 2 MLP predictions (0.009001 vs 0.009033 at 5,500). SAME-S uses 0.47 GiB peak XPU memory vs 3.36 GiB for SAME-L.

**MLP + SAME-S trains faster than Transformer + SAME-S.** Transformer has lower MEL at 23 of 27 matched nonzero checkpoints. The SAME-S MLP reaches effectively the same final MEL at 6,000 updates in 19m 17s versus 33m 58s (43% less measured training time), with lower shared spectral loss. [Stage 2 training-time comparison](STAGE2_FINAL.md#how-do-quality-and-training-time-compare)

Continuing both SAME-S adapters to 12,000 updates produced only small validation changes on the same 256 clips: Transformer reached MEL 0.008678, Residual MLP reached shared #185 loss 0.593959. The longer checkpoints have not been evaluated for patch inversion, so the additional training provides no evidence yet of better recovery. [Continuation results and curves](STAGE2_FINAL.md#same-s-continuation-to-12000-updates)

**Learned acoustic metrics disagree on the codec.** At 3,000, CIR favors SAME-L, CLAP favors SAME-S, and both give higher point estimates to the Transformer. Stage 1 CIR and CLAP favor SAME-L. Neither encoder is a validated perceptual reconstruction metric; retrieval success is not proof of inverse-synthesis performance.

**Pretrained diffusion generators have not demonstrated a forward-quality benefit.** Medium requires hours of training rather than minutes for direct decoder adapters; Small Music has poor results and unresolved sampler gradients. The existing #185 direct MLP remains better on the shared spectral objective at each common checkpoint.

## Stage 3 decision

Issue #187 selected the 6,000-update Residual MLP + SAME-S checkpoint. It reached comparable validation MEL with shorter training time than Transformer + SAME-S. Stage 3 verified the chosen checkpoint and found weak agreement between its gradients and the direction of known Vital control changes. [Stage 3 qualification](STAGE3.md)

The fresh 16-case waveform-loss pilot gave mean native MEL-log1p of 0.01161 for the direct MLP and 0.02097 for SAME-S. A follow-up removed the decoder from optimization and used the adapter's training objective, latent MSE. On the same cases, SAME-S reached a native MEL of 0.01373 and a median 0.44 s for encoding and optimization combined. The evidence supports carrying forward the latent path and retaining the direct MLP as the comparison baseline. [Waveform-loss pilot](STAGE3_MATCHED_16.md) · [Latent-loss follow-up](STAGE3_LATENT_16.md)

The five-way comparison retained those cases and added 48 held-out roots. The direct MLP scored 0.00831 mean native MEL. Transformer + SAME-S led the pretrained arms at 0.00921, with paired intervals spanning zero against direct on both quality metrics. Residual MLP + SAME-S had the shortest median search including target encoding at 0.232 s and higher mean MEL than the direct MLP. [64-case architecture comparison](STAGE3_ARCHITECTURE_64.md)

The confirmation used 68 cases across 34 unused roots. Transformer + SAME-S beat residual SAME-S on mean MEL. Its paired MEL penalty versus direct was +0.00022, with an upper 95% bound of +0.00178 above the predeclared +0.0010 tolerance. Keep the direct MLP as the default based on measured reconstruction. Residual SAME-S was the fastest arm. [New-root confirmation](STAGE3_CONFIRMATION_68.md)

In a blind listening check on ten of those cases, one listener marked Residual MLP + SAME-S usable with minor edits in five cases, direct MLP in three and Transformer + SAME-S in zero. Four cases had no usable candidate. Residual SAME-S is worth trying for editable starting patches. Collect more listening judgments before using spectral metrics alone to decide which pretrained arm to advance. [Blind listening results](STAGE3_CONFIRMATION_68.md#blind-listening-on-10-held-out-examples)

## Reports and evidence

- [Stage 1 — frozen audio representations](STAGE1_INTERIM.md)
- [Stage 2 — forward surrogates](STAGE2_FINAL.md)
- [Stage 2 — technical methodology and reproducibility](STAGE2_PREPARATION.md)
- [Stage 3 — gradient qualification and native audio audit](STAGE3.md)
- [Stage 3 — fresh matched inversion pilot](STAGE3_MATCHED_16.md)
- [Stage 3 — decoder-free SAME-S inversion](STAGE3_LATENT_16.md)
- [Stage 3 — 64-case architecture comparison](STAGE3_ARCHITECTURE_64.md)
- [Stage 3 — confirmation on 34 unused patch roots](STAGE3_CONFIRMATION_68.md)
- [XPU setup](XPU_SETUP.md)

Each stage links to its machine-readable metrics, uncertainty and supporting artifacts. The results use recorded validation panels and single-seed checkpoints. The blind listening check reflects one listener's judgments.
