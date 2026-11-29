# Issue #187 — Pretrained audio models as differentiable Vital surrogates

[Issue #187](https://github.com/noisedoctrine/obruxo/issues/187) · [PR #188](https://github.com/noisedoctrine/obruxo/pull/188)

## Research objective

Can we reuse pretrained audio models to model Vital's sound from patch controls and MIDI, and ultimately optimize those controls to match a target recording? A useful surrogate must not only predict audio accurately but also provide gradients that lead to better patches when rendered by real Vital.

| Stage | Question | Main finding |
|---|---|---|
| [1 — Frozen codec reconstruction](STAGE1_INTERIM.md) | Can pretrained codecs preserve Vital audio? | Open Small leads MEL and CIR; standalone SAME-L is tied on MEL and better on waveform fidelity. SAME-S is much faster. |
| [2 — Forward surrogate prediction](STAGE2_FINAL.md) | Can a small adapter predict Vital audio better than the existing direct spectral MLP? | Not on the common spectral metric. Direct decoder paths outperform or match generator paths at lower cost. |
| 3 — Inverse synthesis | Do surrogate gradients lead to better playable patches? | Not yet tested; no candidate has been approved. |

## Principal findings

**Codec reconstruction is not the same as surrogate prediction.** SAME-S has worse Stage 1 MEL than embedded SAME-L (0.003515 vs 0.002504) but matches it closely in late Stage 2 MLP predictions (0.009001 vs 0.009033 at 5,500). SAME-S uses 0.47 GiB peak XPU memory vs 3.36 GiB for SAME-L.

**Transformer is the stronger learning-efficiency candidate.** It has lower MEL at 23 of 27 matched nonzero checkpoints across four frozen downstream families, with matched backbone matrix weights. At 6,000 the two SAME-S adapters are effectively tied. Checkpoints are correlated; this does not establish superior final accuracy or useful patch gradients.

**Learned acoustic metrics disagree on the codec.** At 3,000, CIR favors SAME-L, CLAP favors SAME-S, and both give higher point estimates to the Transformer. Stage 1 CIR and CLAP favor SAME-L. Neither encoder is a validated perceptual reconstruction metric; retrieval success is not proof of inverse-synthesis performance.

**Pretrained diffusion generators have not demonstrated a forward-quality benefit.** Medium costs more memory than its direct decoder path; Small Music has poor results and unresolved sampler gradients. The existing #185 direct MLP remains better on the shared spectral objective at each common checkpoint.

## Stage 3 decision

Transformer + SAME-S is a practical provisional recommendation because of its learning efficiency, competitive MEL, higher CLAP score and low memory cost. This is not a finalized selection or proof of superiority. SAME-L's CIR advantage remains relevant. No further Stage 2 training is proposed.

Stage 3 uses target audio, known MIDI and an initial patch as inputs. All model weights remain frozen; only patch controls are optimized with the existing #173 spectral and envelope objective, using the same constraints, initialization and budget. First check whether predicted changes agree with actual Vital under controlled perturbations. Then compare optimized patches rendered by real Vital on the matched 192 cases against #173. Primary evaluation: native-render MEL-log1p, with the existing secondary metrics and listening examples. Receipt-compatible native baseline audio is required for the primary matched comparison; report a blocker before repeating baseline work.

## Reports and evidence

- [Stage 1 — frozen audio representations](STAGE1_INTERIM.md)
- [Stage 2 — forward surrogates](STAGE2_FINAL.md)
- [Stage 2 — technical methodology and reproducibility](STAGE2_PREPARATION.md)
- [XPU setup](XPU_SETUP.md)

Each stage links to its machine-readable metrics, uncertainty and supporting artifacts. The results use the recorded validation panels and single-seed training runs; no Stage 3 or independent listening evaluation has been conducted.
