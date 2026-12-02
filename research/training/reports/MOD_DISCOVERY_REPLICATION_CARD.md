# LFO-net modulation extraction reproduction

The reference is Mitcheltree, Tan and Reiss, WASPAA 2025, [Modulation Discovery with Differentiable Digital Signal Processing, §3.1](https://arxiv.org/html/2510.06204v1#S3.SS1). This run targets the low-pass parameterization of the white-box experiment with known modulation destinations.

## Configuration

- Upstream source revision `ee5191b0b4da226885724734b0f902598e60e5f2`. Load the released PyTorch model, differentiable wavetable oscillator, time-varying low-pass biquad, log-Mel/delta frontend and spline signal generators. Use the first wavetable in the upstream ten-table list, `basics__fm_fold__78_1024.pt`, and seed 0. The published summary pools multiple wavetables and seeds.
- Modulate the wavetable position, filter cutoff and output amplitude simultaneously. The target and resynthesis share the same fixed synthesizer topology and the supplied fundamental frequency and filter resonance. The model receives audio features and estimates the three continuous curves. Training uses the authors' default multi-resolution STFT loss on audio and an independently sampled resynthesis phase.
- The released training YAML declares 1,024 synthetic seeds. Its default 60 / 20 / 20 partition yields 616 training and 204 development examples, with the remaining synthetic split unused here. The held-out configuration declares 5,120 seeds and its final 20% gives 1,024 rendered evaluation cases, using the 52 published Vital curves. Curve identities recur across clips.
- Keep the width, depth, 48 kHz audio, three-second observation, 500 Hz curve grid and 8 Hz LPF from the YAML. Keep batch 32 through gradient accumulation. Use the released schedule-free AdamW settings, gradient clipping at 0.5 and up to 30 epochs. Restore the lowest development audio-loss checkpoint. Limit the training loop to three hours.
- Start with the local Intel XPU. Switch to float32 CPU channels-last convolution if throughput is higher. Count an interrupted backend against the budget and use the source data cache. The spectral-convergence term is computed per microbatch. The sample-wise LPC recurrence and its backward pass use a CPU implementation. Verify the recurrence against the upstream scriptable implementation and check gradients with finite differences. The convolutional architecture and loss are unchanged by these runtime choices.
- Compare per-clip curve correlation against a held-out curve shuffle. Confidence intervals resample the distinct target curves within each destination. Quote the paper's result for context across its wavetables and seeds.

## Editable controls

| Control family | Estimated / available in this benchmark | Representation |
|---|---:|---|
| Wavetable position ✅ | 1 / 1 | Continuous 1,501-frame trajectory |
| Low-pass cutoff ✅ | 1 / 1 | Continuous 1,501-frame trajectory |
| Output amplitude ✅ | 1 / 1 | Continuous 1,501-frame trajectory |
| Oscillator table and pitch ❌ | 0 / 2 | Known wavetable and fundamental frequency |
| Filter resonance ❌ | 0 / 1 | Supplied per example |
| Routing structure ❌ | 0 / 3 | Known fixed destinations |

The Vital presets contribute LFO curve shapes to the held-out dataset. The rendered synthesizer is the paper's differentiable synthesizer.

## Reproduce

The runner is `research/training/reports/scripts/run_mod_discovery_replication.py`. Pass the pinned upstream asset root with `--source`, the isolated supplementary dependency directory with `--deps` and an empty experiment output directory with `--output`. The branch checkout uses the primary repository's existing bench Python. Supplementary packages were auraloss 0.4.0 and schedulefree 1.4.1. Use the local Intel XPU or pass `--device cpu`. A two-example forward and backward check is available with `--smoke`.
