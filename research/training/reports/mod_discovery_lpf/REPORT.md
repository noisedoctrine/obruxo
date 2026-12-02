# Known-destination modulation extraction

The model recovered filter modulation in the known-destination task. Pearson correlation was **0.691** on the paper's held-out curves versus **0.027** after shuffling. The run used one wavetable and one seed with the released LFO-net LPF architecture and audio loss.

| Target curve | Held-out PCC | Shuffled curve PCC | Curve-clustered 95% interval | Paper mean PCC |
|---|---:|---:|---:|---:|
| Wavetable position | 0.332 | 0.018 | [0.288, 0.375] | 0.46 |
| Filter cutoff | 0.691 | 0.027 | [0.651, 0.728] | 0.76 |
| Amplitude envelope | 0.718 | 0.017 | [0.674, 0.757] | 0.68 |

The test used 1,024 rendered clips and 52 distinct filter curves. The bootstrap resamples curve identities. Pearson correlation measures the shape and timing of movement after centering and rescaling. Absolute depth and unknown-destination recovery remain separate questions. The paper averages over ten wavetables and ten seeds each. [Paper and reference numbers](https://arxiv.org/html/2510.06204v1#S3.SS1)

## Training and selection

The measured training clock was 180.0 minutes including an initial 26.1-minute XPU attempt. The final trainer completed 10 of 30 epochs within that clock, with 217 optimizer updates including any partial final epoch. Test used epoch 10 at update 200, chosen by lowest development audio loss.

The XPU run stopped before a complete checkpoint. The CPU trainer started from the same seed and reused the cached training, development and held-out renders. Gradient accumulation uses microbatches of four. The spectral-convergence term is evaluated per microbatch. The LPC compatibility implementation passed upstream forward parity and finite-difference gradient checks.

![Development audio loss and curve correlation](validation.png)

The supplied synth was the authors' differentiable wavetable, low-pass and amplitude path. The held-out target shapes came from Vital's preset library. [Machine-readable results](results.json) · [Development measurements](curves.json)
