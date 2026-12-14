# How many inverse heads can share one Vital and CLAP pipeline?

**Share the batch by default.** On the Intel Arc 140T, eight vectorized MLP heads stayed within 5% of the no-training clip rate in all four short trials. Eight separate streams passed three times. For compatible heads, start with eight and increase the group size while checking the actual workload. The results do not establish a universal maximum.

![Throughput ratios and all four repeats for separate streams and large vectorized groups](limit.png)

The panels have different power conditions. Compare each series to its own 100% baseline. A ratio above 100% can arise from changing machine load. It is not evidence that training accelerates rendering.

| Power | Method | Heads | Clip rate retained | Within 5% | Median time per group update | Peak tensor memory |
|---|---|---:|---:|---:|---:|---:|
| Battery | Sequential | 8 | 90.7% | 2/4 | 110 ms | 962 MiB |
| Battery | Separate streams | 8 | 99.6% | 3/4 | 114 ms | 962 MiB |
| Battery | Vectorized | 8 | 101.9% | 4/4 | 30 ms | 963 MiB |
| Battery | Separate streams | 32 | 94.0% | 1/4 | 365 ms | 1,043 MiB |
| Battery | Vectorized | 32 | 105.1% | 4/4 | 40 ms | 1,045 MiB |
| Battery | Vectorized | 256 | 98.5% | 4/4 | 211 ms | 2,680 MiB |
| AC | Vectorized | 128 | 102.4% | 3/4 | 108 ms | 1,728 MiB |
| AC | Vectorized | 256 | 97.5% | 2/4 | 204 ms | 2,680 MiB |
| AC | Vectorized | 512 | 73.0% | 0/4 | 428 ms | 4,582 MiB |
| AC | Vectorized | 768 | 85.2% | 0/4 | 623 ms | 6,485 MiB |

## Where throughput falls

Separate streams retained about 94% at both 16 and 32 heads. At six heads one run retained only 58%. Encoding alone took 5.21 seconds in that run. The recovery at eight makes the six-head dip weak evidence for a capacity limit. Using 32 distinct queues does not establish that 32 kernels execute simultaneously.

The AC confirmation puts 256 vectorized heads near the boundary. At 512 and 768 heads all eight trials fell below 95%. The 512-head low point includes a 16.73-second trial with 9.35 seconds waiting for renders, 6.39 seconds encoding and 0.97 seconds training. Even the fastest relative result at 512 retained only 87.2%. The data support a slowdown at high counts, without establishing that 768 is faster than 512.

[Battery throughput and clip rates](throughput.png) · [All battery repeats](spread.png) · [Update time, update throughput, GPU activity and memory](device.png)

## What changed and what stayed fixed

The 168 timed runs included 44 no-training controls, 5,376 fresh renders and 18,624 individual model updates. There were **32 distinct full PresetShare patches and four isolated note probes**. Each condition saw each patch once per round. The notes were MIDI 48, 72, 60 and 36, one per round, at velocity 102. Patch order was held fixed within each round. The original phase, sample and effect settings were retained, so audio could differ between trials. Within a training batch every model received the very same features and labels.

* Eight persistent CPU workers each created a fresh DawDreamer engine and official Vital 1.6.4 instance per clip. Inputs were unmodified 1.5.5 presets. Stereo 44.1 kHz renders used 128-frame blocks, 32,768 frames of lead-in, a 65,536-frame gate and four retained seconds. No cached audio or embeddings were used.
* One frozen CLAP music encoder processed batches of four. Each [inverse head](../scripts/issue174_heads.py) received 16 temporal tokens of width 2,048. The MLP projects to width 64, adds position embeddings, applies two residual blocks and pools by mean and maximum. All heads used independent initialization and AdamW moments at learning rate 0.001.
* The objective was normalized continuous mean squared error plus two categorical cross-entropies against source labels. The engineering metric was clips per second per model, higher is better. No model quality, reconstruction or convergence was evaluated.
* Sequential and stream runs used separate optimizers. The vectorized variant stacked model parameters and summed per-head losses before backpropagation. One optimizer action updated every model independently. The [reusable helper](../../obruxo_training/shared_heads.py) packages this approach after the experiment. It has separate correctness tests.

## Measurement and uncertainty

Each trial began before dispatch, included all rendering, transfers, encoding and two synchronized updates per model on batches of 16, and ended after XPU completion. The baseline skipped training. Process startup, model creation, warm-up, validation and checkpointing were outside the timer. Trials checked finite outputs, non-silent audio and changes to every model's readout weights. The Windows GPU metric samples the busiest engine attributed to the process about once per second. Peak allocated tensor memory excludes unrelated system allocations.

The first battery sweep covered 1, 2, 3, 4, 6 and 8 heads per strategy. The second covered 16 and 32, plus 64, 128 and 256 vectorized heads. The AC confirmation covered 128, 256, 512 and 768 vectorized heads. Conditions were shuffled in each round. No-training runs bracketed groups of six, three and two conditions respectively. Their median rates were 3.82, 4.46 and 4.49 clips/s across the phases. Divide each trial's rate by the geometric mean of its two adjacent controls, then take the geometric mean over four rounds. The 95% cutoff is a practical criterion, not a confidence bound. The four measurements also span different pitches.

A drained 32-clip trial can expose more of the final optimizer step than a continuous pipeline. Model construction can matter when restarting large groups frequently. Check sustained throughput with real validation, checkpointing and early stopping before choosing a production group size. Larger heads, different architectures and trainable encoders were not benchmarked.

## Shared control scope

This is the Stage A prediction space on full inputs. Values outside the head remain in the original patch. The no-training control predicts nothing. The [per-field inventory](controls.csv) uses the repository's [Stage A field catalog](../../../modelling/control_scope/README.md) with the benchmark's supervision and masks.

| Family | Predicted fields / inventoried | Dense outputs |
|---|---:|---:|
| Oscillators, wavetables and custom curves ✅ | 4 / 93 | 6 |
| Filters ✅ | 3 / 47 | 4 |
| Envelopes ✅ | 4 / 54 | 4 |
| LFOs and curves ❌ | 0 / 104 | 0 |
| Modulation routes, amounts, flags and mappings ❌ | 0 / 512 | 0 |
| Random sources ❌ | 0 / 32 | 0 |
| Sampler ❌ | 0 / 12 | 0 |
| Chorus, compressor, delay, distortion, EQ, flanger, phaser and reverb ❌ | 0 / 97 | 0 |
| Voice, performance, macros and globals ❌ | 0 / 28 | 0 |

Nine continuous targets were clipped to basic-profile ranges. Oscillator 1 unison uses three scores for 1, 2 and 4 voices. Fourteen patches had other unison counts, so only their unison label was masked. Filter 1 on/off uses two scores. No patch was removed.

## Audit

[Panel IDs](panel.json) · [Trial records](measurements.csv) · [Phase summaries](benchmark.csv)

Run `python research/training/reports/shared_batch_xpu/verify.py` from the repository root to recompute the paired ratios and check the totals and field inventory. The original local timing harness used the training code at `60e26e7`. The included verifier audits recorded evidence without requiring the private dataset, Vital or XPU hardware.
