# Issue 174 · Frozen encoders for audio-to-Vital reconstruction

**Advance CLAP + MLP to basic-model qualification.** It produced the lowest mean native Vital error on changed MIDI for both WAV and MP3 inputs among 24 trained arms. On clean input it reduced changed-MIDI MEL error by **30%** against training-only CLAP retrieval. CLAP + Conformer was close on both input formats and took about 2.6× as long to fit. SAME-L + Conformer had the best validation score and remains a candidate for independent confirmation.

## Which encoder and head recover the sound on changed MIDI?

The primary comparison uses original-level **MEL-log1p**, a measure of the difference in log-compressed energy across mel bands. Lower is better. Each head predicts one patch from audio alone. Vital then plays that patch on the source MIDI and on a different performance to test whether the sound carries over.

| Original nine-arm screen, WAV changed-MIDI MEL ↓ | MLP | Transformer | Conformer |
| --- | ---: | ---: | ---: |
| CIR | 0.00737 | 0.00735 | 0.00710 |
| CLAP | **0.00591** | 0.00691 | 0.00599 |
| Vital JEPA V7 | 0.00729 | 0.00755 | 0.00729 |

On the same cases, the training-only CLAP retrieval baseline scored **0.00848** and the fixed Vital template **0.01788**. The 60 held-out patch roots contribute one reference and one changed performance per root, drawn from 24 distinct MIDI recipes. A matched MP3 copy of the reference input yields a second prediction for each root. Each prediction is evaluated via real Vital against the same lossless targets.

| Additional frozen encoder | Best head on WAV | WAV MEL ↓ | MP3 MEL ↓ | WAV difference from CLAP + MLP [paired 95% interval] |
| --- | --- | ---: | ---: | ---: |
| SAME-L | Conformer | 0.00676 | 0.00664 | +0.00085 [−0.00010, +0.00199] |
| SAME-S | Conformer | 0.00708 | 0.00691 | +0.00117 [+0.00013, +0.00229] |
| BEATs | MLP | 0.00803 | 0.00823 | +0.00212 [+0.00117, +0.00332] |
| MuQ | Conformer | 0.00821 | 0.00722 | +0.00230 [+0.00140, +0.00331] |
| EnCodec | MLP | 0.00849 | 0.00849 | +0.00258 [+0.00158, +0.00380] |

![All 24 WAV-input arms ranked by changed-MIDI MEL error with paired intervals against CLAP + MLP](heldout-native-mel.png)

Points show mean paired differences from CLAP + MLP. Bars show 95% patch-root intervals. Positive values indicate higher error.

**Encoder choice mattered more than a universal head ranking on this panel.** All three CLAP heads had lower gain-matched test MR-STFT than the other encoders, with CLAP + Transformer numerically lowest at **0.749**. CLAP + MLP led on original-level MR-STFT at **0.966**. Across the eight encoders, mean changed-MIDI WAV MEL was 0.00756 for MLP, 0.00756 for Conformer, and 0.00773 for Transformer. The best head varied by encoder. Even with MLP held fixed, CLAP beat CIR by 0.00145 MEL [0.00060, 0.00243] and JEPA V7 by 0.00138 [0.00058, 0.00237]. The encoder-specific inputs and projections also differ in width and stereo handling. [All 24 scores, model sizes, and timing](results.csv)

![Original-level and gain-matched MR-STFT on changed MIDI for the 24 learned models](test-mrstft-scatter-learned-models.png)

Each point shows the mean across the same 60 held-out roots. Color identifies the encoder and shape identifies the head. Lower values are better on both axes.

![Original-level MEL-log1p versus original-level MR-STFT on changed MIDI](test-mel-vs-mrstft.png)

This comparison puts the two original-level metrics on the same cases and selected checkpoints. It shows which arms score well under both spectral measures.

![Original-level versus gain-matched MEL-log1p on changed MIDI](test-mel-original-vs-gain-matched.png)

The MEL gain-matched comparison uses fresh native renders of the saved test patches and the same whole-clip RMS gain adjustment as the MR-STFT comparison. Across 1,440 renders, the largest absolute original-level MEL difference from the first render was 8.9 × 10⁻¹¹. CLAP + MLP had the lowest mean on both MEL axes, at 0.00591 original-level and 0.00507 gain-matched. The [rescore data](mel-rescore.json.gz) retains each original score and the repeated-render result.

### How did MP3 input change the results?

CLAP + MLP rose from 0.00591 on WAV to 0.00606 on MP3. Its mean increase was 0.00048 at 128 kbps, 0.00012 at 256 kbps, and 0.00004 at 320 kbps. MuQ + Conformer’s mean fell from 0.00821 to 0.00722 on the same WAV/MP3 source pairs. That is a result on this panel. Each bitrate covers a different subset of roots, with 12 at 128, 12 at 256, and 36 at 320 kbps. A controlled three-bitrate comparison on the same clips would be needed to isolate a bitrate effect. [Per-case scores](cases.json.gz)

## Did the last checkpoint sound best?

**Nineteen of 24 arms had their lowest measured development loss before pass 8.** For each of 24 development roots, we rendered the predicted patch through Vital on changed MIDI at passes 1, 2, 4, 6, and 8. We selected each arm’s lowest measured mean native MEL-log1p before test feature extraction. CLAP + MLP reached its best measured validation value at pass 8 (0.00817). SAME-L + Conformer had the lowest validation mean at pass 6 (0.00722), while the held-out test point estimates favored CLAP + MLP.

![Native Vital reconstruction loss on the 24 development roots, with selected checkpoints marked by rings](validation-native-mel.png)

The paired 95% intervals resample roots within this test panel for one training seed. CLAP + MLP’s difference from CLAP + Conformer is −0.00008 [−0.00050, +0.00032]. The SAME-L + Conformer interval also spans zero against CLAP + MLP. Those comparisons leave room for meaningful differences on new data. The same test cases were reused across extensions. Blind usability, performance outside the authored basic vocabulary, and variation across training seeds remain unmeasured. Reuse CLAP + MLP as the reference for the next basic qualification on fresh roots and MIDI, with blinded judgments of whether each exported patch is usable with minor edits. [All checkpoint scores and paired intervals](metrics.json.gz)

## Execution and reproducibility

The initial matched pilot used 192 recordings from 96 authored roots. All nine heads improved mean changed-MIDI MR-STFT over the template at the common endpoint. The 10× experiment used 1,920 labeled clips from 960 roots and 208 distinct MIDI performances. It changed the MIDI, input-format mix, selection policy and evaluation panel, so a matched data-only scaling effect is still unmeasured. The larger archive retains one native float32 WAV and one MP3 for each training patch on different performances. The exact mix is 960 WAV, 576 MP3 at 320 kbps, and 192 each at 256 and 128 kbps. Patch and MIDI identities are disjoint across training, validation and test. Preset-family overlap with JEPA V7 pretraining could not be independently determined. [Pilot card](../ISSUE174_INVERSE_PILOT_CARD.md) · [Scaled card](../ISSUE174_SCALED_CARD.md) · [Frozen recipes and run plans](plans.json.gz)

The eight pinned encoders remain frozen. The learned input projection, two-block head, position embeddings and readout train from basic patch labels with masked continuous MSE and categorical cross-entropy. Each arm trains for eight passes with batch size 16. Development audio loss selects the checkpoint. Reference-and-transfer pairs retain the same decoded control settings throughout evaluation.

| Input encoder | Features supplied to the head | Trainable parameters across heads | Median encode time per development clip |
| --- | --- | ---: | ---: |
| CIR | 16 × 3,072 plus 2 × 768 special tokens | 338,190–340,558 | 129 ms |
| CLAP | 16 × 2,048 | 221,262–223,630 | 51 ms |
| Vital JEPA V7 | 16 × 1,536 plus 4 × 384 global tokens | 212,366–214,734 | 25 ms |
| SAME-S | 16 × 256 encoder latents | 102,990–105,358 | 62 ms |
| SAME-L | 16 × 256 encoder latents | 102,990–105,358 | 399 ms |
| BEATs | 16 × 768 frequency-averaged contextual tokens | 136,782–139,150 | 103 ms |
| MuQ | 16 × 1,024 final contextual states from standalone MuQ | 153,678–156,046 | 232 ms |
| EnCodec | 16 × 128 continuous pre-quantizer features | 94,542–96,910 | 397 ms |

The frozen readouts cover the original frame sequences through adaptive time pooling. CIR, CLAP and JEPA use the contextual grids specified in the pilot card. JEPA and SAME encode stereo. The remaining encoders use mono inputs with their pinned sample rates. Reported times include input processing and feature extraction at batch size one on the local Intel Arc XPU. The CLAP + MLP and CLAP + Conformer fits took 16.4 and 42.5 seconds. All 9,120 scaled and extension render requests were accepted, giving complete coverage for the 24 trained heads and two saved baselines. Exact envelope, level, stereo and per-case acceptance records are available with the native scores. Model weights, feature caches and WAVs remain local. [All per-case scores](cases.json.gz) · [Fit diagnostics and exact selections](metrics.json.gz)

### Shared Vital control scope

All compared heads predict the same **11 controls with 14 outputs**. The stereo render profile fixes generator random phase. The discrete choices use hard argmax for Vital rendering. The template fixes the first oscillator’s waveform. Unison detune is masked for one voice, and cutoff and resonance are masked when the filter is off. [Per-field inventory](controls.jsonl.gz)

| Family | Changeable / total | Head outputs |
| --- | ---: | ---: |
| Oscillator pitch, level, pan, enable and unison ✅ | 4 / 21 | 6 |
| Main filters ✅ | 3 / 32 | 4 |
| Envelopes ✅ | 4 / 54 | 4 |
| Oscillator waveform assets ❌ | 0 / 3 | 0 |
| Oscillator phase, warp, frame and routing ❌ | 0 / 69 | 0 |
| LFOs and random sources ❌ | 0 / 136 | 0 |
| Modulation routing and maps ❌ | 0 / 512 | 0 |
| Sampler and sample assets ❌ | 0 / 12 | 0 |
| Reverb ❌ | 0 / 13 | 0 |
| Chorus, compression, delay, distortion, EQ, FX filter, flanger and phaser ❌ | 0 / 99 | 0 |
| Global, voice and performance controls ❌ | 0 / 28 | 0 |
| **Total** | **11 / 979** | **14** |

### Runners and evidence export

Use the pinned Windows runtimes from [AGENTS.md](../../../../AGENTS.md#windows-startup). The [pilot runner](../scripts/run_issue174_inverse.py) uses the prior #172 cohort. The [offline dataset builder](../scripts/build_issue174_dataset.py) accepts the pilot output and pinned LAME executable. The [scaled run](../scripts/run_issue174_scaled.py) consumes that dataset. The [SAME](../scripts/run_issue174_same.py) and [BEATs, MuQ and EnCodec](../scripts/run_issue174_retrieval_extension.py) extensions train on the same manifest and reuse earlier case scores. Each script’s `--help` lists its local artifact arguments. SAME uses the [Issue 187 source checkout and patches](../issue187_pretrained_vital_surrogates/XPU_SETUP.md).

The [report exporter](../scripts/export_issue174_report.py) takes `--source` for the primary checkout with completed outputs and `--output` for this report directory. It verifies all 120 development checkpoint means and all 24 learned arms against native case records, exports the compact evidence, and regenerates the scatterplots. The [MEL rescore runner](../scripts/rescore_issue174_mel.py) uses the saved patches and held-out MIDI to reproduce the gain-matched comparison. The validation panel comes from the completed matched runner. Run these with the pinned `bench-env` Python.
