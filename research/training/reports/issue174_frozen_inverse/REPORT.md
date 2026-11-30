# Issue 174 · Frozen encoders for audio-to-Vital reconstruction

**Advance CLAP + MLP to basic-model qualification.** It produced the lowest mean native Vital error on changed MIDI for both WAV and MP3 inputs among 24 trained arms. On clean input it reduced changed-MIDI MEL error by **30%** against training-only CLAP retrieval. CLAP + Conformer was close on both input formats and took about 2.6× as long to fit. SAME-L + Conformer had the best validation score and remains a candidate for independent confirmation.

In a subsequent exploratory blind test, one listener marked **40 of 48 CLAP candidates usable**. Cutoff, attack and unison-detune errors were smaller on average among candidates marked usable. The uneven, rank-weighted sample and a single listener do not establish a model ranking or a cause; a balanced listening comparison is the next step.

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

## What did the listening test reveal?

One listener rated **40 distinct held-out patch roots**, with three blind candidates per example (120 presentations). In 33 of 40 examples, at least one candidate was marked usable; in 7 none was marked usable. For the closest overall judgment, 20 examples had one selected candidate, 12 were ties and 8 had no close match. The two questions have different criteria, so a closest candidate need not be marked usable.

![Counts of usable candidates and closest-overall judgments across 40 examples](listening-judgments.png)

### How did the top-ranked models sound?

The table shows CLAP and SAME model heads presented at least five times. **Usable** means the listener checked the candidate; **sole closest** means they chose it as the single closest of the three. These questions measure different things. A tie or “no close match” contributes no sole closest choice.

| Model and head | Marked usable / shown | Sole closest / shown |
| --- | ---: | ---: |
| CLAP + MLP | 18 / 21 (86%) | 6 / 21 (29%) |
| CLAP + Conformer | 15 / 20 (75%) | 5 / 20 (25%) |
| SAME-L + Conformer | 4 / 10 (40%) | 0 / 10 (0%) |
| SAME-L + Transformer | 4 / 9 (44%) | 2 / 9 (22%) |
| CLAP + Transformer | 7 / 7 (100%) | 3 / 7 (43%) |
| SAME-L + MLP | 3 / 5 (60%) | 1 / 5 (20%) |
| SAME-S + Transformer | 2 / 9 (22%) | 1 / 9 (11%) |
| SAME-S + Conformer | 3 / 5 (60%) | 2 / 5 (40%) |

![Usability versus sole-closest choice for CLAP and SAME heads with five or more presentations](listening-clap-same-scatter.png)

The scatter shows the usable rate on the horizontal axis and the sole-closest rate on the vertical axis; each label gives usable / shown followed by sole closest / shown. SAME-S + MLP is omitted because it appeared only once. Ties and no-close-match judgments do not count as sole closest choices. The CLAP heads were often usable in this sample. CLAP + Transformer has only seven presentations, so 7/7 should not be read as proof it is the best head. Models saw different cases, and counts reflect rank-weighted sampling rather than a balanced comparison.

![Paired usability when CLAP MLP and another top model appeared on the same example](listening-top-models-paired.png)

The matched subset is small: CLAP + MLP and CLAP + Conformer appeared together nine times, and both were usable in seven. CLAP + MLP and SAME-L + Conformer appeared together six times: only CLAP was usable in three, only SAME-L in one, and both in two. These paired counts are descriptive, not an independent confirmation.

### Which controls differ among these models?

Restricting the analysis to the eight CLAP and SAME heads in the scatter leaves **86 candidate presentations across 40 examples**: 56 marked usable and 30 not marked usable. Mean absolute errors are expressed as a percentage of each control's allowed range; counts at right reflect which controls were active for both target and prediction.

![Control errors for selected CLAP and SAME heads](listening-selected-control-errors.png)

Usable candidates had smaller mean errors for **attack** (14.2% versus 29.1%), **cutoff** (5.6% versus 15.8%), and **unison detune** (14.4% versus 24.8%). Resonance was similar (29.4% versus 28.1%). For examples containing both usable and unmarked candidates with an active cutoff, the usable candidate had the smaller cutoff error in **11 of 11 candidate pairs across nine examples**; for attack this held in **19 of 22 pairs across 16 examples**. Pairs within an example are not independent. The listener focused on timbre rather than pan, so pan is omitted from the charts.

These are descriptive associations: models and patches differ between groups, the listener and sampling are not independent confirmations, and multiple controls change together. Detune comparisons exclude single-voice target or candidate patches; cutoff and resonance comparisons exclude filter-off targets or candidates. The level parameter is shown for completeness even though clips were loudness matched. The fixed filter response and single-listener limitations described below still apply.

### All model combinations

![Usable ratings for each encoder and head, with counts](listening-model-usability.png)

Each dot is the fraction marked usable; the count at right is essential context. CLAP + MLP was marked usable in **18/21** presentations, CLAP + Conformer in **15/20**, and CLAP + Transformer in **7/7**. Three combinations were never drawn. The 24 combinations were sampled with weight 1 / their previously observed MEL rank, without replacement within an example. Models therefore saw different patches and MIDI, and many counts are too small for a useful comparison. Ties are not assigned to individual models. [Case-level judgments and candidate controls](listening-results.json)

![Mean normalized control error for candidates marked usable and those not marked usable](listening-control-errors.png)

The chart compares absolute control errors as a fraction of each control's allowed range. Candidates marked usable had lower average errors for **attack** (14.6% versus 26.0%), **filter cutoff** (5.8% versus 16.6%), and **unison detune** (14.6% versus 23.8%). Resonance errors showed little separation. Detune is counted only when both patches use unison; cutoff and resonance only when both filters are on. The active subsets differ and errors can covary, so these associations do not establish which control caused a listening judgment. Output level was individually loudness matched, making the level comparison a parameter diagnostic rather than a direct test of level perception.

Filter on/off matched in **115/120** predictions; cutoff error is a more visible issue in this sample. The basic codec fixes the filter response to the init low-pass setting: this experiment does **not** compare high-pass against low-pass recovery. Nor does it establish general performance across varied synth patches: all models predict the same 11 basic controls from the fixed template.

The first 11 ratings were collected on the earlier synthetic-MIDI packet; the remaining 29 used distinct train-source MIDI excerpts retained from the separate retrieval benchmark, rendered on held-out Issue 174 patches. The latter were cut to five seconds. All clips were loudness matched within examples, and a common gain per example maintained the peak ceiling; the listener rated timbre rather than original output level. The original validation and test each contain 24 distinct MIDI recipes but only four pitch patterns, including single and repeated notes. The new corpus-MIDI listening examples improve musical coverage but were selected after the listener noticed repetition and are not an independent confirmation.

**Next:** run a balanced, paired comparison on common held-out patches and diverse performances, with more listening judgments per arm. Include controlled changes to cutoff, envelope and unison as well as other audible controls; test high-pass as a separate expanded-control experiment.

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

The paired 95% intervals resample roots within this test panel for one training seed. CLAP + MLP’s difference from CLAP + Conformer is −0.00008 [−0.00050, +0.00032]. The SAME-L + Conformer interval also spans zero against CLAP + MLP. Those comparisons leave room for meaningful differences on new data. The same test cases were reused across extensions. The listening results above are exploratory; independent blind usability, performance outside the authored basic vocabulary, and variation across training seeds remain unmeasured. Reuse CLAP + MLP as the reference for the next basic qualification on fresh roots and MIDI, with balanced blinded judgments of whether each exported patch is usable with minor edits. [All checkpoint scores and paired intervals](metrics.json.gz)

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

The listening figures can be reproduced from the checked-in [anonymized judgments and control errors](listening-results.json) with `python research/training/reports/scripts/analyze_issue174_listening.py --from-export research/training/reports/issue174_frozen_inverse/listening-results.json --report <output-directory>`. The same runner can reconstruct that export from the local listening packet, source results and submitted judgments.

Use the pinned Windows runtimes from [AGENTS.md](../../../../AGENTS.md#windows-startup). The [pilot runner](../scripts/run_issue174_inverse.py) uses the prior #172 cohort. The [offline dataset builder](../scripts/build_issue174_dataset.py) accepts the pilot output and pinned LAME executable. The [scaled run](../scripts/run_issue174_scaled.py) consumes that dataset. The [SAME](../scripts/run_issue174_same.py) and [BEATs, MuQ and EnCodec](../scripts/run_issue174_retrieval_extension.py) extensions train on the same manifest and reuse earlier case scores. Each script’s `--help` lists its local artifact arguments. SAME uses the [Issue 187 source checkout and patches](../issue187_pretrained_vital_surrogates/XPU_SETUP.md).

The [report exporter](../scripts/export_issue174_report.py) takes `--source` for the primary checkout with completed outputs and `--output` for this report directory. It verifies all 120 development checkpoint means and all 24 learned arms against native case records, exports the compact evidence, and regenerates the scatterplots. The [MEL rescore runner](../scripts/rescore_issue174_mel.py) uses the saved patches and held-out MIDI to reproduce the gain-matched comparison. The validation panel comes from the completed matched runner. Run these with the pinned `bench-env` Python.
