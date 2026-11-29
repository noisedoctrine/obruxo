# Issue #187 Stage 3 — Vital patch recovery qualification

Residual MLP + SAME-S provided finite, nonzero gradients on all 75 continuous-control probes. The surrogate usually predicted smaller acoustic changes than Vital, and its gradient pointed toward a known matching control change in 53.3% of probes (95% interval 33.7%–72.2%). Missing receipt-compatible #173 audio prevented a matched reanalysis of the historical 192 cases. Stage 3 subsequently tested actual patch recovery with fresh Vital renders. [64-case architecture results](STAGE3_ARCHITECTURE_64.md)

| Condition | Native MEL-log1p ↓ | Native MR-STFT ↓ | Receipt-matched audio available |
| --- | ---: | ---: | ---: |
| Shared default start | Unavailable | 10.0038 historical | 0 / 192 |
| #173 direct residual MLP after optimization | Unavailable | 1.7080 historical | 0 / 192 |
| Residual MLP + SAME-S after optimization | Unmeasured | Unmeasured | 0 / 192 run |

Lower native MEL-log1p means the playable patch more closely matches the target's time-varying mel spectrum. The planned panel has 96 patch roots, two known MIDI performances per root and 24 distinct performances. The historical #173 MR-STFT values are available for all 192 cases. [#173 protocol and per-case results](../VITAL_SURROGATE_MODEL_SELECTION.md)

## Do the gradients describe changes in real Vital audio?

The diagnostic reuses 75 validation pairs from 41 patch roots and 16 distinct MIDI performances. Each pair changes one active continuous control by ±0.10 of its normalized range and keeps the MIDI and all other controls fixed. The pairs cover all 13 continuous controls. In 40 of 75 probes, the gradient of the original #173 objective pointed toward the known control change. Applying the full perturbation also lowered the surrogate loss in 40 of 75 probes (95% interval 33.8%–72.4%). The two directional checks agreed in 73 of 75 probes. The target was the native recording at the changed setting, so the true change lowered the native objective in every probe.

![Signed feature change agreement and response size relative to Vital](STAGE3_ACOUSTIC_RESPONSE.png)

The spectral changes showed weak directional agreement (mean cosine 0.15–0.27 across the three FFT sizes). The left/right and side envelopes scored 0.35 and 0.28, respectively. A cosine of 1 means identical direction. Across feature groups, the median surrogate response was 29%–42% as large as Vital's. At the 2,048-point resolution the oscillator 1 level probes averaged 0.54 across 17 cases, while filter cutoff averaged 0.01 across five cases. Control-level results are descriptive because coverage varies from two to 17 probes per control. [Per-probe measurements and intervals](STAGE3_QUALIFICATION.json)

Each plotted cosine compares the signed changes in log-scaled spectra or RMS envelopes at 16 aligned frames. Cases with a zero response on either side are excluded from the cosine for that feature. The 95% intervals use 10,000 crossed-cluster bootstrap draws, resampling patch roots and MIDI performances within style. They describe variability across this diagnostic cohort for the frozen checkpoint. The validation pairs informed Stage 2 checkpoint evaluation. They are separate from the 192-case inversion panel and give no estimate of variation across model-training seeds.

### Listening examples from the perturbation probes

These two cases are near the 20th and 80th percentiles of 2,048-point cosine among probes, with a native objective change large enough to illustrate the perturbation. Each example holds MIDI and playback gain fixed. FLAC listening copies use 24-bit PCM at native level. No human listening ratings were collected.

| Control change | 2,048-point cosine | Native Vital | Surrogate |
| --- | ---: | --- | --- |
| Oscillator 2 tuning, validation-015-1 | −0.006 | [Before](stage3-listening/validation-015-1-vital-original.flac) · [After](stage3-listening/validation-015-1-vital-perturbed.flac) | [Before](stage3-listening/validation-015-1-surrogate-original.flac) · [After](stage3-listening/validation-015-1-surrogate-perturbed.flac) |
| Oscillator 1 level, validation-030-1 | +0.480 | [Before](stage3-listening/validation-030-1-vital-original.flac) · [After](stage3-listening/validation-030-1-vital-perturbed.flac) | [Before](stage3-listening/validation-030-1-surrogate-original.flac) · [After](stage3-listening/validation-030-1-surrogate-perturbed.flac) |

## Historical native audio audit

The audit found accepted native receipts for all target, default-start and direct-MLP renders. The #173 run directory and listening exports contained 140 WAVs and 30 NPZ archives, with zero waveform hashes matching those three roles. The NPZ archives store proxy features. The listening WAVs include gain-processed previews. The other local #173 output directories contained no waveform files, and the baseline PR links to scores and provenance. The per-case MR-STFT values cannot reconstruct the native audio needed for MEL, secondary waveform and embedding metrics, or representative optimized-patch listening examples. [Baseline audit](STAGE3_BASELINE_AUDIT.json) · [Baseline PR](https://github.com/noisedoctrine/obruxo/pull/181)

The #173 records give individual category prefilter, forward, backward and update times. The fresh comparison uses a synchronized end-to-end optimization timer and retains the shared default patch, 24 legal category candidates, the top six refined by projected Adam, 16 updates, learning rate 0.03, and radius 0.15 in normalized space. [#173 per-case data](../data/issue173_surrogate_model_selection_cases.csv.gz) · [Fresh 16-case matched pilot](STAGE3_MATCHED_16.md)

## Execution and reproducibility

The exact 6,000-update checkpoint was loaded on Intel Arc XPU and checked against the Stage 2 arm record, validation receipts and published checkpoint table. The pinned SAME-S revision is `63a63b7193ee9b6ee9836776c5f3c52a2f9600df`. The extracted SpanSynth-Edit encoder SHA-256 matches the published receipt. All model weights remained frozen. [Checkpoint fingerprints](STAGE3_CHECKPOINT.json)

SAME-S adds noise even in evaluation mode. The probe holds the decoder random draw fixed between before and after, using a reproducible seed derived from the pair ID, and takes gradients through the existing #173 spectral and envelope loss. Native float32 validation audio was reused after matching both original waveform hashes. The published comparison plan and case hashes were verified. The existing codec scope covers 13 continuous and eight categorical controls. This diagnostic differentiates continuous inputs, and the formal protocol searches legal categories. [Exact Vital control inventory](../data/issue173_surrogate_model_selection_controls.jsonl.gz)

Run [the Stage 3 qualifier](../scripts/run_issue187_stage3.py) with `--formal` pointing to the completed SAME-S run, `--qualification` to its `same-s-only-decisions.json`, `--midi-checkpoint` to the extracted encoder and `--output` to a results directory. Use the pinned upstream paths and XPU environment from [Stage 2 setup](XPU_SETUP.md). For a standalone audit of a newly located archive, use `--audit-only --audio-root <archive> --output <results>`. [Figure script](../scripts/plot_issue187_stage3.py)

The fresh matched pilot and its follow-ups provide the Stage 3 evidence on playable patch recovery. [16-case latent inversion](STAGE3_LATENT_16.md) · [64-case architecture comparison](STAGE3_ARCHITECTURE_64.md)
