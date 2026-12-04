# Predicting an editable Vital LFO routing graph from audio

Neither head reliably identified which oscillator was modulated. The four runs scored 30.9–32.8% on the two-oscillator panel, where always guessing A scored 33.8%. All four predictions also sounded worse than disabling the editable routes on a different MIDI phrase.

Route F1 rewards finding the correct source and destination together. Oscillator accuracy requires the whole set of modulated oscillators to be correct on patches with exactly two active oscillators and at least one oscillator route in scope.

| First prediction | Untouched route F1 | Edited route F1 | Correct oscillator set | Correct route count, untouched | Transfer recovery, edited |
|---|---:|---:|---:|---:|---:|
| Preset retrieval | 1.5% | 1.6% | 1.5% | 72.0% | 0.0% |
| Flat (seed 198) | 5.0% | 9.5% | 32.8% | 1.7% | -224.6% |
| Factored (seed 198) | 5.2% | 11.4% | 30.9% | 1.1% | -268.7% |
| Flat (seed 733) | 5.5% | 11.5% | 32.8% | 1.3% | -248.3% |
| Factored (seed 733) | 4.8% | 8.5% | 32.2% | 1.5% | -233.6% |

Training used 2,014 distinct presets from 592 groups and 7,304 audio examples. Test used 549 presets from 139 held-out groups and 1,984 examples. The oscillator comparison covers 479 examples from 164 presets and 73 groups. Retrieval compared each query with 1,959 untouched training presets.

The 33.8% constant-A reference is 162 of 479 cases. The factored-minus-flat differences in oscillator accuracy were −1.9 and −0.6 percentage points at seeds 198 and 733. Paired 95% intervals were −3.8 to +0.2 and −2.2 to +0.8 points.

## Where the errors occur

| Test panel | Cases | Retrieval | Flat 198 | Factored 198 | Flat 733 | Factored 733 |
|---|---:|---:|---:|---:|---:|---:|
| Untouched presets, exact route graph | 539 | 69.6% | 0.0% | 0.0% | 0.0% | 0.0% |
| Controlled edits, exact route graph | 1,445 | 1.0% | 0.3% | 0.2% | 0.0% | 0.6% |
| Only oscillator A routed | 162 | 3.1% | 88.9% | 0.0% | 87.7% | 50.0% |
| Only oscillator B routed | 160 | 1.2% | 0.0% | 0.0% | 0.0% | 35.6% |
| Both oscillators routed | 157 | 0.0% | 8.3% | 94.3% | 9.6% | 10.2% |

| Head | Correct oscillator set, audio alone | Given the true component list |
|---|---:|---:|
| Flat (seed 198) | 32.8% | 33.0% |
| Factored (seed 198) | 30.9% | 33.2% |
| Flat (seed 733) | 32.8% | 34.7% |
| Factored (seed 733) | 32.2% | 33.4% |

The diagnostic uses the same checkpoints. Training exposes the true component list for about one quarter of batches' examples. The main test leaves it blank. The diagnostic also masks destination logits for inactive components.

Overprediction was the main failure on untouched presets. There were 146 true routes in 539 clips. The learned heads predicted 1,346–1,612 routes, and only 2.7–3.0% of those predictions matched both source and target. Retrieval made 121 predictions and matched two routes. Both representations need better route presence and count before the choice of destination format is likely to matter in practice.

The blind heads recovered the exact destination change on at most 2 of 519 move pairs. No blind head matched both full destination sets on those move pairs. Giving the heads the active component list improved oscillator accuracy by 0.2–2.3 points. This diagnostic supplies which oscillators are active and leaves their individual sounds unidentified.

## Evidence limits

- The paired intervals resample held-out preset groups, preserving paired comparisons and all variants within each group. They measure variation across those groups at a fixed seed. They do not estimate variation across additional training seeds.
- The corpus was screened against the native contract. The editable graph is a subset of real presets' routing. Controls, patch components, and routes outside that subset are supplied for transfer rendering.
- Stereo log-mel distance compares each first prediction to the reference on a different MIDI phrase. Recovery of 0% matches removing all editable routes, while 100% reaches repeat-render error. Negative values are worse than removal. The table uses 1,256 of 1,445 edited clips with a measurable reference effect and accepted renders for every arm.
- Because MIDI is held fixed within a preset's controlled contrast, each variant is one paired intervention, not an independent performance.

## Execution and reproducibility

The models used the same frozen CLAP music time tokens and stereo features, set matching, signed depth loss and training schedule. Checkpoint selection used validation route F1 and oscillator-set accuracy. First predictions were scored before rendering. The audio comparison rendered one patch per blind prediction on a separate phrase.

The loop and validation used 132 awake seconds. The arms stopped after 1,050–1,200 updates under the configured early stopping rule. The result describes the validation-selected checkpoints from this run.

[Full results](results.json) · [Per-preset predictions](predictions.json.gz) · [Validation plot](validation-curves.png) · [Curve data](curves.json) · [Corpus counts](data-summary.json) · [Training budget](training-budget.json) · [Control inventory](controls.jsonl)

## Next decision

Keep both destination formats available. Use Issue #200 to measure whether the signal supports the assignment and whether learning from matched edits reduces false routes.

## Flat control scope

| Family | Instance coverage | Prediction or treatment |
|---|---:|---|
| Direct route slots ✅ | up to 8 / 64 | One presence logit and one signed depth output per learned slot |
| LFO sources ✅ | 8 / 8 | 8 source logits per slot |
| Oscillator and filter targets ✅ | 13 | 13 concrete destination logits per slot |
| LFO shapes, rates, phase and other settings ❌ | 0 / 8 | Supplied preset |
| Non-LFO sources and nested routing ❌ | 0 | Preserved from supplied preset |
| Route curve, bipolar, stereo and power ❌ | 0 / 64 | Outside editable subgraph or neutral on a new route |
| Oscillator, sampler and filter controls ❌ | 0 | Supplied preset |
| Envelopes, effects and effects order ❌ | 0 | Supplied preset |
| WAV tables, sample data and global controls ❌ | 0 | Supplied preset |

## Factored control scope

| Family | Instance coverage | Prediction or treatment |
|---|---:|---|
| Direct route slots ✅ | up to 8 / 64 | One presence logit and one signed depth output per learned slot |
| LFO sources ✅ | 8 / 8 | 8 source logits per slot |
| Oscillator and filter targets ✅ | 13 | 5 component and 5 control logits per slot |
| LFO shapes, rates, phase and other settings ❌ | 0 / 8 | Supplied preset |
| Non-LFO sources and nested routing ❌ | 0 | Preserved from supplied preset |
| Route curve, bipolar, stereo and power ❌ | 0 / 64 | Outside editable subgraph or neutral on a new route |
| Oscillator, sampler and filter controls ❌ | 0 | Supplied preset |
| Envelopes, effects and effects order ❌ | 0 | Supplied preset |
| WAV tables, sample data and global controls ❌ | 0 | Supplied preset |
