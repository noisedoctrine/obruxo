# Vital modulation routing probes

Can audio identify the destination of an added LFO on an unfamiliar Vital preset family? The native LFO comparison found that none of its four saved predictors beat the training-mean curve on validation. This probe suite first measures whether the route leaves evidence in the model input, then tests whether cheap readouts can use it. [Experiment issue](https://github.com/noisedoctrine/obruxo/issues/195) · [Prior comparison](issue193_lfo_comparison/REPORT.md)

## Dataset

The reviewed full-curve corpus snapshot is the membership authority. The strict eligibility screen requires an enabled filter, an enabled oscillator with nonzero level, an unused LFO and a free modulation slot. Two slots are required for the two-destination panel. Presets keep their existing routes, including routes that happen to target the same parameter. The assigned label identifies the added route. Its targets are the selected filter cutoff and the selected oscillator's fine tune and level.

Each family contributes a matched off, cutoff, pitch and level quartet. The host, LFO rate, phase, curve and MIDI are shared across the quartet. Rate, phase and a common strength multiplier vary across families. An eight-family training calibration estimates typical mono mel changes and adjusts the three destination amounts by bounded multipliers. This is a coarse scale check.

The split joins fingerprint-identical backgrounds and normalized preset names. Previous native LFO cases and their related families are excluded from test. To make the test informative, eligible snapshot training families unused in the prior LFO experiment can be assigned to evaluation before fitting. Snapshot validation and test families stay out of training. The manifest records every selection and the old snapshot fold. Corpus curves are deduplicated across folds. Each fold uses disjoint anchor and substitution pools.

## Measurements

1. Measure input-window distance to a matched off render. Repeated off clips establish a noise floor. A relative-energy threshold also guards against counting negligible numerical changes. Retain quiet accepted renders in the primary score.
2. Fit a ridge classifier on 24-frame tracks of pitch, RMS and spectral brightness.
3. Use the same regularization grid for mel, frozen LFO-net and frozen CLAP temporal features. Destination-blind context, a within-family label shuffle and 25% chance serve as controls.
4. Evaluate ordered, averaged and frame-shuffled mel features. Report paired differences by family.
5. Test the development-selected classifier on the three routes under disjoint substitution curves. Compare with the matched anchor-curve renders.
6. Score one contrasting MIDI performance at a time and the sum of their classifier scores using the same families.
7. Fit the selected linear readout at four nested training family counts and four draws. Measure validation accuracy without using the test fold for tuning.
8. Regress an eight-point and 97-point cutoff curve and compare with the training mean. Train a separate three-class readout on corpus, rising and falling shapes. These are closed-form models selected through the fixed readout recipe.
9. Fit binary destination readouts on single routes and transfer to each pair. Record exact sets, per-edge precision and recall, and the audio difference from adding each edge.

The classifier operates on a single clip, including in the matched four-way dataset. Repeat and route-off clips supply a counterfactual for measurement. Report family-bootstrap intervals and label the smaller transfer panels exploratory. The design builds on distinct synthesis paths used for modulation extraction and sensitivity to changes in synthesis controls. [Modulation Discovery with DDSP](https://arxiv.org/html/2510.06204) · [Learning to Solve Inverse Problems for Perceptual Sound Matching](https://arxiv.org/abs/2311.14213)

## Run

Use the pinned bench Python from the primary checkout and the Windows Vital native environment. Run `scripts/run_issue195.py` with `--corpus` pointed at the PresetShare root containing `data`, `--snapshot` at the reviewed full-curve snapshot, `--prior-run` at the earlier native LFO run containing `native-plan.pt`, and `--output` at a dedicated run folder. Use the pinned paper checkout, supplementary dependencies and replicated checkpoint folder for `--source`, `--deps` and `--lfo-run`. Set `--checkpoint-root` to the accepted frozen encoder checkpoint directory and `--native-site` to the native runtime site-packages. `--plan-only` records corpus qualification and `--smoke` renders a small integration subset. Use a separate output folder for the smoke run.

The main worker caches one file per family and panel, writes render receipts, then emits the report, per-family predictions and development curves. Run again with the same inputs and output directory to continue. The status JSON and event log support the lightweight desktop monitor.
