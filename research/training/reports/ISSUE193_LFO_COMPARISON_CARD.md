# Issue 193 · Matched direct-grid and W8D16 LFO readouts

Does a residual codebook recover filter modulation better than a direct editable curve given the same audio features and known filter route? Evaluate the trade-off on the published DDSP benchmark and in native Vital. [Paper](https://arxiv.org/html/2510.06204v1#S3.SS1) · [Prior routing benchmark PR](https://github.com/noisedoctrine/obruxo/pull/194)

## Shared setup

- Use the validated periodic-boundary W8D16 bank with 32 base atoms, sixteen eight-atom residual layers, per-layer phase, sixteen residual gains, and a native 97-point editable shape. The bank is frozen. No new fitting uses test curves.
- Reuse the best reproduction checkpoint and audio data. Cache its LFO-net convolutional features. Fit three matched MLP readouts on the frozen features. The model estimates only the filter trajectory. Wavetable and envelope outputs come from the same original reproduction checkpoint in every DDSP comparison.
- Run the 1,501-sample, direct 97-point and 193-output codebook heads with two seeds. Interpolate shorter outputs onto the original 1,501-frame time axis and train with the same multi-resolution STFT audio loss. For codebook atom selection, use hard forward choices and straight-through soft gradients. Use the native hard decoder at test and check parity against the tensor decoder.
- Score Pearson correlation, true-curve absolute and RMS errors, and multi-resolution STFT loss on 1,024 held-out clips with 52 different true curves. Report the frozen historical 1,501-frame checkpoint as a separate reference, plus oracle grid and oracle code reconstruction and a curve shuffle.
- Alternate model seeds in contiguous 80-update blocks. Run at most 16 rounds or 1,280 updates per seed in each domain. After two warm-up rounds, stop individual runs after three non-improving checks. Score the best development state per seed. Keep preparation and locked scoring outside the three-hour shared training cap.

## Native Vital

The full routing benchmark offers only five untouched test presets with a single active destination for the selected LFO and a directly modulated enabled filter cutoff. Retain them as a separate exploratory retest.

Build a larger controlled panel from the same frozen corpus membership. On each independently held-out background with a spare LFO and an available enabled filter, add a known LFO-to-filter-cutoff route. Borrow actual curve shapes from routed donor presets within that fold. Keep exact sampled shapes in one split and exclude exact bank-fitting matches from the controlled evaluation donor set. Keep the remaining native routes, effects, waveform assets and controls. Preset backgrounds, route controls and curves are frozen before training.

- The audio encoder is the frozen LFO-net checkpoint for both heads. Native clips use the first three seconds of the stereo-to-mono render resampled to 48 kHz. Supply known LFO playback and filter context. Train both heads on exactly the same 97-point original shape targets with MSE.
- Score both heads on two unseen MIDI performances using the changed-MIDI stereo MEL-log1p distance from PR #194. Use the original source render as the reference. Measure the fraction of error induced by muting the selected route that a shape prediction recovers. Solo the measurement by keeping all other routing intact. Mark a view audible when the route-removal error exceeds both 0.00001 MEL and 1% of the original mean MEL magnitude.
- Render the true original shape, the route-muted source, the original shape projected onto the grid, and the original shape encoded into W8D16. These oracles measure the cost of changing representations before prediction. Report matched render counts and confidence intervals clustered by preset family.

## Reproduction

Use the pinned PyTorch bench environment and pass the earlier `mod-discovery-lpf-run` artifacts, pinned paper source checkout, Supplementary Python target, PresetShare source root, wide corpus membership, corrected bank and native packages to `run_issue193_lfo_compare.py`. Run `export_issue193_lfo_compare.py` on the output folder. Source identities and the actual native membership are recorded in the run directory.
