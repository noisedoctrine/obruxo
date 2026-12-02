# Recovering editable modulation in native Vital

Can a predicted patch recover LFO-driven sound on a second MIDI performance? This experiment compares learning the movement over time, searching a known route by rendering curves, and proposing complete single-route patches for revision. [Issue #197](https://github.com/noisedoctrine/obruxo/issues/197)

## Panels and measurements

Select 192 training, 48 validation and 48 test family records from the frozen Issue #195 folds using a deterministic hash ordering. The simple host uses a single factory oscillator feeding an enabled low-pass filter. The corpus host retains its original sound and existing routes. The two hosts receive the same target curve, rate, phase, strength and notes. The test uses substitute curves from the prior held-out fold and excludes exact bank-fitting curve hashes. These are new interventions on previously studied families. The simple-host panel has a single timbre and repeated donor curves can occur in either panel.

| Task | Supplied | Compared predictions |
|---|---|---|
| Temporal cutoff recovery | Background, selected LFO, cutoff destination, phase, rate and strength | A framewise ridge readout trained on simple-host log-mel spectra predicts curve height during a held note. Fold the estimated trace back over one cycle using supplied timing. Score trace error, editable curve error and the sound on changed MIDI. |
| Known-route render search | Same controls as the temporal readout | Start from eight nearby training cutoff curves, represented as 97 grid heights, an eight-knot natural cubic spline, or the frozen W8D16 bank. Render eight starting candidates and eight local edits divided between the two best starts. W8D16 edits its atom choices, phases and gains directly. |
| Joint patch proposals | Background, selected source slot, phase and three available destination slots | Compare nearest training patches with samples from a conditional rectified-flow model. Both propose destination, rate, strength and curve, and use the same native ranking and revision budget. The joint targets cycle through cutoff, oscillator fine tune and oscillator level. |

The native clock check recovers the sign of the log-rate and phase offset and estimates a small onset delay from two asymmetric modulation traces routed to oscillator level. Timing error in this check is distinct from the framewise model's prediction error. The time target is the editable curve coordinate at the calibrated phase during the held note. Absolute cutoff in Hz is outside this comparison.

Retrieval uses standardized temporal log-mel features compressed with training-only PCA. The conditional flow uses the same audio descriptor, three destination coordinates, rate, depth and sixteen shape knots. Training regresses a straight-line conditional flow velocity. Validation uses a fixed noise draw, includes update zero and selects the lowest velocity-loss checkpoint. Domain-specific joint models train on separate simple or corpus audio. Corpus training features come from the prior render cache. Native audio matching uses the first three seconds of mono multiresolution mel distance. Only the held-note performance can rank or refine a candidate.

## Scoring

Score on a contrasting MIDI performance against the original and the muted experimental route. Recovery is one minus summed prediction error divided by summed muted error. The report also gives gains over a fixed training-mean curve, curve-coordinate error, joint destination accuracy and bootstrap intervals across case identities. The supplied-controls mean has the true destination, rate and strength. The blind mean uses fixed controls. The second-performance oracle is a diagnostic that picks the best initial proposal using evaluation audio. The deployed selection uses input audio.

Each task has a strict common-case comparison and per-method accepted counts. The machine-readable sensitivity analysis penalizes missing predictions by the larger of 0.003 and twice the corresponding mute error. Per-case files retain candidate losses and decoded predictions. Clipping, tail checks and repeat-render variability can limit the usable sample. Equal native render counts do not imply equal CPU time for the three representations.

## Execution

From the primary asset checkout, invoke this branch's `research/training/reports/scripts/start_issue197.ps1` with `-Workspace` pointing to the primary checkout and `-Output` pointing to a dedicated run directory. The launcher uses the existing bench Python, native Vital environment, corpus snapshot artifacts, W8D16 bank, and Issue #195 caches. Source and validation experiments write separate output directories. A short integration run can be invoked with `run_issue197.py --workspace <assets> --output <smoke-dir> --smoke`.

The worker caches each newly rendered training family and completed evaluation case. Relaunch with the same experiment revision and asset snapshot to resume. The scoring report, per-case predictions, scope inventory and validation plot appear in the run directory. Session timing excludes Windows standby. The desktop monitor reads status and event files and stays open until manually closed. Its controls operate the display only.
