# Issue 200 · Can a predicted Vital patch respond correctly to an LFO edit?

These runners implement the five priorities in [Issue #200](https://github.com/noisedoctrine/obruxo/issues/200). They share the existing Vital renderer and reuse Issue 198 training features and Issue 195/197 spectra where compatible.

[Results and validation curves](issue200_lfo_experiments/REPORT.md)

| Runner | Comparison | Primary measurement |
|---|---|---|
| assignments | Off, A only, B only and both, plus repeat and whole oscillator swap controls. Compare stereo features and available cached CLAP features on the same accepted quartets. | Both sides of a route move correctly assigned. Report all cases, measurable moves, and swap equivalence separately. |
| components | Audio alone, true oscillator descriptors, and jointly predicted descriptors and routes. The descriptors summarize authored harmonics, transpose, tuning and pan. | Paired oscillator assignment and route F1. Align a component and its routes together. |
| temporal | Simple-host and corpus-host ridge regressors, crossed with both test domains and compared with the training-mean curve. | Trace and curve error, plus a single changed-MIDI render per prediction with repeat and route-off controls. |
| paired-edits | The chosen Issue 198 head trained with the same paired batches and ordinary supervision, with or without a delta loss. | Correct change and all untouched endpoints, route F1 on native presets and false edits on repeat audio. |
| shared-source | A stereo audio probe predicts whether two supplied destinations share an LFO. Native playback settings, destinations and depths are held as controlled context. | Sharing accuracy and recovery after slowing the cutoff-anchored LFO by one octave of rate. Synchronized input traces are a separate panel. |

## Selection and interpretation

- Graph experiments select the flat or factored architecture using **prior validation curves** and refit every arm from scratch. Matched seeds use the same batches and train for the same number of optimizer updates within a comparison. Checkpoints use validation-only selection.
- Issue 198 families retain their original train, validation and test assignments. A family hash reserves a prospective confirmation subset from prior training groups before Issue 200 fitting. The subset has been exposed to the earlier project and is held out from the new models. The temporal runner independently reserves Issue 195 groups and disallows donor-curve hash overlap between partitions.
- The graph checkpoints choose their first graph from one clip. In the joint component arm, descriptor matching maps the emitted component labels onto the known host for scoring and transfer. Transfer uses the host’s remaining preset controls. The shared-source experiment predicts a binding on a fixed two-route fixture.
- Only complete native render groups enter the assignment, sharing and matched temporal panels. Repeat-based thresholds measure a difference above renderer variation. The assignment comparison reports complete-pair denominators and the matched subset with reusable CLAP features. Those features exist only when the quartet matches prior interventions and all four clips were accepted. The existing flat and factored checkpoints also score that subset of the original Issue 198 test split.
- Case records and coverage distinguish clips from presets and families. Family intervals resample distinct held-out families. The paired edit runs also export matched differences from the audio baseline by seed and edit type.

## Launch when authorized

Run from the main assets checkout with the existing bench environment, native Vital VST3, and local cached assets. The examples below use the dedicated Issue 200 worktree.

~~~powershell
& ./tmp/issue200-code/research/training/reports/scripts/start_issue200.ps1 -Experiment assignments -Workspace (Get-Location).Path -Output ./tmp/issue200-assignments
~~~

Choose a separate new output directory per experiment. The launcher opens the existing Tk progress monitor and writes durable logs. A file named stop.request in the run directory requests a cooperative stop at the next render or training checkpoint.

The Python runner accepts preset limits, a training round/update budget, a seed, and a repeat-panel cap. Report files include REPORT.md, summary.json, cases.json, a field-level controls.jsonl, and frozen membership. Graph runs also emit checkpoint files, validation curves, first graphs, transfer metrics and paired differences.
