# Vital modulation routing probes

Can audio reveal where an LFO is routed on a new patch? The validation-selected readout (clap) achieved **33.7%** four-way balanced accuracy across **132 held-out preset families** versus **25% chance**. The 95% family-bootstrap interval was 30.7% to 36.7%.

| Probe readout | Off | Cutoff | Pitch | Volume | Balanced accuracy | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| cues | 14.4% | 45.5% | 18.9% | 27.3% | 26.5% | 24.8% to 28.2% |
| mel | 11.4% | 50.8% | 23.5% | 19.7% | 26.3% | 24.4% to 28.2% |
| lfonet | 18.2% | 50.8% | 21.2% | 17.4% | 26.9% | 24.8% to 29.0% |
| clap | 29.5% | 52.3% | 28.0% | 25.0% | 33.7% | 30.7% to 36.7% |
| metadata | 95.5% | 0.0% | 4.5% | 0.0% | 25.0% | 25.0% to 25.0% |
| mel_average | 6.8% | 47.7% | 20.5% | 26.5% | 25.4% | 24.1% to 26.7% |
| mel_shuffle | 19.7% | 23.5% | 28.0% | 22.0% | 23.3% | 19.7% to 26.9% |
| shuffled_labels | 25.8% | 26.5% | 20.5% | 22.0% | 23.7% | 22.2% to 25.0% |

Matched input-window measurements cleared the repeat-noise and relative-energy threshold on 47/132 cutoff, 29/132 pitch and 30/132 volume interventions.

- All routes audible. 35.0% accuracy across 15 families.
- One or more quiet. 33.5% accuracy across 117 families.

## Transfer and curve recovery

- Shape substitution panel with core curves. Recall by destination was 50.0%, 38.9%, 22.2% across 36 families.
- Shape substitution panel with shape curves. Recall by destination was 47.2%, 41.7%, 25.0% across 36 families.
- MIDI A. 38.6% accuracy across 35 matched families.
- MIDI B. 27.1% accuracy across 35 matched families.
- MIDI A+B. 32.9% accuracy across 35 matched families.
- Curve prediction from known cutoff. On 37 substitute curves the MSEs were mean 0.1164, eight 0.1245, grid 0.1242.
- Known-cutoff shape identification. 45.9% accuracy on three categories and 44.6% recall on the ramp directions across 37 families.
- Two-destination panel. 2.0% exact destination sets across 51 rendered pairs. Per-edge rates and distances are in the results.

## Execution and reproducibility

Eligibility followed the reviewed snapshot. Interventions preserve other modulation routes in each source background. Off refers to the experimental LFO route. The classifier predicts the experimental edit. Transfer subsets are exploratory.

Complete quartets were {'train': 311, 'dev': 79, 'test': 132} from requested families {'train': 398, 'dev': 99, 'test': 166}. Incomplete or rejected quartets are visible in the render ledger. Quiet accepted renders remain in the primary panel. Controls and actual patch labels are available in the inventory and manifest.

![Validation accuracy versus independent training families](learning-curve.png)

[Results](results.json) · [Manifest](manifest.json.gz) · [Render outcomes](renders.jsonl.gz) · [Vital control scope](CONTROL_SCOPE.md) · [Control inventory](controls.jsonl.gz)
