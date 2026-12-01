# Corpus modulation routing from audio

Adding Vital feedback changed recovered modulation error by **-30.4 points at seed 193, +40.9 points at seed 733**. The effect reversed across seeds. **Editor with Vital feedback** had the highest mean recovery (15.6%) on **5 independent routed source presets**.

| Arm | Seed | Audible modulation error recovered ↑ | Endpoint F1 ↑ | Audible MEL ↓ | Test renders | Best update |
|---|---:|---:|---:|---:|---:|---:|
| One-pass edge scorer | 193 | 27.4% | 24.0% | 0.0242085 | 32 / 32 | 12,461 |
| One-pass edge scorer | 733 | -25.2% | 36.4% | 0.0417566 | 32 / 32 | 31,349 |
| Autoregressive Transformer | 193 | -14.4% | 27.3% | 0.038146 | 32 / 32 | 9,181 |
| Autoregressive Transformer | 733 | 2.8% | 47.6% | 0.0324283 | 32 / 32 | 9,481 |
| Iterative graph editor | 193 | 20.6% | 25.0% | 0.0264892 | 32 / 32 | 11,179 |
| Iterative graph editor | 733 | 0.1% | 36.4% | 0.0333167 | 32 / 32 | 2,245 |
| Editor with Vital feedback | 193 | -9.8% | 30.8% | 0.0366195 | 32 / 32 | 6,277 |
| Editor with Vital feedback | 733 | 41.1% | 36.4% | 0.0196588 | 32 / 32 | 6,290 |
| Conditional graph flow | 193 | -12.2% | 7.7% | 0.0374082 | 32 / 32 | 9,583 |
| Conditional graph flow | 733 | 5.2% | 15.4% | 0.0316134 | 32 / 32 | 3,236 |

Error recovered is the reduction in original-level stereo MEL distance against the route-free render, divided by the total route-removal error. Negative values indicate worsening. The acoustic column uses routed views whose route-removal error exceeded 0.000001. The route metric counts each root once and aligns interchangeable LFO definitions before comparison. A failed native render receives a predeclared error of max(0.001, twice the route-free error).

## Does revision help?

- Editor versus its first guess, seed 193. Mean MEL change -0.000268387, with a paired 95% family-bootstrap interval [-0.000805162, +0] over 5 families.
- Vital feedback versus graph-only editor, seed 193. Mean MEL change +0.0101304, with a paired 95% family-bootstrap interval [-0.00336579, +0.0344668] over 5 families.
- Graph editor, seed 193, recovered modulation error after 0 edits 19.8%, 1 edits 20.6%, 2 edits 20.6%, 4 edits 20.6%.
- Editor with Vital feedback, seed 193, recovered modulation error after 0 edits 19.8%, 1 edits -7.2%, 2 edits -11.0%, 4 edits -9.8%.
- Editor versus its first guess, seed 733. Mean MEL change -0.0052303, with a paired 95% family-bootstrap interval [-0.0183432, +0.00265231] over 5 families.
- Vital feedback versus graph-only editor, seed 733. Mean MEL change -0.0136579, with a paired 95% family-bootstrap interval [-0.0395218, -0.000216365] over 5 families.
- Graph editor, seed 733, recovered modulation error after 0 edits -15.6%, 1 edits 1.1%, 2 edits 0.1%, 4 edits 0.1%.
- Editor with Vital feedback, seed 733, recovered modulation error after 0 edits -15.6%, 1 edits 41.3%, 2 edits 41.8%, 4 edits 41.1%.

## Route recovery details

| Arm | Seed | Complete routes | Nested endpoints | Matched signed-depth MAE |
|---|---:|---:|---:|---:|
| Autoregressive Transformer | 193 | 0 / 5 | 0 / 0 | 0.794 |
| Autoregressive Transformer | 733 | 1 / 5 | 0 / 0 | 0.604 |
| One-pass edge scorer | 193 | 0 / 5 | 0 / 0 | 0.470 |
| One-pass edge scorer | 733 | 0 / 5 | 0 / 0 | 1.022 |
| Iterative graph editor | 193 | 1 / 5 | 0 / 0 | 0.320 |
| Iterative graph editor | 733 | 1 / 5 | 0 / 0 | 0.565 |
| Conditional graph flow | 193 | 0 / 5 | 0 / 0 | 1.573 |
| Conditional graph flow | 733 | 0 / 5 | 0 / 0 | 0.839 |
| Editor with Vital feedback | 193 | 1 / 5 | 0 / 0 | 0.646 |
| Editor with Vital feedback | 733 | 1 / 5 | 0 / 0 | 0.276 |

## Route-free controls

| Arm | Seed | Route-free presets kept route-free | Added-route rate |
|---|---:|---:|---:|
| Autoregressive Transformer | 193 | 3 / 11 | 72.7% |
| Autoregressive Transformer | 733 | 3 / 11 | 72.7% |
| One-pass edge scorer | 193 | 2 / 11 | 81.8% |
| One-pass edge scorer | 733 | 8 / 11 | 27.3% |
| Iterative graph editor | 193 | 0 / 11 | 100.0% |
| Iterative graph editor | 733 | 1 / 11 | 90.9% |
| Conditional graph flow | 193 | 3 / 11 | 72.7% |
| Conditional graph flow | 733 | 6 / 11 | 45.5% |
| Editor with Vital feedback | 193 | 0 / 11 | 100.0% |
| Editor with Vital feedback | 733 | 1 / 11 | 90.9% |

The editors often wrote routes into source patches with none. Training augmented real route-free backgrounds with active graphs and left 489 route-free recordings in training. The held-out panel has 5 routed patches. A larger native routed cohort and calibrated route presence are needed before selecting an architecture.

## Validation and data

![Validation curves and best development checkpoints](validation.png)

The training loop ran for **148.69 minutes** across 8 rounds, including native development renders. Preparation and final testing were timed separately. Stars mark each seed’s selected development checkpoint.

- Dev contains 18 independent source presets and 18 records, of which 5 have active routes.
- Test contains 16 independent source presets and 16 records, of which 5 have active routes.
- Train contains 87 independent source presets and 2228 records, of which 1739 have active routes.

10 training roots had routes in the original preset. The training records span 8 labeled topologies and 1298 distinct preset/graph combinations.

Training variants permute MIDI, signed depths and legal LFO assignments, and transplant training-only routing graphs onto real route-free patch backgrounds. Test targets retain the original routing and use two transfer performances. Original instrument and LFO settings are available as conditioning and in the reconstructed patch.

Counts, native QA, individual metrics and the exact timing traces are archived with the report. No source presets or audio are included. [Evidence](evidence.json.gz) · [Per-arm Vital scope](CONTROL_SCOPE.md) · [Control inventory](controls.jsonl.gz)

## Execution and reproducibility

Early stopping ended 10 of 10 seed runs before the time cap. Each selected checkpoint was restored for scoring.
Corpus preparation starts with the native rendering stage and includes feature caching. Execution times and rejection counts are in the machine-readable evidence.
[Run card](../ISSUE193_CORPUS_ROUTING_CARD.md) · [Issue #193](https://github.com/noisedoctrine/obruxo/issues/193)
