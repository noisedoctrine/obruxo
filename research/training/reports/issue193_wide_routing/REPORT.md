# Broad corpus modulation routing

On unseen performances from **43 routed test presets with measurable modulation**, the effect of adding native feedback was **+6.4 points at seed 193, -6.5 points at seed 733** compared with graph-only editing. The paired estimates for revision and listening are below.

| Arm | Seed | Modulation error recovered ↑ | Endpoint F1 ↑ | Complete routes ↑ | Route-free kept | Accepted renders |
|---|---:|---:|---:|---:|---:|---:|
| One-pass route predictor | 193 | -14.9% | 9.0% | 4 / 190 | 11 / 18 | 119 / 128 |
| One-pass route predictor | 733 | -12.9% | 6.6% | 6 / 190 | 7 / 18 | 124 / 128 |
| Graph editor | 193 | -14.7% | 8.8% | 6 / 190 | 7 / 18 | 124 / 128 |
| Graph editor | 733 | 3.0% | 9.0% | 6 / 190 | 7 / 18 | 123 / 128 |
| Editor with Vital feedback | 193 | -8.2% | 10.5% | 7 / 190 | 11 / 18 | 123 / 128 |
| Editor with Vital feedback | 733 | -3.5% | 6.9% | 7 / 190 | 9 / 18 | 122 / 128 |

Recovered error is the fraction of baseline route-removal stereo spectral error restored by the model. Negative values mean the prediction increased error. Endpoint F1 uses dependency-aware alignment. Complete routes require the correct endpoints and mode flags and at most 0.15 normalized depth and power error. Native failures use the predeclared error of max(0.003, twice the matched no-route error).

## Revision and listening

- Graph editor versus its initial guess, seed 193. -8.9 percentage points of recovered error. Paired 95% family-bootstrap interval [-23.9, +0.1] over 43 groups.
- Vital feedback versus graph-only editor, seed 193. +6.4 percentage points of recovered error. Paired 95% family-bootstrap interval [-3.2, +21.7] over 43 groups.
- Graph editor versus its initial guess, seed 733. +31.1 percentage points of recovered error. Paired 95% family-bootstrap interval [+7.5, +59.6] over 43 groups.
- Vital feedback versus graph-only editor, seed 733. -6.5 percentage points of recovered error. Paired 95% family-bootstrap interval [-19.5, +3.6] over 43 groups.
- Graph editor, seed 193, recovered error by edit step. step 0 -5.8%, step 1 -10.4%, step 2 -13.9%, step 3 -14.7%.
- Editor with Vital feedback, seed 193, recovered error by edit step. step 0 -5.8%, step 1 -6.5%, step 2 -5.4%, step 3 -8.2%.
- Graph editor, seed 733, recovered error by edit step. step 0 -28.1%, step 1 -24.7%, step 2 -2.0%, step 3 3.0%.
- Editor with Vital feedback, seed 733, recovered error by edit step. step 0 -28.1%, step 1 -24.8%, step 2 -15.2%, step 3 -3.5%.

## Depth and nested routes

| Arm | Seed | Matched normalized depth MAE | Nested endpoints recovered |
|---|---:|---:|---:|
| One-pass route predictor | 193 | 0.405 | 0 / 10 |
| One-pass route predictor | 733 | 0.268 | 0 / 10 |
| Graph editor | 193 | 0.235 | 0 / 10 |
| Graph editor | 733 | 0.226 | 0 / 10 |
| Editor with Vital feedback | 193 | 0.264 | 0 / 10 |
| Editor with Vital feedback | 733 | 0.172 | 0 / 10 |

Nested-route performance is descriptive on the available test cohort.

## Dataset

| Split | Independent source presets | Qualified examples | Audible routed roots / families | Nested roots |
|---|---:|---:|---:|---:|
| Training | 674 | 2366 | — | 79 |
| Development | 65 | 65 | 55 / 55 | 9 |
| Locked test | 64 | 64 | 43 / 43 | 6 |

Training examples cover 864 typed topologies. Augmentation permutes or scales depths and removes legal leaves on training source presets. Validation and test preserve the native source graphs. All models receive the other synth settings and the native LFO shapes, so the inference task isolates routing.

## Execution and reproducibility

The training loop took **95.53 minutes** including native checkpoint selection across 11 rounds. 6 of 6 seed runs reached early stopping. Locked test scoring took 14.91 minutes. Stars mark the checkpoints used for test.

![Native development curves](validation.png)

[Run card](../ISSUE193_WIDE_ROUTING_CARD.md) · [Control scope](CONTROL_SCOPE.md) · [Exact control inventory](controls.jsonl.gz) · [Per-view test evidence](evidence.json.gz)
