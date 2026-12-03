# Editable LFO recovery

The temporal model recovered modulation on the simple patch and failed to transfer to real patches. With the cutoff route, rate, phase and depth supplied, recovery fell from **72.6%** on the simple host to **−29.1%** on the corpus. Searching with native renders recovered some of the effect. The best tested corpus result in the known-route panel was **41.6%** with splines, compared with **39.9%** with a grid and **33.6%** with the codebook.

Scores measure how much changed-MIDI mel error a prediction removes relative to disabling the experimental route. Zero matches the muted control. One hundred percent reproduces the reference sound. Gains over the training mean use the same denominator.

## Known routing and playback controls

| Arm | Simple patch recovery | Corpus recovery | Corpus gain over mean (pp) | Corpus shape MAE |
|---|---:|---:|---:|---:|
| off | 0.0% | 0.0% | -5.6 | — |
| mean_supplied | 2.8% | 5.6% | +0.0 | 0.298 |
| temporal | 72.6% | -29.1% | -34.7 | 0.390 |
| grid_revised | 52.2% | 39.9% | +34.3 | 0.180 |
| spline_revised | 55.4% | 41.6% | +36.0 | 0.182 |
| code_revised | 46.6% | 33.6% | +28.0 | 0.194 |

Matched valid cases: simple 48/48, corpus 45/48.

## Joint routing and playback controls

| Arm | Simple patch recovery | Corpus recovery | Corpus gain over mean (pp) | Corpus shape MAE |
|---|---:|---:|---:|---:|
| off | 0.0% | 0.0% | +14.4 | — |
| mean_blind | -5.1% | -14.4% | +0.0 | 0.300 |
| mean_supplied | 4.0% | 0.4% | +14.8 | 0.300 |
| retrieve_first | 28.4% | -42.3% | -27.9 | 0.378 |
| retrieve_ranked | 48.2% | 14.2% | +28.6 | 0.305 |
| retrieve_revised | 49.8% | 19.5% | +33.9 | 0.304 |
| retrieve_oracle | 53.9% | 24.3% | +38.7 | 0.314 |
| flow_first | -6.7% | -21.0% | -6.6 | 0.345 |
| flow_ranked | 42.3% | 15.6% | +30.0 | 0.323 |
| flow_revised | 52.2% | 16.8% | +31.2 | 0.322 |
| flow_oracle | 52.9% | 20.0% | +34.4 | 0.302 |

Matched valid cases: simple 48/48, corpus 44/48.

The temporal readout trains on the simple host. Flow and retrieval use domain-specific training audio. The known panel supplies the cutoff destination, phase, rate and depth. The joint panel supplies the host, source slot and starting phase. Corpus and simple targets share donor shapes and MIDI. Each panel has its own complete-case denominator. The simple domain has one host. The test donors come from the previous held-out fold. Per-case files include failed renders and candidate losses, allowing checks for selection bias.

First is the unranked proposal. Ranked and revised use only input MIDI. Oracle picks among the initial proposals using the evaluation performance and is an upper-bound diagnostic. Mean supplied uses the correct controls. Mean blind uses fixed cutoff, rate and depth.

The simple-host model was trained on one timbre. Issue #200 separates training domain from evaluation domain by fitting the same temporal model on simple and real hosts. The present results support that comparison and leave the choice of curve representation open.

[Metrics and valid counts](summary.json) · [Frozen membership](protocol.json) · [Validation history](fits.json) · [Scope](CONTROL_SCOPE.md) · [Control inventory](controls.jsonl.gz)

![Flow validation](validation.png)
