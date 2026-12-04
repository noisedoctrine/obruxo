# What audio revealed about Vital LFO routing

The tested heads still could not reliably move a route to the right oscillator. Supplying oscillator descriptions and training on matched edits gave little or no improvement on the edit itself. Training a temporal model on real presets improved transfer over training it on a simple patch, but a fixed average curve still scored higher. The evidence supports stopping these variants and checking whether richer audio features expose the relevant movement on a small panel before scaling. [Issue #200](https://github.com/noisedoctrine/obruxo/issues/200)

| Experiment | Decision metric | Matched result | Status |
|---|---|---|---|
| Component binding | Correct oscillator set on both recordings of a route move | **0 / 158** for audio alone, supplied descriptions, and joint prediction in both seeds | Complete |
| Paired edit training | Exact source–destination change | **0 / 779** for ordinary supervision and paired supervision in both seeds | Complete |
| Temporal LFO recovery | Changed-MIDI sound recovered on real presets | **−36.6%** trained on a simple host, **+2.9%** trained on real presets, **+6.6%** with the mean curve. **110** matched test families. | Complete |
| Oscillator assignment | Four-way accuracy and correct A/B move on both recordings | Cached CLAP probe **24.6%** vs **25%** for a fixed guess. It and all prior #198 heads got **0 / 147** moves right on both sides under their respective scoring rules. **68** test families. | Stopped. Scored from archived features and render receipts. |
| Shared LFO wiring | Shared vs independent wiring accuracy on cases with different traces | Whole-clip measurements **50.0%** vs **50%** for a fixed guess. **420** clips from **43** families. | Stopped. Scored from render receipts on a provisional family split. |

Sound recovery measures how much of the error caused by disabling the route the prediction removes on a different MIDI phrase. Zero matches disabling the route, 100% reaches the repeat-render floor, and negative scores mean the predicted patch had more error than leaving the route disabled.

## Supplying oscillator information and paired edits

The component experiment compared three heads on the same frozen CLAP and stereo features. The baseline inferred the graph from those features. Another head also received the true oscillators' harmonic descriptors, transpose, tune, and pan. The joint head predicted those descriptors and attached routes to its predicted components. Scoring could relabel whole oscillator components together with their attached routes. Training used 664 distinct presets in 282 groups. The 638 test recordings came from 164 presets in 73 groups, with 158 complete pairs in which the modulated oscillator set changed.

True descriptions lifted clip-level oscillator-set accuracy from **30.9–31.1% to 33.0–33.2%** across seeds, while joint prediction scored **30.5%** for both. The improvement with supplied descriptions did not carry over to the route move. All three arms got **0 / 158** in the test panel and **0 / 40** in confirmation on correct oscillator sets for both recordings. Edited route F1, which rewards matching source and destination together, was **18.3–19.1%** for audio alone, **19.0–20.5%** with supplied descriptions, and **20.2–21.2%** with joint prediction. Median sound recovery was negative for every arm on the **138** complete edited transfer clips. These scores describe this descriptor and head design. The larger stereo assignment comparison did not reach scoring.

The paired experiment gave both arms the same examples, paired batches, and update budget. The added term penalized differences between the predicted before/after graph changes and the target changes, with a term for untouched endpoints. Training used 1,492 presets from 461 groups. There were 297 presets in 95 test groups, with 480 adds, 283 moves, and 16 removals. Neither arm recovered the exact endpoint change on any of those pairs, and neither both got the edit right and preserved all other true endpoints. Of the **209 moves that changed the oscillator set**, the standard head got **0** in both seeds. The paired-loss head got **1** in seed 200 and **0** in seed 201. Most gains on the broader move metric came from moves where the modulated oscillator set stayed the same. Edited route F1 fell from **13.7% to 12.9%** and **14.8% to 14.0%** for the two seeds. Repeat-render stability and transfer recovery moved in opposite directions across seeds.

### What another training block bought

![Training loss and validation by optimizer update for both graph experiments](validation-curves.png)

The plotted validation score combines route F1 and oscillator-set accuracy after threshold selection. Compare arms within each panel because the panels use different cohorts. In [#198](https://github.com/noisedoctrine/obruxo/pull/199), all four model runs peaked by **300 updates** and stopped after **1,050–1,200**. Here, the audio and supplied-description component heads peaked by **300**, and the joint heads peaked at **200** and **700**, still below their matched audio baselines. The paired loss peaked at **100** and **400**, with small validation gains that did not improve the exact move score. Training loss continued falling. The same head and data setup would need a clear gain on validation route moves by roughly **600 updates** to justify more training.

## Training on real presets helps transfer, but the average curve remains ahead

The temporal experiment fit the same framewise ridge model on matched simple-host and real-preset clips. Both arms used the same **276** accepted training presets or donor cases with matched curves, MIDI, rates and depths. Route and playback controls were supplied. The task was to recover the trajectory and turn it into a 97-point editable LFO curve. This is a known-cutoff test.

| Curve prediction | Simple-host test recovery | Real-preset test recovery | Real-preset confirmation recovery |
|---|---:|---:|---:|
| Fixed training mean curve | 6.2% | **6.6%** | **1.4%** |
| Model trained on one simple host | **70.8%** | −36.6% | −46.2% |
| Model trained on varied real hosts | 11.3% | 2.9% | −3.6% |
| Common cases and families | 127 | 110 | 32 |

On real-preset test cases, training on real hosts recovered **39.5 percentage points** more than simple-host training. The paired family-bootstrap 95% interval was **+19.9 to +66.7 points**. Against the fixed curve, the difference was **−3.6 points** with a **−8.8 to +1.3** interval. The real-host model also had higher test curve error than the fixed curve, **0.310 vs 0.293** mean absolute error on the 127 complete recordings. Confirmation showed the same order. A family interval captures variation across the sampled preset families under these fitted models. It does not separately resample donor curves or training runs. The result clarifies the simple-to-real failure seen in [#197](https://github.com/noisedoctrine/obruxo/pull/201) and leaves the LFO representation choice open.

## What could be scored after stopping the two render runs

**Oscillator assignment.** Renders held the host, performance, source, control and depth fixed while the experimental route went to neither oscillator, A, B, or both. There were 614 complete training quartets, 117 validation quartets and 149 test quartets with A/B repeats. Reusing exactly matched #198 requests gave the CLAP probe **590 / 109 / 147** quartets across those splits. A logistic readout on pooled CLAP and stereo features scored **24.6%** family-balanced accuracy, with a **22.1–26.9%** interval. On the same cases, a readout using peak, RMS, release-tail RMS and channel DC values scored **24.7%**, including **1 / 147** correct A/B pairs. Retrieval and the flat and factored heads each recovered **0 / 147** exact added destination sets on both recordings after subtracting existing destinations. Among **32** test presets in **20** families where both A/B repeat pairs matched bit for bit, moving the route changed the waveform in all 32. That measures exact change. Its audible magnitude and classification from temporal stereo features remain open.

**Shared LFO.** Both patches modulated cutoff and oscillator level. In one case the controls shared an LFO, and in the other they used independent LFOs. Only the original training-family renders existed at the stop. The receipt probe made a deterministic family split inside that pool, yielding **301** training, **51** validation, and **111** provisional test presets. Four complete clips per preset and trace-separation condition balanced the labels. Family-balanced accuracy was **50.0%** for synchronized traces (**444** clips), **49.9%** for a small rate difference (**432**), and **50.0%** for different traces (**420**, 95% interval **47.9–52.2%**). Those features summarize whole clips and the release tail. The planned score from stereo time features on the original held-out families and the slowed-LFO audio intervention remain unmeasured.

## Execution and reproducibility

- The oscillator assignment and shared-source workers stopped at **1,552 / 1,628** and **920 / 3,885** processed presets. Earlier attempts hit a feature extraction bug when several mel resolutions with different frame counts were passed to an array split. The retries used the shortest FFT grid. The workers stored wave statistics and hashes in the render ledger and kept temporal features in memory. Stopping left the saved receipts and previous CLAP cache available for interim scoring.
- Tests count accepted preset variants and report independent preset groups. Multiple edits of one preset share a MIDI phrase. The retrospective shared-source split uses families within the original training pool. Its score is exploratory. The graph comparisons use two matched seeds with validation-selected checkpoints. The temporal comparison uses one deterministic ridge fit per training domain.
- [Run card](../ISSUE200_LFO_EXPERIMENTS.md) · [Stopped-run scores](stopped-scores.json) · [Stopped-run source checksums](stopped-inputs.json) · [Oscillator receipts](assignments-retry/accepted-receipts.jsonl.gz) · [Shared LFO receipts](shared-source-retry/accepted-receipts.jsonl.gz)
- Run [the replay script](../scripts/score_issue200_stopped.py) from the assets checkout with this report directory as the snapshot. The CLAP comparison also uses the local Issue #198 feature cache and predictions. The receipt snapshot preserves the request IDs, waveform hashes, and five scalar measurements needed for the preliminary scores. [Validation plot code](../scripts/plot_issue200_validation.py)
- **Component binding:** [coverage](components/coverage.json) · [raw validation](components/curves.json) · [graph and audio metrics](components/graph-and-audio.json) · [per-case scores](components/cases.json.gz) · [paired differences](components/paired-differences.json)
- **Paired edit training:** [coverage](paired-edits/coverage.json) · [raw validation](paired-edits/curves.json) · [graph and audio metrics](paired-edits/graph-and-audio.json) · [per-case scores](paired-edits/cases.json.gz) · [paired differences](paired-edits/paired-differences.json)
- **Temporal:** [training receipt](temporal/training.json) · [scores and intervals](temporal/summary.json) · [per-case scores](temporal/cases.json.gz) · [fitted playback clock](temporal/clock.json)

## Vital control scope

The statuses describe the slots varied by the fixture or learned by the model. Limits are per case. Fixed routing and other sound controls come from the host. Oscillator descriptors in the component study are context or auxiliary outputs. The renderer uses the actual host oscillators for the transfer comparisons.

| Experiment | Changeable or predicted fields | Held fixed or supplied |
|---|---|---|
| Component binding and paired edits | Direct route slots ✅ up to **8 / 64**. Route presence, source (**8 / 8** LFO choices), destination (**13** legal oscillator/filter controls) and signed depth. | LFO shape/playback ❌ **0 / 8**. Oscillator settings ❌ **0 / 3**. Sample, filters, envelopes, effects, nested routes and complex route modes stay with the host. |
| Temporal | LFO shape ✅ **1 / 8**, 97 editable coordinates recovered from the trace. The fixture adds or disables one direct cutoff route. | Playback and routing labels ❌ **0** predicted. Rate, phase, depth and cutoff destination are supplied. Other oscillator, filter, sample, envelope and effect settings stay with the host. |
| Oscillator assignment | Direct route slots ✅ up to **2 / 64** varied for the four conditions. Whole oscillator swap ✅ up to **2 / 3** where legal. The score predicts a class. | LFO shape and playback ❌ **0 / 8** varied by the A/B move. Other host controls stay fixed within that contrast. |
| Shared LFO | Direct route slots ✅ **2 / 64** in the fixture. LFO shape/playback ✅ up to **2 / 8** assigned. The receipt probe predicts source sharing. | Destinations and depths are supplied. Oscillator, filter, sample, envelope and effect parameters stay with the host. |

Machine-readable field inventories for completed runs are available for [component binding](components/controls.jsonl.gz), [paired edits](paired-edits/controls.jsonl.gz), and [temporal recovery](temporal/controls.jsonl.gz). The stopped-run intervention fields are in the [run card](../ISSUE200_LFO_EXPERIMENTS.md) and [fixture definitions](../scripts/issue200_interventions.py).
