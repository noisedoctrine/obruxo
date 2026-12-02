# Issue 198 · Predict an editable LFO routing graph from audio

Can audio identify which oscillator is being modulated when two oscillators are active? This experiment trains two matched heads and checks the first graph each emits. The worker writes the findings, matched comparison, control scope and validation curves after scoring.

## Run on Windows

From the repository root, use the pinned encoder environment and a local Vital VST3. The workspace contains the corpus and checkpoint files.

~~~powershell
& ./research/training/reports/scripts/start_issue198.ps1 -Workspace (Get-Location).Path -Output ./tmp/issue198-routing -FeatureDevice xpu
~~~

The monitor reads durable status and event logs. Its controls affect the display. A file called `stop.request` in the output directory requests a cooperative worker stop. A restart reuses the scan and completed per-preset feature caches. Use a fresh output directory when changing the data or run settings.

## What the comparison measures

- Both heads predict up to eight unordered routes. A route contains presence, the LFO source, the destination and a signed depth. Flat predicts one of 13 destinations. Factored combines a component score and a shared control score over the same 13 legal pairs.
- The editable subset consists of direct LFO routes into level, pan or tune on three oscillators and cutoff or resonance on two filters. Routes with complex modes, protected dependencies or controls outside that list remain in the source background. Audio transfer supplies that background, including LFO shapes and rates.
- Splits group authors, normalized fallback names and identical patch backgrounds before rendering any variations. The test separately scores the native presets and their matched edits. Edits add, remove or move one route with the same MIDI phrase.
- Both heads use the same CLAP music temporal embeddings, stereo envelope features, route matching loss, and validation checkpoint selection across two matched seeds. They train on alternating blocks with per-arm early stopping. Windows standby is excluded from the training clock.
- The blind arms and native preset retrieval use audio features alone. A diagnostic supplies the active component list to the same checkpoints. A single held-out MIDI render evaluates each blind prediction.

`status.json` shows the current stage. `data-summary.json` counts accepted audio and distinct inputs. `graph-results.json` contains first-graph metrics, the paired family intervals, and intervention scores. `results.json` adds transfer results. `REPORT.md`, `validation-curves.png`, and `controls.jsonl` summarize the run.
