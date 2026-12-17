# Issue 193 · Three-times routing continuation

Does extending the original CLAP routing decoders to 720 supervised updates, with more varied training data, improve playable patch recovery on fresh roots? Does native audio preference help over continued labels after the larger supervised run? These are prospective questions. [Issue #193](https://github.com/noisedoctrine/obruxo/issues/193)

## Data and control scope

Keep the original codec, CLAP checkpoint, feature extraction and decoder architectures. The model changes up to two LFOs and six routes in the same native slots, alongside the same three base controls. All heads emit 97 values over 27 controls. Keep the fixed trigger and free-rate settings, three known shapes, legal depth references to a direct route, and linear maps. No general graph rewiring, cycles, effects or PresetShare corpus labels enter this experiment. [Original control inventory](issue193_clap_routing/controls.jsonl.gz)

Train on 384 roots and 768 source recordings. Reuse 128 original training roots with verified receipts and add 256 fresh roots. Reserve 48 entirely fresh development roots and 96 entirely fresh test roots. Use two distinct performances per root and disjoint MIDI and patch IDs across splits and the previous evaluation panels. The fresh input and transfer views balance held notes, repeated notes, legato melodies, arpeggios and two-note chords. Independently vary tempo, duration, velocity, register and interval patterns. Rotate active sources across both LFO slots. Vary route count from zero through six, use one or two depth routes where legal, and vary destinations, signs, depths, phases, rates and shapes. Report the actual distributions and how many fresh test graph signatures were unseen in training. The authored graph families are shared across splits.

## Training and selection

- Start each supervised decoder from its own verified update-240 checkpoint. Original optimizer state was unavailable. Reset AdamW for both with learning rate 0.0005, batch size 16 and a shared new shuffle seed. Make 480 new updates per arm for 720 total.
- Render both decoders on the same 48 changed-MIDI development cases at cumulative updates 240, 400, 560 and 720. Choose the shared post-training anchor by accepted render count, then by mean original-level MEL-log1p.
- Rank four candidate routes per training root using real Vital on its second performance. Start with 90 fresh roots balanced across the five nonempty topology families. Use the fixed 30-root reserve only if needed. Select the first 72 roots with genuinely distinct candidate scores from the interleaved roster. Continue the chosen model twice from the same checkpoint, with 60 updates on these same roots. The first arm trains on patch labels and the second on native render preferences. Both keep the base and LFO neural outputs frozen.
- Render the continuation branches at additional updates 20, 40 and 60 on the same development cases. Score both original and both 720-update supervised models, both continuation endpoints, and the selected anchor if distinct on all 96 fresh test roots. Include the selected model's predicted base and LFO state with all routes removed, plus a separate known-source-base no-route control.
- Use the original-level native MEL metric and complete route recovery with normalized amount tolerance 0.15. Report endpoint precision and recall, paired patch-root bootstrap intervals, and comparisons by input performance style. The fresh development curve governs the anchor choice. Keep test results independent of that selection.

The maximum planned workload is 2,816 new native renders, with 800 source renders, 672 development renders, 360 ranking renders plus up to 120 reserve renders, and at most 864 held-out renders. The runner preserves the original artifacts and writes its checkpoints, frozen plans, cases, and receipts to a separate output. [Scaled runner](scripts/run_issue193_scale.py)

## Reproduce locally

Run from the primary checkout after completing the [original run](ISSUE193_CLAP_ROUTING_CARD.md#local-command). The command reads the original WAVs and receipts and writes to a fresh scaled output directory. It reuses the original feature rows by exact audio hash.

~~~powershell
$obruxoPrimary = (Get-Location).Path
$obruxoCheckpoints = Join-Path $obruxoPrimary 'research/modelling/frozen_encoder_retrieval/local_checkpoints'
$obruxoBench = Join-Path $obruxoCheckpoints 'bench-env/Scripts/python.exe'
$obruxoNative = Join-Path $env:USERPROFILE 'miniforge3/envs/obruxo-data-generation/Lib/site-packages'
$obruxoOriginal = Join-Path $obruxoPrimary 'tmp/issue193-authored-rebuild'
$obruxoScaled = Join-Path $obruxoPrimary 'tmp/issue193-authored-scale-rebuild'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& $obruxoBench -B research/training/reports/scripts/run_issue193_scale.py --source $obruxoOriginal --output $obruxoScaled --checkpoint-root $obruxoCheckpoints --native-site $obruxoNative --workers 4
~~~

The [scaled report exporter](scripts/export_issue193_scale.py) can verify the saved scores from the original render ledger or its gzip archive.
