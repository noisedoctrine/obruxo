# Issue 174 · Frozen encoder inverse heads

Fit all nine audio-to-patch heads on the same labels and compare the sounds of their playable patches in Vital. Keep the first run small enough to see whether the models beat the fixed template and whether the leading candidates still sound close when the same patch plays changed MIDI. [Issue 174](https://github.com/noisedoctrine/obruxo/issues/174)

| Frozen encoder | MLP | Transformer | Conformer |
| --- | --- | --- | --- |
| CIR AST | Train | Train | Train |
| LAION CLAP Music HTSAT | Train | Train | Train |
| Vital JEPA V7 | Train | Train | Train |

## Data and scoring

- Use 192 original clips from 96 authored training roots, two performances per root drawn from the 16 training MIDIs in the #172 manifest. Reuse the labeled recipes and render missing original recordings. The #172 pair cache contains sparse spectral and envelope measurements.
- Use 24 authored development roots with two performances drawn from the separate 16-performance #172 new-MIDI bank. Verify each of the 48 stored target recordings against its native receipt. Use the first assigned performance as the inverse model input and the second only to evaluate transfer. The frozen plan records the exact assignment. The basic confirmation and test reservations stay outside the pilot. The authored pool reduces the direct preset-overlap concern for JEPA V7. Its pretraining split was unpublished, so exact independence cannot be established. [Prior JEPA V7 corpus audit](../../modelling/frozen_encoder_retrieval/reports/VITAL_JEPA_V7_COMPARISON.md)
- Render the same hard-decoded prediction on the reference and changed MIDI with the native fixed-phase Vital profile. Compare original-level and full-clip RMS gain-matched stereo MR-STFT against the corresponding reference. Record envelope, level, stereo and render-failure diagnostics. Include the fixed basic template. Use paired patch-root intervals conditional on this MIDI bank and training seed.

## Training and decision

Use the production basic 14-output codec. The active-control loss is masked continuous MSE plus the two categorical cross-entropies. Each head gets 200 AdamW updates at learning rate 0.001, batch size eight, gradient norm cap 5 and seed 174. Use a common shuffled example order and score parameter loss every 25 updates. Cache the encoder features once and reuse them across its three heads.

Read normalized contextual CIR AST patch and special tokens, the last normalized HTSAT grid before clip or frequency pooling, and all contextual JEPA V7 global and patch tokens. Each adapter reduces the grid to 16 time bins with up to four ordered frequency bands. Every source token contributes. Preserve native padding for all three encoders and append separate projected global tokens where present. The three heads for each encoder receive the same tensors. Use width 64, two residual blocks per head, a learned position embedding, and a shared mean/max readout. The machine-readable `plan.json` records verified native and reduced tensor shapes, checkpoint digests and exact trainable parameter counts before training.

| Encoder | Contextual grid and global tokens | Reduced sequence plus globals | Parameters (MLP / Transformer / Conformer) |
| --- | --- | --- | ---: |
| CIR AST | 10 × 85 × 768 and 2 × 768 | 16 × 3,072 and 2 × 768 | 338,190 / 338,702 / 340,558 |
| CLAP HTSAT | 2 × 32 × 1,024 | 16 × 2,048 | 221,262 / 221,774 / 223,630 |
| Vital JEPA V7 | 8 × 32 × 384 and 4 × 384 | 16 × 1,536 and 4 × 384 | 212,366 / 212,878 / 214,734 |

Give the pilot up to 60 minutes and at most 672 new renders. A candidate merits a larger run when it produces valid patches and its paired original-level MR-STFT improvement over the template has a 95% interval below zero on reference and transfer. Use paired arm differences and cost to decide which candidates to carry forward. Treat closely spaced results on this single-seed panel as unresolved. Retain all nine checkpoints, curves, exact patch settings, per-case native scores and listening audio.

## Reproduce the pilot

From the primary checkout, run the script below in the experiment worktree with the pinned `bench-env` Python. Point `--source` to the primary checkout and `--native-site` to `obruxo-data-generation/Lib/site-packages`. Use `--audit-only` to verify the retained audio and encoder taps without fitting heads. The run directory contains `plan.json`, `status.json`, `events.log`, and the renderer receipts. [Runner](scripts/run_issue174_inverse.py)
