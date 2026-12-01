# Control scope

## One-pass route predictor

| Vital control family | Editable / inventoried |
|---|---:|
| Routing endpoints and attributes ✅ | 96 / 384 |
| Chorus ❌ | 0 / 12 |
| Compression ❌ | 0 / 20 |
| Delay ❌ | 0 / 12 |
| Distortion ❌ | 0 / 8 |
| EQ ❌ | 0 / 13 |
| Envelopes ❌ | 0 / 54 |
| Flanger ❌ | 0 / 9 |
| LFO settings and curves ❌ | 0 / 104 |
| Main filters and FX filter ❌ | 0 / 47 |
| Oscillators and waveforms ❌ | 0 / 93 |
| Phaser ❌ | 0 / 10 |
| Random sources ❌ | 0 / 32 |
| Reverb ❌ | 0 / 13 |
| Route bypass and custom maps ❌ | 0 / 128 |
| Sampler and assets ❌ | 0 / 12 |
| Voice, global and performance controls ❌ | 0 / 28 |

The head emits 17 route-count logits and 371 outputs per route query for up to 16 queries. Training uses route count classification and masked native-field supervision.

## Graph editor

| Vital control family | Editable / inventoried |
|---|---:|
| Routing endpoints and attributes ✅ | 96 / 384 |
| Chorus ❌ | 0 / 12 |
| Compression ❌ | 0 / 20 |
| Delay ❌ | 0 / 12 |
| Distortion ❌ | 0 / 8 |
| EQ ❌ | 0 / 13 |
| Envelopes ❌ | 0 / 54 |
| Flanger ❌ | 0 / 9 |
| LFO settings and curves ❌ | 0 / 104 |
| Main filters and FX filter ❌ | 0 / 47 |
| Oscillators and waveforms ❌ | 0 / 93 |
| Phaser ❌ | 0 / 10 |
| Random sources ❌ | 0 / 32 |
| Reverb ❌ | 0 / 13 |
| Route bypass and custom maps ❌ | 0 / 128 |
| Sampler and assets ❌ | 0 / 12 |
| Voice, global and performance controls ❌ | 0 / 28 |

The head emits four action logits, 16 route-index logits and 371 shared route outputs per step. Training uses supervised repair actions on corrupted graphs.

## Editor with Vital feedback

| Vital control family | Editable / inventoried |
|---|---:|
| Routing endpoints and attributes ✅ | 96 / 384 |
| Chorus ❌ | 0 / 12 |
| Compression ❌ | 0 / 20 |
| Delay ❌ | 0 / 12 |
| Distortion ❌ | 0 / 8 |
| EQ ❌ | 0 / 13 |
| Envelopes ❌ | 0 / 54 |
| Flanger ❌ | 0 / 9 |
| LFO settings and curves ❌ | 0 / 104 |
| Main filters and FX filter ❌ | 0 / 47 |
| Oscillators and waveforms ❌ | 0 / 93 |
| Phaser ❌ | 0 / 10 |
| Random sources ❌ | 0 / 32 |
| Reverb ❌ | 0 / 13 |
| Route bypass and custom maps ❌ | 0 / 128 |
| Sampler and assets ❌ | 0 / 12 |
| Voice, global and performance controls ❌ | 0 / 28 |

The head emits four action logits, 16 route-index logits and 371 shared route outputs per step. Training uses same supervised repairs conditioned on current native audio.
