# Vital control scope

### One-pass edge scorer

| Vital control family | Editable fields / inventoried |
|---|---:|
| Route connections and signed depths ✅ | 18 / 192 |
| Chorus ❌ | 0 / 12 |
| Compressor ❌ | 0 / 20 |
| Delay ❌ | 0 / 12 |
| Distortion ❌ | 0 / 8 |
| Envelopes ❌ | 0 / 54 |
| Eq ❌ | 0 / 13 |
| Filters ❌ | 0 / 47 |
| Flanger ❌ | 0 / 9 |
| LFOs and native curves ❌ | 0 / 104 |
| Oscillators ❌ | 0 / 93 |
| Phaser ❌ | 0 / 10 |
| Random sources ❌ | 0 / 32 |
| Reverb ❌ | 0 / 13 |
| Route flags and remaps ❌ | 0 / 320 |
| Sampler ❌ | 0 / 12 |
| Voice, performance, macros and global settings ❌ | 0 / 28 |

The shared representation emits 360 edge logits plus 360 signed-depth estimates per pass. The training signal is edge presence BCE and signed depth MSE.

### Autoregressive Transformer

| Vital control family | Editable fields / inventoried |
|---|---:|
| Route connections and signed depths ✅ | 18 / 192 |
| Chorus ❌ | 0 / 12 |
| Compressor ❌ | 0 / 20 |
| Delay ❌ | 0 / 12 |
| Distortion ❌ | 0 / 8 |
| Envelopes ❌ | 0 / 54 |
| Eq ❌ | 0 / 13 |
| Filters ❌ | 0 / 47 |
| Flanger ❌ | 0 / 9 |
| LFOs and native curves ❌ | 0 / 104 |
| Oscillators ❌ | 0 / 93 |
| Phaser ❌ | 0 / 10 |
| Random sources ❌ | 0 / 32 |
| Reverb ❌ | 0 / 13 |
| Route flags and remaps ❌ | 0 / 320 |
| Sampler ❌ | 0 / 12 |
| Voice, performance, macros and global settings ❌ | 0 / 28 |

The shared representation emits 361 edge/STOP logits plus 360 depth values per decoding position. The training signal is edge/STOP cross-entropy and signed depth MSE.

### Iterative graph editor

| Vital control family | Editable fields / inventoried |
|---|---:|
| Route connections and signed depths ✅ | 18 / 192 |
| Chorus ❌ | 0 / 12 |
| Compressor ❌ | 0 / 20 |
| Delay ❌ | 0 / 12 |
| Distortion ❌ | 0 / 8 |
| Envelopes ❌ | 0 / 54 |
| Eq ❌ | 0 / 13 |
| Filters ❌ | 0 / 47 |
| Flanger ❌ | 0 / 9 |
| LFOs and native curves ❌ | 0 / 104 |
| Oscillators ❌ | 0 / 93 |
| Phaser ❌ | 0 / 10 |
| Random sources ❌ | 0 / 32 |
| Reverb ❌ | 0 / 13 |
| Route flags and remaps ❌ | 0 / 320 |
| Sampler ❌ | 0 / 12 |
| Voice, performance, macros and global settings ❌ | 0 / 28 |

The shared representation emits 360 edge logits plus 360 signed-depth estimates per pass. The training signal is repair corrupted graphs with edge presence BCE and signed depth MSE.

### Editor with Vital feedback

| Vital control family | Editable fields / inventoried |
|---|---:|
| Route connections and signed depths ✅ | 18 / 192 |
| Chorus ❌ | 0 / 12 |
| Compressor ❌ | 0 / 20 |
| Delay ❌ | 0 / 12 |
| Distortion ❌ | 0 / 8 |
| Envelopes ❌ | 0 / 54 |
| Eq ❌ | 0 / 13 |
| Filters ❌ | 0 / 47 |
| Flanger ❌ | 0 / 9 |
| LFOs and native curves ❌ | 0 / 104 |
| Oscillators ❌ | 0 / 93 |
| Phaser ❌ | 0 / 10 |
| Random sources ❌ | 0 / 32 |
| Reverb ❌ | 0 / 13 |
| Route flags and remaps ❌ | 0 / 320 |
| Sampler ❌ | 0 / 12 |
| Voice, performance, macros and global settings ❌ | 0 / 28 |

The shared representation emits 360 edge logits plus 360 signed-depth estimates per pass. The training signal is repair corrupted graphs conditioned on current Vital render features.

### Conditional graph flow

| Vital control family | Editable fields / inventoried |
|---|---:|
| Route connections and signed depths ✅ | 18 / 192 |
| Chorus ❌ | 0 / 12 |
| Compressor ❌ | 0 / 20 |
| Delay ❌ | 0 / 12 |
| Distortion ❌ | 0 / 8 |
| Envelopes ❌ | 0 / 54 |
| Eq ❌ | 0 / 13 |
| Filters ❌ | 0 / 47 |
| Flanger ❌ | 0 / 9 |
| LFOs and native curves ❌ | 0 / 104 |
| Oscillators ❌ | 0 / 93 |
| Phaser ❌ | 0 / 10 |
| Random sources ❌ | 0 / 32 |
| Reverb ❌ | 0 / 13 |
| Route flags and remaps ❌ | 0 / 320 |
| Sampler ❌ | 0 / 12 |
| Voice, performance, macros and global settings ❌ | 0 / 28 |

The shared representation emits 360 edge logits plus 360 signed-depth velocities per step. The training signal is discrete edge replacement and continuous signed-depth flow matching.
