# Training contracts, online pilot and trainer

## Sharing batches across candidates

By default, render each input once and share its frozen features across all candidates in a comparison. This saves work and ensures that random synth state cannot give one candidate a different target sound. Only share features when the encoder, weights, preprocessing, augmentations and input are identical. When testing different encoders, share the source audio and encode separately.

Keep weights, optimizer moments and validation scores independent. Compare at equal example counts on a fixed validation set. Record how many updates each model receives and retire candidates at the experiment's planned stopping points. With a fixed wall-clock budget, log time as well as examples.

For identical, buffer-free heads on a common optimizer schedule, start with a small vectorized group and check against a no-training baseline. The [XPU benchmark](reports/shared_batch_xpu/REPORT.md) tested independent Stage A MLPs with one frozen CLAP encoder. Different architectures, individual learning rates or independent stopping schedules can use separate updates on the same batch.

```python
from obruxo_training.shared_heads import VectorizedHeads

# make_head creates a new head on the target device each time.
heads = VectorizedHeads(make_head, count=8)
optimizer = torch.optim.AdamW(heads.parameters(), lr=0.001)
for features, labels in batches:
    optimizer.zero_grad(set_to_none=True)
    predictions = heads(features, None)
    losses = torch.vmap(loss_per_head, in_dims=(0, None))(predictions, labels)
    losses.sum().backward()
    optimizer.step()
```

Each loss is a scalar averaged over one model's batch. Summing keeps the gradient scale independent of group size. Export one model with `heads.head_state(i)`. To resume the whole group, save the stacked parameters and optimizer state together. Avoid global gradient clipping across heads. Masking a stopped head's loss alone can still let AdamW move its weights.

## Current training evidence

The [shared-batch inverse objective study](reports/issue205_inverse_objectives/REPORT.md) found that matched log-mel and pitch class with a separate loudness loss reduced changed-MIDI log-mel error by 26.4% versus parameter supervision on 32 unseen presets. Equal-level CLAP distance worsened. The report proposes checking the neural surrogate's gradients against local edits in Vital before expanding the 23-control template.

The Issue 193 [authored CLAP routing pilot](reports/issue193_clap_routing/REPORT.md) and [three-times continuation](reports/issue193_clap_routing_scaled/REPORT.md) compare parallel and autoregressive decoding and native audio preference. The scaled autoregressive checkpoint selected on development improved route endpoint F1 from 33.3% to 39.6% on the fresh test roots. Its mean changed-MIDI sound error stayed close to the original checkpoint's, and the paired comparison left an acoustic benefit from scaling unresolved.

The [Issue 185 learning curves](reports/issue185_direct_flow_mlp/REPORT.md) extend the matched Residual MLP direct-prediction and eight-step flow runs to 8,000 updates. On the one-seed validation panel (256 clips, 64 patch roots, 16 MIDI performances), direct prediction ends at 0.5552 spectral loss versus 0.6899 for flow matching; the gap grows from +0.0691 at update 500 to +0.1347 at update 8,000. Direct remains better-supported on this panel, pending a second seed.

The [two-stage Vital surrogate pilot](reports/VITAL_SURROGATE_PILOT_RESULTS.md) compares a Transformer, Conformer, and conditioned residual MLP on 256 basic and 512 combined training patch roots. The residual MLP is the starting backbone for the expanded codec in milestone 2.

The active work follows the [spectral reconstruction plan](../modelling/TRAINING_PLAN.md) and [basic-stage protocol](STAGED_RECONSTRUCTION.md): qualify useful sound-loss gradients, then train the audio-to-patch predictor on spectral loss before expanding capabilities. Stage A retains nine continuous controls and two categorical choices, totaling 14 dense outputs. Parameter matching is an initialization/auxiliary signal. Broad codec support does not determine the prediction head.

The [fresh local runtime check](reports/CLEAN_BASIC_RUNTIME_RESULTS.md) now reproduces six audited presets after installing 36 hash-pinned dependencies in a new Windows environment. It closes the tested dependency-isolation requirement; reconstruction admission and listening remain open.

The [representation probes](reports/BASIC_REPRESENTATION_PROBES_RESULTS.md) now complete both the 404-patch cached screen and the 144-clip controlled grid. Pitch/timing remain readable from timbre features after LUFS matching, and predictions change with performance. All saved waveforms and 288 feature extractions pass the offline audit. Velocity isolation remains untested because the fixed basic template ignores velocity. The [gradient clipping repair](reports/INWARD_BASIC_GRADIENTS.md) is software-qualified separately; neither result promotes a new model.

The [first branch-specific note-removal screen](reports/BRANCH_ADVERSARY_SCREEN_RESULTS.md) now completes in 3m14s using cached audio features only. The fixed auxiliary setting leaves independent leakage probes essentially unchanged. Its relatively small encoder-gradient pressure is measured separately; full training/recovery and fresh probe results replay exactly. No inverse model or native sound fit is promoted, and the output count remains fourteen.

The [single calibrated follow-up](reports/CALIBRATED_BRANCH_SCREEN_RESULTS.md) applies roughly equal auxiliary/main gradient pressure and gives small 2.6–4.8% cached-probe MSE changes, below the unchanged 10% gates. All state and fresh readouts replay exactly; the grid and saved-head inspection do not establish successful separation. No further weight search or native trial is admitted with this setting.

Current result: the shared [trainable-input model](reports/TRAINABLE_BASIC_FIT_RESULTS.md) still fails both held-note groups, including after [level-matched analysis](reports/BASIC_LEVEL_DIAGNOSIS_RESULTS.md). The [three individual direct fits](reports/DIRECT_BASIC_CONTROL_RESULTS.md) all pass, reducing sound error 41–86% with the same controls. Before another shared-model fit, [frozen representation probes](reports/BASIC_REPRESENTATION_PROBES_RESULTS.md) check whether pitch/performance and timbre are separated and whether performance changes alter predicted patch controls. Then make one shared model learn the three cases before expanding. Keep 14 outputs and every final quality gate; no model is promoted. The [192-family reservation](reports/BASIC_CONFIRMATION_RESERVATION_RESULTS.md) remains unused. The [completion ledger](IMPLEMENTATION_STATUS.md) is authoritative; historical next-step suggestions below do not supersede it.

The [local spectral contract check](reports/BASIC_SPECTRAL_CONTRACT_RESULTS.md) passes: unpooled spectral targets/loss, straight-through Gumbel-softmax, deterministic hard export, sound-only gradient connectivity and optimizer recovery. Its 12 native renders include six exact phase-fixed repeats; 33 focused tests pass. The [local A1 helper experiment](reports/BASIC_SPECTRAL_HELPER_RESULTS.md) completed within 74 minutes and 1.50 GiB RAM, but failed useful-gradient qualification despite better forward prediction. Its artifact is refused for inverse training; seven helper tests pass. Existing `train --prediction-scope basic` still uses its implemented parameter-supervised loss. Colab work is deferred.

The [paired-control correction](reports/PAIRED_SPECTRAL_HELPER_RESULTS.md) also completed locally: 83 minutes, 1.53 GiB RAM, 508 complete training pairs and 24 exact native repeats. Guided improvements rose from 27/48 to 31/48, but direction and transfer gates still fail. Its saved training pairs expose weak attack/decay/release learning; it remains refused for inverse use. No third full fit is scheduled before that response problem is investigated.

The [time-coverage check](reports/SPECTRAL_TIME_COVERAGE_RESULTS.md) identifies one concrete weakness: some attack/release changes exist in full audio but disappear from the 16 sampled training frames. The [event-frame repair](reports/EVENT_SPECTRAL_FRAMES_RESULTS.md) now passes its 36-render preflight: it retains all tested spectral changes and complete envelopes within local resource limits. It is opt-in through `--paired-changes --event-frames`; no full retraining or helper promotion is claimed. Next is a short response-fitting check on real measurements.

That [short matched fit](reports/EVENT_RESPONSE_FIT_RESULTS.md) is complete: 2,000 total updates, 7.81 minutes and 0.93 GiB peak RAM. Corrected sampling reduces absolute error by 5.53%, but neither helper learns adequate control responses. Next is a separately budgeted check of gradients estimated from real Vital renders; another unchanged full helper fit is deferred.

The [direct native-gradient check](reports/NATIVE_GRADIENT_RESULTS.md) now passes: continuous updates improve 24/24 cases, joint updates 23/24, with 560 accepted renders and 24 exact repeats. It took 20 minutes and 0.88 GiB RAM. The inverse-model loss connection is tested; the next task is a costed matched training run. This is not yet a trained spectral candidate. Both learned helpers remain unqualified.

The first matched run stopped after 34 updates on a four-voice clipping probe. The [startup investigation and correction](reports/NATIVE_PREROLL_RESULTS.md) shows that native controls were still settling at immediate note-on. New sound-training runners use an explicit 32,768-frame silent lead, preserving every requested note/tail frame and strict QA. The settled renderer passes repeat, level-response and lead-length stability checks. Old targets and qualification cannot be relabelled; recheck gradients on the corrected profile before fresh training. The investigated clipping penalty is not active.

The [fresh corrected trial](reports/SETTLED_NATIVE_INVERSE_RESULTS.md) is complete: 128 updates per arm, exact offline replay and both training fit gates passed. Development gains of 5.48% reference / 3.50% transfer miss the 10% target, so basic quality remains unfinished. A preserved host-sleep timeout was recovered within the original deadline and attempt caps. Inspect weak category-learning signals before another full run; wider heads remain deferred.

The [broader 64-state comparison](reports/BROADER_NATIVE_INVERSE_RESULTS.md) misses held-out quality despite passing fit/replay checks. The [paired-input check](reports/RENDERER_INPUT_COMPARISON_RESULTS.md) now verifies substantial changes under the corrected renderer with identical patches, MIDI and weights: attack predictions move by an average 26.80% of range; filter choices flip in 4/32 cases. Next, implement a profile-aware basic bootstrap on corrected renders, rejecting cold cache reuse, before another perceptual-training comparison. This is initialization work, not a replacement of sound-quality gates. No model is promoted. The [completion ledger](IMPLEMENTATION_STATUS.md) tracks remaining work; final-test states stay reserved.

The [basic sound diagnosis](reports/BASIC_SOUND_DIAGNOSIS.md) completed 70 native requests and 10 exact phase-fixed repeats. Unison/stereo errors inform the new objective's sensitivity checks; no model improvement is claimed yet. The [previous helper](reports/SOUND_PROXY_RESULTS.md) improved its own predicted loss but worsened all 20 real-render cases, so useful gradients are a required gate, not an assumption.

## Historical capability work

The entries below describe implemented experiments in reverse chronology. Their original next-step suggestions are superseded by the active staged plan.

The [mixed-source small-batch check](MIXED_OVERFIT.md) reuses verified features across rejected attempts and fixes phase-wrap learning. Its [fit report](reports/MIXED_OVERFIT_RESULTS.md) improves numerical fit but misses the strict categorical gate. Further broad-model fitting is deferred.

The [mixed-source path](MIXED_SOURCES.md) now combines original corpus presets with authored coverage under unchanged frozen splits. It schedules both sources, adds corpus validation, checks program aliases and retains supervision for the sampler, effects, curves and all connection destinations. Its [bounded native/training report](reports/MIXED_SOURCE_RESULTS.md) verifies ingestion and recovery; broad model quality remains open.

The [corpus input path](CORPUS_INPUTS.md) verifies the complete modern snapshot, encodes all 904 eligible training states and preserves silent FM sources through the full destination domain. Its private source pool reads original presets during training, verifies their bytes and labels, and retains the full frozen split ledger. The separate native profile qualifies exact float32 readback and ignored empty mappings. The [long-observation profile](LONG_OBSERVATIONS.md) covers slow attacks/releases with bounded full-recording features and exact training recovery. These bounded checks remain separate from population-wide audio admission and model quality.

The [complete connection curriculum](GRAPH_COVERAGE.md) schedules all 431 destinations under the existing frozen patch families. Its [native and recovery report](reports/GRAPH_COVERAGE_RESULTS.md) separates active labels, observed sound changes and model quality; related variants share one evaluation/bootstrap unit.

The [completion ledger](IMPLEMENTATION_STATUS.md) tracks the remaining training and release work. [Learned factory choices](FACTORY_ASSETS.md) add registered wavetables for all three oscillator slots and registered sampler content. [Train-only Era2 curve assets](LFO_BANK.md) support fitting, saved-code decoding and native reconstruction checks.

The [eight-curve training path](LFO_TRAINING.md) predicts those shapes from audio, renders original source curves during training, and supervises their reconstruction without giving the model curve labels as inputs. The [ordered connection model](ORDERED_ROUTING.md) adds all 64 positional connections and their optional mapping curves, replacing the earlier curve stage's fixed connections. Its initial five-pattern curriculum remains a small integration scope.

The [custom-curve and seed outputs](CUSTOM_CURVES_AND_SEEDS.md) complete the initial representation of the six nested state families, adding each oscillator's custom curve and exact 32-bit seed. A separate native profile verifies Vital's signed seed readback. Broader combined curriculum, input-layout coverage and model quality remain open.

The [expressive MIDI path](EXPRESSIVE_MIDI.md) adds pitch bend, pressure, modulation wheel, pedal, slide and release velocity through all sixteen MIDI channels. Its separate profile and expanded performance bank passed local native and training-ingestion checks. The model still receives audio-derived features only; useful transfer quality remains open.

The [combined recipe matrix](COMBINED_COVERAGE.md) audits the complete training pool. It separates represented outputs from controls actually varied under supervision and records the remaining sampler, asset, playback, voice and effect gaps before data scaling.

The [combined curriculum](COMBINED_CURRICULUM.md) now varies 769 scalar controls, all registered asset choices and all synthesis families, retaining original source curves and frozen ancestry. Its [completed native and pipeline checks](reports/COMBINED_CURRICULUM_RESULTS.md) include exact phase-controlled repeats, 64 distinct training states and exact checkpoint recovery. Range/graph coverage, source robustness, useful quality and release remain open.

The [attack-compatible sampler](SOURCE_PERFORMANCE_SAMPLING.md) selects reference notes long enough for each patch's amplitude attack without changing its controls. Native QA still rejects silent combinations; all training states remain in the schedule.

The [collection checkpoint path](CHECKPOINT_STORAGE.md) saves unchanged initial state once while persisting features and cursor after every acknowledged attempt. Its [completed check](reports/CHECKPOINT_STORAGE_RESULTS.md) cuts paired write time by 61% and verifies exact recovery from 64 native examples. Collection recovery requires the sibling initial-state file; completed training checkpoints remain self-contained.

The [curve-input path](CURVE_INPUTS.md) renders original one-point sources through an explicit constant/float32 import rule. Its [completed check](reports/CURVE_INPUT_RESULTS.md) covers 174 positive native requests, preserves the native LFO failure controls, and verifies active supervision for all three curve families during real-audio training and recovery.

The [full scalar training path](FULL_SCALAR_TRAINING.md) connects all 775 scalar fields to bounded audio-only learning, legal effect-order and pitch-mask outputs, modern render recipes and inference export. Nested assets, curves, seeds and connections remain explicitly fixed in this increment; learned structured coverage follows.

The [full-preset render profile](FULL_RENDER_PROFILE.md) adds an explicit path for all 775 controls and six nested structures in the reviewed 1.5.5 inventory. It checks the broader native state before broader model training; existing pilot and alpha artifacts retain their identities.

The [performance-conditioning comparison](CONDITIONING.md) is complete. Its [fixed result](reports/CONDITIONING_RESULTS.md) did not show a benefit from attention (+1.96% mean sound error, interval spanning zero), so the original model stays the default. The next major work is full declared synthesis/performance coverage, followed by data scaling and combined training; further narrow tuning remains deferred.

The [audio-only candidate ranker](AUDIO_CANDIDATES.md) can choose among up to four legal patches using notes estimated from the recording. Its [completed native check](reports/AUDIO_RANKING_RESULTS.md) reduced mean validation sound error by 10.64% against ordinary prediction, with full ranked coverage and a 15.99s model-warm p95. It passed the bounded optional-path gates; this is not a finished release model or final-test result.

The [direct-render training path](RENDER_SELECTED_TRAINING.md) collects bounded candidate guesses, confirms improvements with independent Vital renders and trains matched inverse models with unchanged source supervision. Its [completed comparison](reports/RENDER_SELECTED_RESULTS.md) found confirmed alternatives for 13/32 training recordings, but extra-target training raised held-out sound error by 12.56%. It remains a research option; no release model is promoted. The next independent capabilities are audio-only candidate ranking and a conditioning comparison. Renderer throughput is being measured before larger native runs.

The [sound-prediction helper](AUDIO_PROXY.md) implements the next audio-based learning step: learn patch-and-performance-to-sound measurements, then check its rankings and suggested changes against native Vital before connecting it to inverse training. `proxy-screen` provides bounded on-demand collection, resumable CPU learning and a reserved-performance validation panel.

The [completed helper check](reports/SOUND_PROXY_RESULTS.md) passes familiar-performance prediction but fails transfer and native-update qualification. Its predicted error improves on all 20 guided cases while real sound error worsens on all 20. The helper remains disconnected from inverse training, and ordinary artifact loading refuses it. This is a limitation of the current helper/update, not a rejection of audio-based training.

This workspace implements the training pipeline from the [training plan](../modelling/TRAINING_PLAN.md). It identifies and audits presets, resolves registered asset content, freezes ancestry-aware splits, reserves evaluation performances, and builds immutable on-demand render recipes using `obruxo_data`.

The [authored online pilot](ONLINE_PILOT.md) supplies a limited codec and bounded rendering during training. The [trainer](TRAINER.md) adds audio-only prediction, frozen Basic Pitch features, bounded feature replay, optimizer recovery, resumable native evaluation and offline inference.

The [broader alpha path](ALPHA.md) adds two oscillators, pinned factory wavetable selection and scanning, LFO filter modulation and chorus, with a five-level authored coverage curriculum. Its model heads, inactive masks and offline assets follow the saved codec. This is the current capability-expansion direction; further pilot release-head tuning is deferred while synthesis identity, audio-based learning and candidate refinement are screened.

The [alpha qualification report](reports/ALPHA_SYNTHESIS_RESULTS.md) records native asset equivalence, feature activation and a bounded CPU training run. It establishes the broader pipeline, with no alpha quality promotion.

[Paired synthesis-identity learning](PAIRED_IDENTITY.md) adds an explicit cross-performance representation objective and a matched, bounded screen on the alpha vocabulary. The next independent direction is audio-based learning; further identity-weight or pilot-head tuning is deferred until the larger directions have been screened.

The [identity feasibility result](reports/PAIRED_IDENTITY_RESULTS.md) shows no held-out benefit for the fixed weight-one setting: native error increases 8.25% and cross-performance retrieval drops from 25% to 20%. The optional loss keeps a zero default. All 120 comparison renders passed; the training cache retained 63 complete QA-qualified pairs after one clipped source view.

The [fresh validation](reports/FRESH_VALIDATION_RESULTS.md) compares the existing 205- and 404-state checkpoints on all 23 previously unused validation states. Expanded-minus-205 deltas are -0.0717 and -0.0589 for learning seeds 1 and 2; both intervals include zero. Audio means improve, while unison accuracy and release MAE regress. All 506 renders and 161 presets passed, with no retraining or paid compute.

The subsequent [release diagnostic](reports/RELEASE_DIAGNOSTIC_RESULTS.md) separates training-label fit, train-only feature retrieval and a native release-only intervention. Training unison accuracy is already 100%; release shows a large validation gap, while pitch features contain useful release information under a fixed neighbor probe. Changing only release lowers native audio distance by 3.0% and 3.2% across the two replication seeds, with all 276 renders passing in 18.72 CPU minutes. These are the same 23 cases reused as development validation. The seed-0 selected pilot export remains current, and all 64 pilot test states stay reserved. The release-head comparison proposed in that historical report is deferred in favor of the broader directions above.

The [state-coverage discovery](reports/STATE_COVERAGE_RESULTS.md), [original-panel replication](reports/STATE_COVERAGE_REPLICATION_RESULTS.md), [cached-feature curve](reports/CACHED_CURVE_RESULTS.md), [two-view experiment](reports/TWO_VIEW_RESULTS.md), [full-pilot results](reports/FULL_PILOT_RESULTS.md) and [pool expansion readiness](reports/POOL_EXPANSION_READINESS.md) retain the earlier evidence and controls.

The local corpus result and current capability limits are in [CONTRACT_READINESS.md](reports/CONTRACT_READINESS.md). A complete audit is not a training-ready dataset: static eligibility, native loading, audio QA, codec coverage, and permission to use/distribute a source are separate checks. The trained model covers only the narrow authored pilot.

The first trainer exposed silent native rejection of Vita's synthetic version marker. The renderer and pilot codec now have new identities. Old pilot pools, render cursors and training checkpoints must not be resumed under these contracts. Historical static corpus counts remain useful, but a historical snapshot fails current executable-contract verification; create a new audit to obtain a current snapshot. The older [native report](reports/ONLINE_PILOT_RESULTS.md) is explicitly superseded as evidence of patch fidelity.

## Run from the repository root

Python 3.12 is required. The existing data-generation environment already supplies the dependencies. For a small, CPU-only contracts environment:

```sh
python -m pip install -r research/training/requirements-contracts.txt
python research/training/run.py describe
python research/training/run.py audit --corpus datasets/presetshare/raw/presetshare_files --output research/training/outputs/my-contract-snapshot
python research/training/run.py verify --snapshot research/training/outputs/my-contract-snapshot
python -m pytest research/training/tests -q
ruff check research/training/obruxo_training research/training/tests research/training/run.py
```

Contract inspection and auditing do not need PyTorch, a GPU, Vita, a Vital installation, Colab, or rendered audio. Model/evaluation tests use PyTorch; native checks use the separately pinned [data-generation environment](../data_generation/environment.yml). The [CI workflow](../../.github/workflows/training-contracts.yml) defines static contract tests on Linux; GitHub Actions stays disabled by user choice, so current verification runs locally. Static tests do **not** qualify the Linux synth.

`audit` never edits source presets. Its output must be a **new directory outside the corpus**. Source traversal errors and skipped linked directories prevent a complete snapshot. `--limit N` supports a bounded diagnostic, marked partial if it omits files. Exit status is 0 for a complete audit, 2 for a partial audit, and 1 for a command failure. A complete audit can have zero eligible states.

`verify` refuses partial snapshots, changed artifacts, inconsistent ancestry/splits, or incompatible current contracts. It validates the saved snapshot; it does not rescan source paths. Recipes recheck the actual input preset and require its state to be registered in the split ledger.

## Snapshot files

All generated output under `outputs/` is Git-ignored. Keep private membership files local; commit only reviewed aggregate reports.

| File | Contract |
|---|---|
| `contract.json` | Schema content hashes, eligibility policy, asset and performance bank IDs, renderer ID, MIDI limits, audio format, tail and buffer budgets |
| `assets.json` | Registered asset content fingerprints, source hashes and declared provenance; no asset payloads |
| `performances.json` | Exact MIDI performance bank, identities and reference/transfer roles |
| `splits.json` | Frozen state-to-lineage-to-split assignments, seed and identity/split rules |
| `members.json` | Private relative paths, raw/canonical/state hashes, declared parent edges, static diagnostics and exclusions |
| `summary.json`, `REPORT.md` | Aggregate eligibility/coverage counts; overlapping reasons are not additive |
| `status.json` | Completion flag and hashes for the six JSON artifacts; written last |

Preserve the snapshot ID with experiment metadata. Start a new run for a changed contract or population, and freeze the split seed before evaluating models.

## Preset identity and ancestry

`patch_identity_v1` matches the existing corpus identity audit, including a fixed regression vector. It records:

- **Raw:** SHA-256 of original bytes, including formatting and any UTF-8 BOM.
- **Canonical:** SHA-256 of a sorted, type-tagged JSON tree, preserving array order and the string representation of parsed `Decimal` values. It distinguishes integers from decimals and retains decimal precision without binary-float rounding.
- **Stored state:** The same tree with only top-level `author`, `comments`, and `preset_name` removed. Nested metadata, macro labels, array order, and all other fields remain significant.

Duplicate JSON keys, nonfinite constants, invalid UTF-8 and non-object roots are rejected. Stored-state identity is not acoustic equivalence or a near-duplicate detector.

Pass `--parents path/to/parents.json` when reviewed ancestry is known. Its JSON object maps child stored-state hashes to lists of parent stored-state hashes. Every parent must be in the audited population, and cycles are rejected. Exact stored-state duplicates collapse automatically. Declared ancestry is joined transitively **before** splitting; the lexicographically smallest member identifies each initial lineage. Unknown near-duplicate relationships are not inferred.

`lineage_hash_80_10_10_v1` hashes the seed and lineage ID into train/validation/test with 80/10/10 probabilities. Small populations need not have those exact counts. Freeze the manifest before generating variants or fitting any learned codebook, normalization, retrieval index or decoder asset.

For on-demand mutations, `SplitLedger.register_variant(new_state_id, parent_state_id)` inherits the parent's existing lineage and split without rehashing. It refuses a collision with another frozen lineage, even when both lineages happen to be in the same split. Save `ledger.to_dict()` with future checkpoints and restore it with `SplitLedger.from_dict(saved, manifest)`. Augmented audio also belongs to its source lineage; it does not create a new independent split unit.

## Static schema and asset gate

The initial policy accepts version strings `1.0.0` through `1.0.8` and the reviewed Vita init marker `99999.9.9`, then applies the existing **772-control schema**. This version allowlist is not native-render certification. Unknown/missing controls, invalid scalar values, malformed required structures, and unsupported versions remain explicit failures; no fields are dropped or silently default-filled.

The default asset catalog contains only the reviewed init wavetable and sample fingerprints. It does not claim to enumerate Vital's factory library. `asset_content_v1` ignores only an asset object's root `name` and `author`; it preserves DSP content, versions, encodings, array order and numeric representation. A renamed identical asset can match; an edited asset with a familiar name cannot. This conservative comparison may leave equivalent alternate encodings unresolved.

Each of the three stored oscillator assets and the sample is inspected. Unresolved **active** assets block eligibility. Unresolved inactive content is recorded; enabling it in a later variant requires a new successful inspection. A malformed wavetable object cannot bypass the asset gate. An unresolved fingerprint is not a claim that the asset is custom, imported, unsafe, or unlicensed.

To supply reviewed references, pass `--asset-references` **before** the command:

```sh
python research/training/run.py --asset-references local-references.json audit --corpus path/to/presets --output research/training/outputs/reviewed-references
```

The manifest format is:

```json
{
  "version": 1,
  "references": [
    {
      "asset_id": "my-reviewed-wavetable",
      "kind": "wavetable",
      "slot": 1,
      "path": "relative/path/to/reference.vital",
      "source_sha256": "<SHA-256 of the exact reference file bytes>",
      "provenance": "factory_export"
    }
  ]
}
```

Use `wavetable` slots 1–3 or `sample` with no slot. External provenance is `factory_export` or `authored_reference`; the caller must review that declaration and the applicable usage terms. File hashes verify which export was used, not where it originally came from. Reference paths resolve relative to the manifest. This manifest **replaces** the default init-only catalog. Duplicate IDs or ambiguous fingerprints fail rather than selecting one arbitrarily. No reference blobs are copied into the repository.

## Performance and render recipe boundary

The frozen initial bank has four reference and four transfer patterns. Exact notes, velocities, ticks and tempos are exported in `performances.json`.

| Role | Patterns | Allowed use |
|---|---|---|
| Reference | Mid-register held note, staccato, melody, chord | Training states for training; validation/test states for evaluation |
| Transfer | Low held note, high staccato, wide melody, wide chord, changed tempos/velocities | Evaluation only |

The initial bank is deliberately small. It is not the later randomized curriculum or a statistically sufficient evaluation suite. Adding a broader performance distribution requires a versioned sampling policy with explicit held-out ranges/families. Unknown performances are currently rejected. Roles are checked by actual MIDI content hash, so relabeling a transfer performance cannot admit it to training.

The current renderer boundary is fixed tempo, notes/polyphony, MIDI channel 0, 44.1 kHz stereo float32 audio and an explicit two-second tail. CC, pitch bend, pressure and tempo changes require renderer qualification first. Slow envelopes/effects may require longer tails in a new contract.

From Python, put `research/training` and `research/data_generation` on the import path. The integration seam is:

```python
from pathlib import Path

from obruxo_data.vital import VitalSchema
from obruxo_training.audit import load_snapshot
from obruxo_training.contracts import RenderRecipe
from obruxo_training.performances import initial_bank
from obruxo_training.splits import SplitLedger

schema = VitalSchema.load()
contract, catalog, manifest = load_snapshot(Path("research/training/outputs/my-contract-snapshot"), schema)
ledger = SplitLedger(manifest)
# Select an actually eligible TRAIN member from members.json, or register an authored variant first.
raw_preset = Path("path/to/eligible-training-member.vital").read_bytes()
recipe = RenderRecipe.create(raw_preset, initial_bank()[0].performance(), schema=schema, catalog=catalog,
                             contract=contract, ledger=ledger, purpose="train", sequence_id=0)
request = recipe.render_request()
# Later, in a qualified worker: result = renderer.render(request)
```

The recipe binds raw/canonical/state identity, lineage, split manifest, contract, sequence, performance and purpose to a serialized render request. Subsequent changes to the caller's mutable `Performance` cannot change the recipe. `purpose="train"` rejects held-out states and transfer performances; `purpose="evaluate"` permits the frozen evaluation combinations.

Request and recipe hashes identify experimental conditions, **not exact audio bytes**. Vital repeat renders are not guaranteed bit-identical. The stream and trainer record the actual audio hash, native diagnostics, QA acceptance, failure/retry and consumption separately. Static eligibility alone never authorizes an optimizer update.

## Compute and next implementation boundary

The [native latency report](reports/VITAL_RENDER_LATENCY.md) shows Vital synthesis running well above playback speed. Repeated process/plugin setup and patch-state handling dominate short clips. Bulk state conversion reduced the measured five-case wall time by 20.9%, preserving identical native state and audio. The worker measurement below covers the next source of setup overhead.

The [reusable worker](RENDER_WORKER.md) defaults to 128 jobs and keeps qualified basic Vital patches loaded, updating eleven controls with verified float32 normalization. It validates the fixed template once and retains native readback/audio QA on every request. The [current local check](reports/RENDER_WORKER_RESULTS.md) accepted all 258 fixed-phase renders, verified the 128-job lifetime and restart, and measured only 0.61 MiB of warm worker memory growth. The full training update retained all 126 queries and passed loss, gradient and weight-update checks. Broader presets retain full validation/loading; historical native-session runs use their recorded source revision.

Native sound fitting reuses spectral window buffers and caches each fixed reference's log spectra, normalization and mask counts. The four-reference cache includes these tensors in its resident-memory budget. The loss formula and render queries are unchanged; ordinary spectral targets still support gradients without preparing a fixed reference.

Native fits batch model predictions, acceptance-bank checks, candidate spectral measurements/losses, and retained-waveform rescoring. Pitch extraction batches Basic Pitch windows. Experiment designers can set `--model-batch-size`, `--spectral-batch-size` and `--pitch-batch-size` on `reports/scripts/run_balanced_basic_fit.py` and `reports/scripts/run_basic_direct_fit.py` during preparation (defaults 32, 16 and 32). The positive sizes are recorded in `plan.json`; execution/recovery uses that saved configuration and refuses overrides. Preparation estimates transient memory from the chosen spectral batch and checks the local memory budget. These execution batches do not change the experiment's example weights or optimizer schedule.

Candidate requests retain their original order and are scored in bounded, equal-length groups. Accepted renders preceding an interruption are scored and recorded before the error is propagated. Vital remains sequential within its stateful worker; dependent update trials remain sequential. Small Gumbel draws retain their per-example RNG order. Historical byte-exact source checks reproduce the original numerical layout when necessary. Different execution batch sizes can change float32 reduction results and the resulting Adam trajectory; they are new run configurations, not interchangeable ways to resume an old checkpoint.

The reference-preservation loss now ramps its extra gradient smoothly. For excess `e = max(current - accepted_initial, 0)` and width `d = 0.001`, the extra penalty is `e²/(2d)` below `d` and `e - d/2` above it. The total derivative changes continuously from one to two, preserving the full extra regression gradient beyond the transition. This replaces a sharp hinge that doubled a reference's contribution after a rounding shift of only 2.31e-7. The width is an explicit loss setting, not an acceptance tolerance: actual native improvement and stale-anchor checks retain their existing requirements. New plans record loss version two, the width and the matching acceptance objective; checkpoints from the old loss require their original plan and source. The 14-output head is unchanged.

The 2026-11-01 local check compared one real-Vital update with model/spectral/pitch batches 1/1/1 and 32/16/32 under the new loss. The full-gradient difference was 0.00432% of the scalar gradient norm (previously 18.3% under the sharp hinge), with maximum component difference 2.54e-5 and maximum updated-weight difference 2.05e-7. All 252 renders were accepted and both configurations replayed model/Adam/trace/RNG exactly. These are numerical checks of one update, not evidence of final reconstruction quality or a timing speedup.

The contract declares **one render worker, at most 32 prefetched clips and at most 256 MiB of prefetched audio**. The online stream now enforces both limits, with a smaller 4-clip/32 MiB default. These are buffer budgets, not total application memory estimates. Training audio is rendered in memory on demand; no pre-rendered audio archive or GPU allocation is needed for the contracts and pipeline checks.

The authored pilot, limited codec, online queue, native QA, inverse model, optimizer, training recovery, full authored-split and cached-feature learning curves, verified pool expansion, and resumable real-render evaluation are implemented. Same-pool feature seeding supports multiple training performances per state without re-rendering the first views; named comparisons hold evaluation and retrieval fixed across verified training-pool expansions. The fixed-case two-seed replication is complete; the next work should address broader held-out reconstruction and remaining capability gaps, including wider native QA/coverage, verified factory references, modern schema support and Linux/Colab renderer qualification. Keep the final test split reserved unless a separately planned gate authorizes it. The trainer checkpoints model/optimizer/RNG/replay state with the cursor; a standalone recipe cursor remains insufficient for optimization recovery.
