# Windows startup

Work from the repo root in PowerShell. Pick the installed Python for the task and invoke it with `&`. Bare `python` resolves to Miniforge base on this machine.

```powershell
$obruxoFrozen = 'research/modelling/frozen_encoder_retrieval'
$obruxoConda = Join-Path $env:USERPROFILE 'miniforge3/envs'
$obruxoBench = "$obruxoFrozen/local_checkpoints/bench-env/Scripts/python.exe"
$obruxoData = Join-Path $obruxoConda 'obruxo-data-generation/python.exe'
$obruxoTorch = Join-Path $obruxoConda 'py312/python.exe'
$obruxoNativeSite = Join-Path $obruxoConda 'obruxo-data-generation/Lib/site-packages'
```

| Task | Installed environment |
|---|---|
| Frozen cache analysis, CPU probes, frozen retrieval tests, or six of the seven encoder loaders | Project venv **`bench-env`** (`$obruxoBench`), built on Conda **`py312`**. Python 3.12.13, NumPy 1.26.4, SciPy 1.17.1, PyTorch 2.12.1+xpu. |
| Basic Pitch frozen loader | **`bench-env`** with `obruxo-data-generation` site-packages (`$obruxoNativeSite`) prepended to `PYTHONPATH` for that worker. Its lock calls for NumPy 2.4.6 and SciPy 1.18.0. The efficiency runner accepts `--pythonpath "basic_pitch_trunk=$obruxoNativeSite"`. |
| Preset/MIDI contracts and Vital rendering | Conda **`obruxo-data-generation`** (`$obruxoData`). It has the pinned [native packages](research/data_generation/environment.yml), including DawDreamer 0.8.3. |
| PyTorch and the native trainer | Conda **`py312`** (`$obruxoTorch`) contains PyTorch. For tasks that also need the native packages, prepend `$obruxoNativeSite` for that invocation and check the [trainer's environment and renderer profile](research/training/TRAINER.md#environment-and-commands). |

- Check `Test-Path` and verify the actual imports with a short command such as `& $obruxoBench -B -c 'import sys,numpy,scipy; print(sys.executable,numpy.__version__,scipy.__version__)'`. For encoder loading, check the per-model `runtime_versions` in `$obruxoFrozen/local_checkpoints/checkpoint-lock.json` before changing packages. Scope `PYTHONPATH` to the command that needs it and use `;` between entries on Windows.
- Start with the accepted feature manifests and WAVs in `research/modelling/frozen_encoder_retrieval/outputs/issue152-validation-train-midi-v3-50` for frozen comparisons. Check the selected inputs against their receipts and reuse existing results where applicable. A fresh worktree lacks the ignored environment, checkpoints and outputs. Point the [runners](research/modelling/frozen_encoder_retrieval/README.md) at the primary checkout's existing assets. For tasks that require actual rendering, use the run's pinned renderer profile and verify the local Vital VST3 path, normally `C:\Program Files\Common Files\VST3\Vital.vst3`.

| Startup failure | Recovery |
|---|---|
| `ModuleNotFoundError` or a package version mismatch | Check the interpreter path, import path and task lock first. The frozen CLI adds its sibling source directories automatically. Ad hoc scripts may need `research/data_generation`, `research/training`, or `research/modelling/basic_pitch` on `PYTHONPATH`. |
| `WinError 5` loading `c10_xpu.dll` | The Windows sandbox can block importing this PyTorch build even for CPU work. Retry the exact authorized Python command with escalation for native DLL access. Check `torch.xpu.is_available()` only for XPU runs. |
| `gh` cannot reach GitHub or read credentials, or Git cannot create `.git/index.lock` with access denied | Retry the specific authorized command with escalation for network, the Windows keyring, or writes to Git metadata. A sandboxed `gh auth status` failure is insufficient to diagnose expired credentials. |

## Pretrained audio on Intel XPU

- Use `py312` with pinned source checkouts and any extra dependencies in a scratch `pip --target --no-deps` directory. For Stable Audio, reuse the [patches and smoke probe](research/training/reports/issue187_pretrained_vital_surrogates/XPU_SETUP.md). Load only the codec for reconstruction.
- Pass `device="xpu"` explicitly. Some upstream loaders check only CUDA and disable FP16 on Intel GPUs. Cast during transfer to avoid a full FP32 copy on the GPU. Use the existing PyTorch SDPA fallback if compiled FlexAttention needs an unavailable compiler. Verify tensor placement, dtype, and decoder input gradients when needed.
- For gated Hugging Face models, verify that the weight file downloads. If Windows blocks cache symlinks, pass `local_dir` to `snapshot_download`. Reuse auxiliary weights and tokenizers when their content hashes match.

## Long-lived task progress

- For work that will run for several minutes or longer, do not keep the conversation busy with repeated model polling. Run the worker independently with durable logs and a small machine-readable status file, then open a lightweight Python `tkinter` monitor for the user.
- For long XPU retrieval passes, overlap bounded CPU-side hash/WAV reads with the serial device encoder (four readers, queue depth eight); preserve per-item seeds and atomic cache writes. Do not batch pooled encodes without per-checkpoint equivalence: an equal-length two-clip XPU probe shifted SAME-L pooled features by 0.31% relative (SAME-S by 0.0005%), while Open Small also has seed-sensitive VAE sampling.
- Keep the monitor focused on overall progress, failures, the last update and recent events. Include an expandable side-panel tree of past, active and upcoming stages, tasks and subtasks; show elapsed time for completed and active work from event timestamps, and no fabricated duration for pending tasks. Plot live training and validation curves from arm/checkpoint files when available. Use a visible, wide draggable panel sash, keep a gutter between the elapsed column and panel edge, and let users resize tree columns. Size rows from font metrics on high-DPI displays to prevent clipping. Refresh from status/log files every few seconds; avoid heavy rescans.
- For Issue 187, pass the Medium output plus `--small-study` and `--small-recovery` to show both families in one window. Validation defaults to all available MEL-log1p curves. **Show timing and events** expands the run timers and logs, and short windows let you switch between validation and training charts.
- Include simple Play/Pause and Stop controls for the monitor, and label clearly whether they affect only monitoring or also the worker. Prefer safe, cooperative worker controls if pausing or stopping computation is requested.
- On Windows high-DPI displays, set Tk process DPI awareness before creating the root window so monitor text stays crisp; launch it visibly in the interactive desktop session.
- Once the monitor is visible and useful, stop polling continuously; let the user request progress updates when wanted.

## Shared batches for model comparisons

When comparing heads with identical inputs and a frozen encoder, render and encode each example once and share the batch across candidates. Keep model parameters, optimizer state and validation metrics independent. Prefer vectorized updates for compatible heads. Use separate updates when the architectures or schedules differ. Recheck throughput and memory on the actual workload before choosing a group size. See the [training protocol](research/training/README.md#sharing-batches-across-candidates).

# Research findings and experiment reporting

Follow the [Research Report Writing Guide](research/REPORT_WRITING_GUIDE.md) for every empirical training, model-comparison or diagnostic report and its PR summary. Answer what we learned, how strong the evidence is, and what we should do next.

When a report exists, include a direct, clickable link to it near the top of the PR description. Link to the version on the PR's branch or commit, not a potentially outdated version on the default branch. If there are multiple reports, link each relevant report.

## Listening-test setup

- Define what the listener is judging, the candidate models and their sampling probabilities before preparing the packet. Give every model a blind label and keep a private, reproducible answer key that maps each presentation to its patch, MIDI, model and processing. Report actual presentations per model, including models not drawn; rank-weighted random sampling is not a balanced head-to-head comparison.
- Select diverse patches and musical performances from the available corpus. Inspect actual note patterns, rhythm, polyphony and pitch register; different MIDI IDs, transpositions or articulation labels alone do not establish different melodies. Record independent patch and MIDI counts and split provenance. Render the target and every candidate on the same performance and use the pinned Vital profile.
- For timbre comparisons, follow [the listening guide](research/training/LISTENING.md): match integrated loudness per clip using constant gain, verify the match and true peaks, and keep a separate original-level condition if level accuracy matters. If the listener wants louder playback, apply the same additional gain to every clip within an example up to the shared -1 dBTP ceiling, with measurement margin. Do not use limiting or compression for timbre comparisons unless explicitly requested; acknowledge that equal LUFS can still sound unequal and that matching suppresses level differences.
- Honor requested clip lengths and apply the same cut and any brief click-prevention fade to all clips in a comparison. Recheck loudness and peaks after editing. Give the listener a way to download partial judgments and preserve existing answers and completed examples when revising a packet. Use a new packet identity for changed audio or assignments; migrate answers only for examples whose identity is preserved, and retain the original packet.
- Include the listener count, independent examples and performances, sample counts, sampling method, ties, exclusions and changes in listening conditions with any findings. Treat sparse, single-listener and adaptively selected results as exploratory. Analyze the controls and perceptual qualities the listener actually attended to; avoid causal conclusions from correlated control errors. Keep reproducible machine-readable judgments and processing evidence alongside the report, while keeping blind answer keys private until judgments are complete.

## Vital-control scope reporting

Every training or model-comparison report must make the changeable Vital-control scope clear, but it must not displace the scientific results.

- For experiments that train, predict or edit Vital controls, use one shared control-scope table when the compared versions have identical coverage. When coverage differs, show the differences in a compact comparison or separate tables if needed for clarity. Keep the primary research results (chart or table) separate and first.
- Group scope rows by meaningful control family or capability. Include fixed and disabled groups as named groups; do not hide them in a broad “other” row.
- Put the ✅/❌ status immediately after the family name, followed by the enabled/total instance count. Use ✅ when at least one instance is changeable and ❌ when none are; the count shows partial coverage (for example, `1 / 3`).
- Keep dense output counts separate from control counts. For example, one unison control represented by three category scores counts as one enabled control and three outputs.
- Include output representation/size and the update method or training signal where they clarify what the model does.
- Maintain a linked, machine-readable per-control inventory (CSV, JSONL, SQLite or equivalent) for actual control-changing/prediction experiments, one record per exact Vital field/instance including fixed and disabled controls. Record experiment/version, status, output count, update method, supervision/loss path, ranges/choices, fixed value/source, masks and relevant notes. Scope tables must reconcile with this inventory.
- For frozen *representation-only* benchmarks with **no predicted or edited controls**, state that once, give a brief shared frozen-control summary, and link any applicable canonical inventory. Do not repeat the same zero-output, 979-control accounting inside every encoder's research results.
- Distinguish shared-model training from direct patch optimization, source-label warm starts from audio-loss training, fixed template values from omitted fields, and trainable heads from frozen heads.
