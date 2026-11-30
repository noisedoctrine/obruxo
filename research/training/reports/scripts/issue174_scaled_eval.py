"""Score checkpoint predictions in native Vital on fixed development or test MIDI."""

from collections import defaultdict

import numpy as np
from scipy.io import wavfile

from obruxo_data.midi import Performance
from obruxo_data.render.qa import audio_float32_sha256
from obruxo_training.audit import write_json
from obruxo_training.reconstruction_metrics import MEL_SIZES, _mel, _stft
from obruxo_training.surrogate_pilot import native_session

from run_issue174_inverse import measure, read_json
from summarize_issue174_inverse import ENCODER_LABELS, HEAD_MARKERS, arm_label, paired_intervals, plot_transfer_comparison, plt


def mel_projection(audio, size):
    return np.log1p(np.abs(_stft(audio, size)) @ _mel(size).T)


def mel_errors(reference, candidates):
    waves = np.stack([reference.T, *(audio.T for audio in candidates)]).astype(np.float32, copy=False)
    errors = []
    for size in MEL_SIZES:
        projected = mel_projection(waves, size)
        errors.append(np.abs(projected[1:] - projected[:1]).mean(axis=(1, 2, 3), dtype=np.float64))
    return np.mean(errors, axis=0).tolist()


def evaluate(out, dataset, name, roots, predictions, codec, progress, stage, *, selection=False, listening=()):
    folder = out / name
    folder.mkdir(exist_ok=True)
    roles = ("transfer",) if selection else ("reference", "transfer")
    progress.set(f"Render {name} patches in Vital", len(roles) * len(roots), stage)
    results = []
    with native_session(out, codec, workers=2) as render:
        for pair in roots:
            for role in roles:
                row = pair[role]
                path = folder / f"{row['id']}.json"
                if path.exists():
                    results.append(read_json(path))
                    progress.update(len(results))
                    continue
                rate, reference = wavfile.read(dataset / row["files"]["main"]["file"])
                if (rate != 44_100 or reference.dtype != np.float32
                        or audio_float32_sha256(reference) != row["source"]["qa"]["audio_float32_sha256"]):
                    raise ValueError(f"reference does not match the native waveform receipt: {row['id']}")
                performance = Performance.from_dict(row["performance"])
                arms = predictions[row["state_id"]]
                candidates = [(f"{name}:{row['id']}:{arm}", patch, performance) for arm, patch in arms.items()]
                scores = {}
                for start in range(0, len(candidates), 4):
                    jobs = candidates[start:start + 4]
                    keys = tuple(arms)[start:start + 4]
                    outcomes = render(jobs)
                    accepted = []
                    for arm, (_, patch, _), (audio, receipt) in zip(keys, jobs, outcomes, strict=True):
                        scores[arm] = {"patch": patch.to_dict(), "status": receipt["status"],
                                       "audio_sha256": receipt.get("qa", {}).get("audio_float32_sha256")}
                        if audio is None:
                            progress.failures += 1
                        else:
                            accepted.append((arm, audio))
                    if accepted:
                        waves = [audio for _, audio in accepted]
                        metrics = ([{} for _ in waves] if selection else measure(reference, waves))
                        for (arm, audio), vals, mel in zip(accepted, metrics, mel_errors(reference, waves), strict=True):
                            scores[arm].update(vals, mel_log1p=mel)
                            if row["state_id"] in listening:
                                audio_dir = folder / "listening"
                                audio_dir.mkdir(exist_ok=True)
                                wavfile.write(audio_dir / f"{row['id']}-{arm}.wav", rate, audio)
                packet = {"case": row["id"], "role": role, "root": row["state_id"], "midi": row["midi_id"],
                          "category": row["category"], "scores": scores,
                          "input_mp3_kbps": pair["reference"]["files"]["stress"]["format"]}
                write_json(path, packet)
                results.append(packet)
                progress.update(len(results))
    return results


def pick_checkpoints(rows, arms, epochs):
    table = {}
    for arm in arms:
        scores = {}
        for epoch in epochs:
            key = f"{arm}@{epoch}"
            values = [row["scores"][key]["mel_log1p"] for row in rows if row["scores"][key]["status"] == "accepted"]
            scores[str(epoch)] = {"valid": len(values), "mean_mel_log1p": float(np.mean(values)) if values else None}
        qualified = [ep for ep in epochs if scores[str(ep)]["valid"] == len(rows)]
        if not qualified:
            raise RuntimeError(f"No checkpoint completed the development render panel for {arm}")
        best = min(qualified, key=lambda ep: scores[str(ep)]["mean_mel_log1p"])
        table[arm] = {"selected_epoch": best, "checkpoints": scores}
    return table


def test_summary(clean, compressed):
    results = {}
    for name, rows in (("wav", clean), ("mp3", compressed)):
        arms = tuple(rows[0]["scores"])
        incomplete = {row["root"] for row in rows if any(score["status"] != "accepted" for score in row["scores"].values())}
        coverage = {arm: sum(row["scores"][arm]["status"] == "accepted" for row in rows) for arm in arms}
        results[name] = {"matched_roots": len({row["root"] for row in rows} - incomplete), "accepted_renders": coverage,
                         "means": {}, "paired": {}}
        for role in ("reference", "transfer"):
            subset = [row for row in rows if row["role"] == role and row["root"] not in incomplete]
            means, paired = {}, {}
            for metric in ("mel_log1p", "mrstft", "gain_matched_mrstft", "rms_relative", "gain_db", "side_fraction_error", "envelope_mae"):
                scores = {arm: {row["root"]: row["scores"][arm][metric] for row in subset} for arm in arms}
                means[metric] = {arm: float(np.mean(list(values.values()))) if values else None for arm, values in scores.items()}
                if subset and metric in ("mel_log1p", "mrstft", "gain_matched_mrstft"):
                    paired[metric] = paired_intervals(subset, scores)
            results[name]["means"][role], results[name]["paired"][role] = means, paired
    buckets = defaultdict(list)
    by_case = {row["case"]: row for row in clean}
    for row in compressed:
        if row["role"] != "transfer":
            continue
        for arm, score in row["scores"].items():
            source = by_case[row["case"]]["scores"][arm]
            if score["status"] == source["status"] == "accepted":
                buckets[(row["input_mp3_kbps"], arm)].append(score["mel_log1p"] - source["mel_log1p"])
    results["mp3_minus_wav_transfer_by_bitrate"] = {
        f"{rate}-{arm}": {"count": len(delta), "mean_mel_delta": float(np.mean(delta))}
        for (rate, arm), delta in buckets.items()}
    return results


def plot_validation_curves(out, selection, labels):
    columns = min(4, len(labels))
    rows = (len(labels) + columns - 1) // columns
    fig, grid = plt.subplots(rows, columns, figsize=(3.65 * columns, 3.7 * rows), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    axes = grid.ravel()
    for (encoder, label), ax in zip(labels.items(), axes[:len(labels)], strict=True):
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_xlabel("Passes through training data")
        for head, marker in HEAD_MARKERS.items():
            arm = selection[f"{encoder}-{head}"]
            scores = arm["checkpoints"]
            epochs = sorted(map(int, scores))
            selected = arm["selected_epoch"]
            count = scores[str(selected)]["valid"]
            values = [scores[str(ep)]["mean_mel_log1p"] if scores[str(ep)]["valid"] == count else np.nan for ep in epochs]
            line, = ax.plot(epochs, values, marker=marker, markersize=4, label=head)
            ax.scatter(selected, scores[str(selected)]["mean_mel_log1p"], s=80, linewidths=1.2,
                       facecolors="none", edgecolors=line.get_color(), zorder=4)
        ax.set_xticks(epochs)
        ax.grid(alpha=.25)
    for ax in axes[len(labels):]:
        ax.set_visible(False)
    for ax in grid[:, 0]:
        ax.set_ylabel("Native Vital MEL-log1p ↓")
    axes[len(labels) - 1].legend(frameon=False)
    fig.suptitle("Validation on changed MIDI", fontweight="bold")
    fig.savefig(out / "validation-native-mel.png", dpi=160)
    plt.close(fig)


def write_report(out, results, selection, *, labels=None, colors=None, followup=None):
    labels = labels or ENCODER_LABELS
    clean, stress = (results[k]["means"] for k in ("wav", "mp3"))
    arms = tuple(selection)
    rank = sorted(arms, key=lambda arm: clean["transfer"]["mel_log1p"][arm]
                  if clean["transfer"]["mel_log1p"][arm] is not None else float("inf"))
    best = rank[0]
    if clean["transfer"]["mel_log1p"][best] is None:
        lead = "The test produced no complete matched clean-root comparisons. Review the acceptance ledger before selection."
    else:
        lead = (f"**{arm_label(best, labels)} had the lowest mean changed-MIDI MEL error on clean test inputs** "
                f"at {clean['transfer']['mel_log1p'][best]:.5f} versus {clean['transfer']['mel_log1p']['nearest-clap']:.5f} "
                "for training-only CLAP retrieval.")
        other = rank[1]
        comparisons = results["wav"]["paired"]["transfer"]["mel_log1p"]
        key = f"{best} minus {other}"
        bounds = (comparisons[key]["interval"] if key in comparisons else
                  [-v for v in reversed(comparisons[f"{other} minus {best}"]["interval"])])
        if bounds[0] <= 0 <= bounds[1]:
            lead += f" Its lead over {arm_label(other, labels)} is uncertain on this panel."
    lines = ["# Issue 174 · Inverse reconstruction on the 10× dataset", "", lead, "",
             "**Validation loss is audio reconstruction error.** We render each predicted patch in Vital on changed MIDI "
             "and compare the rendered sound with the target using original-level MEL-log1p. The selected checkpoint minimizes that loss "
             "on 24 development roots. The WAV and MP3 test columns score the selected checkpoint on 60 separate roots. Lower is better.", "",
             "| Audio encoder + head | Selected pass | Validation MEL ↓ | WAV test MEL ↓ | MP3 test MEL ↓ |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm in (*rank, "nearest-clap", "template"):
        label = {"nearest-clap": "Training-only CLAP retrieval", "template": "Fixed Vital template"}.get(arm)
        epoch = selection[arm]["selected_epoch"] if arm in selection else "—"
        validation = selection[arm]["checkpoints"][str(epoch)]["mean_mel_log1p"] if arm in selection else None
        scores = (validation, clean["transfer"]["mel_log1p"][arm], stress["transfer"]["mel_log1p"][arm])
        values = " | ".join(f"{value:.5f}" if value is not None else "—" for value in scores)
        lines.append(f"| {label or arm_label(arm, labels)} | {epoch} | {values} |")
    matched = {metric: {arm: score for arm, score in values.items() if arm in arms}
               for metric, values in clean["transfer"].items()}
    plot_name = "test-mrstft-scatter-learned-models.png" if followup else "test-mrstft-scatter-nine-models.png"
    have_plot = plot_transfer_comparison(out, {"transfer": matched}, filename=plot_name, labels=labels, colors=colors)
    plot_validation_curves(out, selection, labels)
    best_dev = min(selection, key=lambda arm: selection[arm]["checkpoints"][str(selection[arm]["selected_epoch"])]["mean_mel_log1p"])
    dev_result = selection[best_dev]
    dev_epoch = dev_result["selected_epoch"]
    chosen = dev_result["checkpoints"][str(dev_epoch)]
    first_epoch = min(int(ep) for ep, score in dev_result["checkpoints"].items() if score["valid"] == chosen["valid"])
    first = dev_result["checkpoints"][str(first_epoch)]["mean_mel_log1p"]
    last = max(int(ep) for arm in selection.values() for ep in arm["checkpoints"])
    earlier = sum(arm["selected_epoch"] < last for arm in selection.values())
    lines += ["", f"The held-out test has 60 roots and 24 distinct MIDI performances. Matched coverage was "
              f"{results['wav']['matched_roots']}/60 clean and {results['mp3']['matched_roots']}/60 compressed roots. "
              "The MP3 test uses the same source performance as the WAV test with 36 clips at 320 kbps and 12 each at 256 and 128 kbps. "
              "The reference sounds for scoring remain lossless in both cases.", "",
              "## Which checkpoints reconstructed sound best on validation?", "",
              f"**{arm_label(best_dev, labels)} had the lowest native validation loss.** It scored {first:.5f} at pass {first_epoch} and "
              f"{chosen['mean_mel_log1p']:.5f} at its selected pass, {dev_epoch}. "
              f"{earlier} of {len(selection)} arms reached their lowest measured loss before pass {last}.", "",
              "![Native Vital reconstruction loss on changed validation MIDI](validation-native-mel.png)", "",
              "Each point is the mean loss over the same 24 development patches. Rings mark the selected checkpoints.", ""]
    if have_plot:
        lines += ["## How does gain matching change the held-out comparison?", "",
                  f"![Original-level versus gain-matched changed-MIDI error for the learned models]({plot_name})", ""]
    lines += ["## Execution and reproducibility", "",
              "All heads used the same 1,920 labeled input clips from 960 patches and 208 MIDI performances. "
              "The frozen encoders supply audio features and each head is trained with masked parameter supervision. "
              "Validation measures mean absolute differences in log-compressed energy across mel bands. The best valid checkpoint per arm was recorded "
              "before test feature extraction. Paired intervals resample test roots and condition on this MIDI bank and training seed.", "",
              "[Parameter diagnostics and costs](fits.json) · [Checkpoint reconstruction losses](selection.json) · [Exact scores, intervals, and MP3 differences](summary.json)", ""]
    if followup:
        lines += [followup, ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
