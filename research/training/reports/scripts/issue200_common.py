"""Split locks, oscillator descriptors, paired uncertainty, and probe fitting."""
from base64 import b64decode
from collections import defaultdict
from hashlib import sha256

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from issue193_corpus_prepare import read
from obruxo_training.audit import write_json


def order(key):
    return sha256(("issue200/" + key).encode()).digest()


def membership(args, qualifies=lambda r: True):
    source = read(args.prior / "split.json")
    folds, owners = {}, {}
    for (fold, limit) in zip(("train", "validation", "test"), args.presets, strict=True):
        candidates = sorted((r for r in source[fold] if qualifies(r)), key=lambda r: order(r["id"]))
        folds[fold] = candidates[:limit]
        for row in candidates:
            if owners.setdefault(row["family"], fold) != fold:
                raise ValueError("Family occurs in multiple splits")
    # A prospective replication reserved by family before any new fitting.
    # These families may have appeared in #198 training. Never use its weights here.
    fresh = {r["family"] for r in folds["train"] if order("confirm/" + r["family"])[0] < 24}
    folds["confirmation"] = [r for r in folds["train"] if r["family"] in fresh]
    folds["train"] = [r for r in folds["train"] if r["family"] not in fresh]
    write_json(args.output / "membership.json", {k: [[r["id"], r["family"]] for r in rows] for k, rows in folds.items()})
    return folds


def oscillators(settings):
    """Three physical descriptions; harmonic magnitudes use the nearest authored frame."""
    result = []
    for i, table in enumerate(settings["wavetables"], 1):
        prefix = f"osc_{i}_"
        position = settings[prefix + "wave_frame"]
        spectra = []
        for group in table["groups"]:
            for component in group["components"]:
                frames = [k for k in component.get("keyframes", []) if k.get("wave_data")]
                if frames:
                    frame = min(frames, key=lambda k: abs(k.get("position", 0) - position))
                    wave = np.frombuffer(b64decode(frame["wave_data"]), dtype="<f4")
                    harmonics = np.abs(np.fft.rfft(wave)[1:17])
                    spectra.append(harmonics / max(1e-7, harmonics.sum()))
        spectrum = np.mean(spectra, axis=0) if spectra else np.zeros(16)
        result.append([float(settings[prefix + "on"]), float(bool(spectra)), *spectrum,
                       settings[prefix + "transpose"] / 48., settings[prefix + "tune"], settings[prefix + "pan"]])
    return np.asarray(result, dtype=np.float32)


def fingerprint(spectra):
    # Each mel resolution has its own frame count. Use the shortest FFT grid
    # for the probe so the time bins keep the finest available detail.
    grid = spectra[0]
    return np.concatenate([piece.mean(axis=1).ravel() for piece in np.array_split(grid, 16, axis=1)])


def clap_features(args):
    """Use the checkpoint and feature layout recorded by Issue 198."""
    from scipy.io import wavfile
    from frozen_retrieval.encoders import load_adapter, load_checkpoint_lock, resolve_checkpoint
    from issue174_heads import read_tokens, reduce_grid
    from issue193_corpus_data import RATE
    from issue193_corpus_prepare import stereo_features

    root = args.workspace / "research/modelling/frozen_encoder_retrieval/local_checkpoints"
    lock = load_checkpoint_lock(root / "checkpoint-lock.json")
    checkpoint, entry, digest = resolve_checkpoint("clap_music", root, lock)
    if str(digest) != read(args.prior / "preparation.json")["checkpoint"]:
        raise ValueError("CLAP checkpoint differs from Issue 198")
    adapter = load_adapter("clap_music", checkpoint, entry, digest, checkpoint_root=root,
                           device=args.feature_device)
    path = args.output / "feature-input.wav"

    def encode(wave):
        wavfile.write(path, RATE, wave)
        grid, tokens = read_tokens(adapter, path)
        temporal = reduce_grid(grid, tokens)["temporal"].float().numpy()
        stereo = stereo_features(wave)
        indices = np.round(np.linspace(0, len(stereo) - 1, len(temporal))).astype(int)
        return np.concatenate((temporal, stereo[indices]), axis=-1).astype(np.float16)

    return encode


def probe(train, validation):
    def unpack(rows):
        return np.stack([r["feature"] for r in rows]), np.array([r["label"] for r in rows])
    x, y = unpack(train)
    v, w = unpack(validation)
    if set(y) != set(w) or len(set(y)) < 2:
        raise ValueError("Both training and validation must contain every probe label")
    models = []
    for c in (.01, .1, 1.):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=400)).fit(x, y)
        models.append((np.mean(model.predict(v) == w), model))
    return max(models, key=lambda pair: pair[0])[1]


def interval(rows, field):
    by_family = defaultdict(list)
    for row in rows:
        if row.get(field) is not None and np.isfinite(row[field]):
            by_family[row["family"]].append(row[field])
    means = np.asarray([np.mean(v) for v in by_family.values()])
    ci = None
    if len(means) > 1:
        rng = np.random.default_rng(200)
        ci = np.quantile([rng.choice(means, len(means), replace=True).mean() for _ in range(1000)], [.025, .975]).tolist()
    return {"families": len(means), "cases": sum(map(len, by_family.values())),
            "family_mean": float(means.mean()) if len(means) else None, "ci95": ci}


def save_outcomes(output, rows, metrics, panels):
    write_json(output / "cases.json", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(str(row[k]) for k in panels)].append(row)
    write_json(output / "summary.json", {" / ".join(key): {m: interval(items, m) for m in metrics}
                                         for key, items in groups.items()})


def matched_differences(rows, outcome, arm, reference, keys):
    baseline = {tuple(row[k] for k in keys):row for row in rows if row["arm"] == reference}
    compared = []
    for row in rows:
        if row["arm"] != arm or row.get(outcome) is None:
            continue
        match = baseline.get(tuple(row[k] for k in keys))
        if match and match.get(outcome) is not None:
            compared.append({**row, "delta":float(row[outcome]) - float(match[outcome])})
    return interval(compared, "delta")
