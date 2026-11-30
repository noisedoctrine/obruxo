"""Frozen temporal readouts for BEATs, standalone MuQ and EnCodec."""

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from frozen_retrieval.encoders import (FrozenAdapter, _beats_sequence, file_sha256, load_adapter, load_checkpoint_lock,
                                       resolve_checkpoint, resolve_source_checkout)
from obruxo_training.trainer import atomic_torch_save


LABELS = {"beats_iter3_plus": "BEATs", "muq_audio": "MuQ", "encodec_24khz": "EnCodec"}
COLORS = {"beats_iter3_plus": "#c13460", "muq_audio": "#494c92", "encodec_24khz": "#118aaa"}
WIDTHS = {"beats_iter3_plus": 768, "muq_audio": 1024, "encodec_24khz": 128}
PINNED = {
    "muq_audio": ("OpenMuQ/MuQ-large-msd-iter", "0562a57814f6f8bbd9fdea0a25921a2fce1a841a", "muq_audio_0562a57",
                  "273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6"),
    "encodec_24khz": ("facebook/encodec_24khz", "c5e61996c75613cfd18f4c53cc06667932675776", "encodec_24khz",
                     "37a7cb100f71a29e6c1d815aca8666a1d7ea8885ebe44c306c751a5103559d57"),
}


def shape(name):
    return {"temporal": [16, WIDTHS[name]], "global": [0, WIDTHS[name]]}


def specs_for(root):
    lock = load_checkpoint_lock(root / "checkpoint-lock.json")
    result = {}
    for name in LABELS:
        if name == "beats_iter3_plus":
            checkpoint, entry, digest = resolve_checkpoint(name, root, lock)
            result[name] = {"checkpoint": str(checkpoint), "entry": entry, "weights_sha256": digest}
            continue
        repo, revision, folder, expected = PINNED[name]
        checkpoint = (root / folder).resolve(strict=True)
        actual = file_sha256(checkpoint / "model.safetensors")
        if actual != expected:
            raise ValueError(f"Unexpected weights for {name}: {actual}")
        result[name] = {"checkpoint": str(checkpoint), "revision": revision, "repository_id": repo,
                        "weights_sha256": actual, "config_sha256": file_sha256(checkpoint / "config.json")}
    return result


def open_encoder(root, name, spec):
    from pathlib import Path

    checkpoint = Path(spec["checkpoint"])
    if name == "beats_iter3_plus":
        entry = spec["entry"]
        return load_adapter(name, checkpoint, entry, spec["weights_sha256"], checkpoint_root=root,
                            device="xpu", source_root=resolve_source_checkout(root, entry))
    if name == "muq_audio":
        from muq import MuQ

        model = MuQ.from_pretrained(str(checkpoint), local_files_only=True, strict=True)
        input_adapter = "muq_mulan"  # Same mono, 24 kHz preprocessing as the earlier MuQ-MuLan audio path.
    else:
        from transformers import AutoModel

        model = AutoModel.from_pretrained(str(checkpoint), local_files_only=True, use_safetensors=True)
        input_adapter = name
    model.eval().requires_grad_(False).to("xpu")
    return FrozenAdapter(input_adapter, checkpoint, spec, spec["weights_sha256"], "xpu", model, torch, np)


def feature(name, adapter, path):
    waveform, _ = adapter._audio(path)
    signal = torch.from_numpy(waveform).unsqueeze(0).to(device="xpu", dtype=torch.float32)
    model = adapter.model
    with torch.inference_mode():
        if name == "beats_iter3_plus":
            hid, _ = model.extract_features(signal, padding_mask=None)
            frames = _beats_sequence(hid, int(model.input_patch_size), model.preprocess(signal).shape[1])
        elif name == "muq_audio":
            frames = model(signal, output_hidden_states=False).last_hidden_state[0]
        else:
            signal = signal.unsqueeze(1)
            if bool(getattr(model.config, "normalize", False)):
                signal = signal / (signal.square().mean(dim=-1, keepdim=True).sqrt() + 1e-8)
            frames = model.encoder(signal)[0].T
        if frames.ndim != 2 or not len(frames) or frames.shape[1] != WIDTHS[name] or not torch.isfinite(frames).all():
            raise ValueError(f"Invalid temporal features for {name}: {tuple(frames.shape)}")
        pooled = F.adaptive_avg_pool1d(frames.T[None].float(), 16)[0].T.contiguous().cpu()
    return pooled


def encode(out, root, name, spec, examples, paths, progress, stage, *, test=False):
    progress.set(f"Extract {LABELS[name]} {'test' if test else 'training and development'} features", len(paths), stage)
    destination = out / f"{name}{'-test' if test else ''}-features.pt"
    ids = [row["files"][kind]["sha256"] for row, kind in examples]
    if destination.exists():
        saved = torch.load(destination, map_location="cpu", weights_only=True)
        if saved["input_sha256"] != ids or saved["shape"] != shape(name):
            raise ValueError(f"Feature cache does not match frozen inputs: {name}")
        progress.update(len(paths))
        return saved
    adapter = open_encoder(root, name, spec)
    enc, elapsed = [], []
    for index, path in enumerate(paths, 1):
        start = perf_counter()
        enc.append(feature(name, adapter, path))
        elapsed.append(perf_counter() - start)
        progress.update(index)
    del adapter
    torch.xpu.empty_cache()
    saved = {"values": {"temporal": torch.stack(enc), "global": torch.empty(len(enc), 0, WIDTHS[name])},
             "input_sha256": ids, "shape": shape(name), "encoder_seconds": elapsed}
    atomic_torch_save(destination, saved)
    return saved
