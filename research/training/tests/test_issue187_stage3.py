import importlib
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile


def test_baseline_requires_original_float32_audio(monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "reports/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    stage3 = importlib.import_module("run_issue187_stage3")
    monkeypatch.setattr(stage3, "BASELINE", tmp_path)
    case = {"case_id": "case"}
    case_dir = tmp_path / "cases"
    case_dir.mkdir()
    stage3.BASE.write_json(case_dir / "case.json", {"case_hash": stage3.BASE.canonical_sha256(case),
                                                   "models": {"residual_mlp": {"native_mrstft": 1.}}})
    source, start, optimized = (np.full((8, 2), value, dtype=np.float32) for value in (.25, .125, .375))
    ledger = {f"case:{role}": {"status": "accepted", "qa": {"actual_frames": 8, "actual_channels": 2,
                                                           "audio_float32_sha256": stage3.experiment.audio_float32_sha256(wave)}}
              for role, wave in zip(stage3.ROLES, (source, start, optimized), strict=True)}
    wavfile.write(tmp_path / "source.wav", stage3.BASE.SAMPLE_RATE, source)
    np.save(tmp_path / "start.npy", start)
    wavfile.write(tmp_path / "optimized-preview.wav", stage3.BASE.SAMPLE_RATE, optimized * 2)

    audit = stage3.audit_baseline([case], ledger, [tmp_path])
    assert audit["legacy_mrstft_valid"] == 1
    assert audit["matched_waveforms"] == {"source": 1, "start": 1, "residual_mlp": 0}
    assert not audit["comparable"]

    np.savez(tmp_path / "archive.npz", optimized=optimized)
    audit = stage3.audit_baseline([case], ledger, [tmp_path])
    assert audit["matched_cases"] == 1
    assert audit["comparable"]
