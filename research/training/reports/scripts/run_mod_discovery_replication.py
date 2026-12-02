"""Reproduce one released LFO-net LPF run using the authors' assets and modules."""
import argparse
from pathlib import Path
import sys
from time import monotonic
from types import ModuleType

import numba
import numpy as np
import torch
import yaml

RESEARCH = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(RESEARCH / name) for name in ("data_generation", "training")]

NAMES = ("add_lfo", "sub_lfo", "env")
TABLE = "basics__fm_fold__78_1024.pt"
UPSTREAM = "ee5191b0b4da226885724734b0f902598e60e5f2"


@numba.njit(cache=True)
def lpc_forward(excitation, coefficients):
    output = excitation.copy()
    for b in range(output.shape[0]):
        for t in range(output.shape[1]):
            for k in range(min(t, coefficients.shape[2])):
                output[b, t] -= coefficients[b, t, k] * output[b, t - k - 1]
    return output


@numba.njit(cache=True)
def lpc_backward(grad_output, output, coefficients):
    excitation_grad = grad_output.copy()
    coeff_grad = np.zeros_like(coefficients)
    for b in range(output.shape[0]):
        for t in range(output.shape[1] - 1, -1, -1):
            for k in range(min(t, coefficients.shape[2])):
                j = t - k - 1
                coeff_grad[b, t, k] = -excitation_grad[b, t] * output[b, j]
                excitation_grad[b, j] -= excitation_grad[b, t] * coefficients[b, t, k]
    return excitation_grad, coeff_grad


class LPC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, excitation, coefficients):
        x, a = (t.detach().contiguous().cpu().numpy() for t in (excitation, coefficients))
        y = lpc_forward(x, a)
        ctx.arrays = (y, a)
        ctx.device = excitation.device
        return torch.from_numpy(y).to(excitation.device)

    @staticmethod
    def backward(ctx, grad):
        y, a = ctx.arrays
        dx, da = lpc_backward(grad.detach().contiguous().cpu().numpy(), y, a)
        return torch.from_numpy(dx).to(ctx.device), torch.from_numpy(da).to(ctx.device)


def sample_wise_lpc(excitation, coefficients, zi=None):
    if zi is not None:
        raise ValueError("Replication expects the initial filter state to be zero")
    return LPC.apply(excitation, coefficients)


def install_lpc():
    module = ModuleType("torchlpc")
    module.sample_wise_lpc = sample_wise_lpc
    sys.modules[module.__name__] = module


def parity():
    from filters import sample_wise_lpc_scriptable

    x = torch.linspace(-.5, .7, 12, dtype=torch.double)[None].requires_grad_()
    a = torch.linspace(-.35, .25, 24, dtype=torch.double).reshape(1, 12, 2).requires_grad_()
    actual = sample_wise_lpc(x, a)
    expected = sample_wise_lpc_scriptable(x.detach(), a.detach())
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
    if not torch.autograd.gradcheck(sample_wise_lpc, (x, a)):
        raise ValueError("LPC gradients failed finite differences")


def spec(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))["init_args"]


def setup(args):
    from audio_config import AudioConfig
    from auraloss.freq import MultiResolutionSTFTLoss
    from feature_extraction import LogMelSpecFeatureExtractor
    from models import Spectral2DCNN
    from synth_modules import BiquadWQFilter, WavetableOsc
    from synths import ComposableSynth

    config = args.source / "configs/synthetic"
    ac = AudioConfig(**spec(config / "misc/audio_config.yml"))
    fe_options = spec(config / "misc/log_mel_spec_dd50.yml")
    fe_options["eps"] = float(fe_options["eps"])
    frontend = LogMelSpecFeatureExtractor(**fe_options)
    model_options = spec(config / "models/spectral_2dcnn_dd50__ase__lfo_frame_8_hz.yml")
    model_options.pop("fe")
    model = Spectral2DCNN(frontend, **model_options).to(args.device)
    if args.channels_last:
        torch.nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
        def channel_last(_module, args):
            return (args[0].contiguous(memory_format=torch.channels_last),)
        for layer in model.cnn:
            layer.conv.register_forward_pre_hook(channel_last)
    table = torch.load(args.source / "data/wavetables/ableton" / TABLE, weights_only=True, map_location="cpu")
    oscillator = WavetableOsc(sr=ac.sr, wt=table, is_trainable=False)
    filter_options = spec(config / "synths/filter__lp.yml")
    filter_options["eps"] = float(filter_options["eps"])
    filt = BiquadWQFilter(**filter_options)
    synth = ComposableSynth(ac, oscillator, filt).to(args.device)
    return ac, model, synth, MultiResolutionSTFTLoss().to(args.device)


def dataset(args, ac):
    # Pandas only provides seed indexing here. Its optional PyArrow crashes this Windows runtime.
    sys.modules.setdefault("pyarrow", None)
    import pandas as pd
    from mod_discovery.datasets import SeedDataset
    from mod_discovery.modulations import ModSignalGenRandomBezier1D, ModSignalGenVitalCurves

    train_spec = yaml.safe_load((args.source / "configs/synthetic/train__mod_extraction__lpf.yml").read_text())["data"]["init_args"]
    test_spec = yaml.safe_load((args.source / "configs/synthetic/test_vital_curves__mod_extraction__lpf.yml").read_text())["data"]["init_args"]
    synthetic = ModSignalGenRandomBezier1D(**train_spec["mod_sig_gens"][0]["init_args"])
    real = ModSignalGenVitalCurves(str(args.source / "data/vital_curves__52_1501.pt"))
    ids = pd.DataFrame({"seed": np.arange(train_spec["n_seeds"])}).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    size = int(.2 * len(ids))
    split = len(ids) - 2 * size
    held = pd.DataFrame({"seed": np.arange(test_spec["n_seeds"])}).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    return {key: SeedDataset(ac, frame, [generator], ["q"], list(NAMES), n_frames=train_spec["n_frames"])
            for key, frame, generator in (("train", ids.iloc[:split], synthetic),
                                           ("dev", ids.iloc[split:split+size], synthetic),
                                           ("test", held.iloc[-int(.2 * len(held)):], real))}


def render(synth, batch, curves, phase):
    from util import interpolate_dim

    n = synth.ac.n_samples
    params = {name: interpolate_dim(curves[name].float(), n, dim=1, align_corners=True) for name in NAMES}
    return synth(n, batch["f0_hz"], batch[phase], params, {}, {"q_mod_sig": batch["q_0to1"]})["env_audio"][:, None]


def pack_all(args, datasets, synth, progress):
    from obruxo_training.trainer import atomic_torch_save

    target = args.output / "inputs.pt"
    if target.exists():
        value = torch.load(target, weights_only=True, map_location="cpu")
        if value["seed"] != args.seed:
            raise ValueError("Cached examples use a different split")
        return value["dataset"]
    pool = {}
    progress.set("Render published synthetic and held-out curves", sum(map(len, datasets.values())), 1)
    count = 0
    for name, dataset in datasets.items():
        values = {}
        loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False)
        for row in loader:
            guard(args)
            with torch.no_grad():
                values.setdefault("audio", []).append(render(synth, {k: v.to(args.device) for k,v in row.items()},
                                                            {k: row[k].to(args.device) for k in NAMES}, "phase").cpu())
            for key, val in row.items():
                values.setdefault(key, []).append(val)
            count += len(row["phase"])
            progress.update(count)
        pool[name] = {key: torch.cat(v) for key, v in values.items()}
    atomic_torch_save(target, {"seed": args.seed, "dataset": pool})
    return pool


def guard(args):
    if (args.output / "stop.request").exists():
        raise InterruptedError("Cooperative stop requested")


def choose(batch, ids, device):
    return {k: v[ids].to(device) for k, v in batch.items()}


def corr(x, y):
    x, y = (t.float() - t.float().mean(-1, keepdim=True) for t in (x, y))
    return (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1)).clamp_min(1e-9)


def predict(model, audio, device):
    # Keep large intermediate CNN activations in bf16 on XPU; run DSP/loss in float32.
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "xpu"):
        result = model({"audio": audio}, alpha_noise=None, alpha_linear=None)
    return {name: result[name].float() for name in NAMES}


@torch.no_grad()
def score(args, batch, model, synth, loss, *, curves_only=False, deadline=float("inf")):
    measurements, losses = [], []
    for begin in range(0, len(batch["phase"]), args.microbatch):
        if monotonic() >= deadline:
            raise TimeoutError("Training clock ended during development validation")
        row = choose(batch, slice(begin, begin + args.microbatch), args.device)
        estimate = predict(model, row["audio"], args.device)
        pc = torch.stack([corr(estimate[n], row[n]) for n in NAMES], dim=1)
        measurements.append(pc.cpu())
        if not curves_only:
            value = loss(render(synth, row, estimate, "phase_hat"), row["audio"])
            losses.extend([value.detach().item()] * len(pc))
    return torch.cat(measurements), float(np.mean(losses)) if losses else None


def train(args, model, synth, loss, pool, progress):
    from schedulefree import AdamWScheduleFree
    from obruxo_training.audit import write_json
    from obruxo_training.trainer import atomic_torch_save

    optimizer = AdamWScheduleFree(model.parameters(), lr=.005, betas=(.9, .999), weight_decay=.01, foreach=False)
    run_rng = torch.Generator().manual_seed(args.seed)
    checkpoint = args.output / "resume.pt"
    best = None
    traces, elapsed, update = [], 0., 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        run_rng.set_state(saved["rng"])
        best, traces, elapsed, update = (saved[k] for k in ("best", "traces", "elapsed", "updates"))
    started = monotonic() - elapsed
    deadline = started + args.seconds
    updates_per_epoch = (len(pool["train"]["phase"]) + 31) // 32
    progress.set("Train LPF LFO-net · optimizer updates", args.epochs * updates_per_epoch, 2)
    for epoch in range(len(traces) + 1, args.epochs + 1):
        model.train()
        optimizer.train()
        order = torch.randperm(len(pool["train"]["phase"]), generator=run_rng)
        pending = False
        for group in order.split(32):
            if monotonic() > deadline - 5:
                pending = True
                break
            guard(args)
            optimizer.zero_grad(set_to_none=True)
            for indices in group.split(args.microbatch):
                if monotonic() >= deadline:
                    pending = True
                    break
                row = choose(pool["train"], indices, args.device)
                estimate = predict(model, row["audio"], args.device)
                value = loss(render(synth, row, estimate, "phase_hat"), row["audio"])
                (value * len(indices) / len(group)).backward()
            if pending:
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            update += 1
            if update == 1 or update % 5 == 0:
                progress.update(update, log=True, message=f"Epoch {epoch} · loss {value.detach().item():.5f}")
        if pending:
            break
        optimizer.eval()
        model.eval()
        try:
            pc, validation = score(args, pool["dev"], model, synth, loss, deadline=deadline)
        except TimeoutError:
            break
        entry = {"epoch": epoch, "update": update, "seconds": monotonic() - started,
                 "validation_mss": validation, "pcc": pc.mean(0).tolist()}
        traces.append(entry)
        if best is None or validation < best["validation_mss"]:
            best = {**entry, "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        atomic_torch_save(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                      "rng": run_rng.get_state(), "best": best, "traces": traces,
                                      "elapsed": monotonic() - started, "updates": update})
        write_json(args.output / "curves.json", traces)
        progress.update(update, log=True, message=f"Epoch {epoch} · dev loss {validation:.5f} · filter PCC {pc[:,1].mean():.3f}")
    spent = monotonic() - started
    if best is None:
        raise RuntimeError("No validated checkpoint completed")
    model.load_state_dict(best["model"])
    model.eval()
    progress.set("Score held-out Vital curves at the best checkpoint", len(pool["test"]["phase"]), 3)
    pc, test_loss = score(args, pool["test"], model, synth, loss)
    test = pool["test"]
    baseline = torch.stack([corr(test[n], test[n].roll(len(test[n])//2, dims=0)) for n in NAMES], dim=1)
    rng = np.random.default_rng(args.seed)
    metrics = {}
    for i, name in enumerate(NAMES):
        unique, reverse = torch.unique(test[name], dim=0, return_inverse=True)
        ids = reverse.numpy()
        sums = np.bincount(ids, weights=pc[:, i].numpy())
        counts = np.bincount(ids)
        groups = rng.integers(len(unique), size=(3000, len(unique)))
        boots = sums[groups].sum(1) / counts[groups].sum(1)
        metrics[name] = {"pcc": float(pc[:, i].mean()), "shuffled_pcc": float(baseline[:, i].mean()),
                         "curve_count": len(unique), "curve_bootstrap_interval": np.quantile(boots, [.025, .975]).tolist()}
    write_json(args.output / "results.json", {
        "revision": UPSTREAM, "wavetable": TABLE, "seed": args.seed, "trained_seconds": spent,
        "epochs": len(traces), "updates": update, "best": {k:v for k,v in best.items() if k != "model"},
        "case_counts": {k:len(v["phase"]) for k,v in pool.items()}, "test_mss": test_loss,
        "metrics": metrics})
    atomic_torch_save(args.output / "best.pt", {"model": best["model"]})
    progress.update(progress.total, state="complete", message="best-checkpoint score saved")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "deps", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=10800)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--device", choices=("cpu", "xpu"), default="xpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seconds not in range(1,10801) or args.microbatch < 1:
        parser.error("invalid training budget or microbatch")
    args.source, args.deps, args.output = (p.resolve() for p in (args.source,args.deps,args.output))
    if (args.source / "REVISION").read_text().strip() != UPSTREAM:
        raise ValueError("Unexpected upstream source")
    sys.path[:0] = [str(args.source), str(args.source / "mod_discovery"), str(args.deps)]
    from obruxo_training.surrogate_pilot import Progress

    args.output.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.output)
    progress.stage_count = 3
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    install_lpc()
    try:
        parity()
        ac, model, synth, loss = setup(args)
        records = dataset(args, ac)
        if args.smoke:
            rows = next(iter(torch.utils.data.DataLoader(records["train"],batch_size=args.microbatch)))
            rows = {k:v.to(args.device) for k,v in rows.items()}
            with torch.no_grad():
                wave = render(synth, rows, {key:rows[key] for key in NAMES}, "phase")
            print("Reference synth render passed", flush=True)
            for trial in range(3):
                started = monotonic()
                model.zero_grad(set_to_none=True)
                estimate = predict(model, wave, args.device)
                value = loss(render(synth, rows, estimate, "phase_hat"), wave)
                value.backward()
                print(f"LPC parity and backward passed, trial {trial}: loss {value.item():.6f}, "
                      f"{monotonic()-started:.3f} seconds", flush=True)
            return
        pool = pack_all(args, records, synth, progress)
        train(args, model, synth, loss, pool, progress)
    except InterruptedError as e:
        progress.update(progress.done, state="stopped", message=str(e))
        raise
    except Exception as e:
        progress.update(progress.done, state="failed", message=str(e))
        raise


if __name__ == "__main__":
    run()
