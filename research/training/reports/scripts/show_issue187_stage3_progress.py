"""Display worker status, recent events and optional live SAME-S training curves."""

import argparse
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from show_issue183_flow_matching import configure_fonts, enable_windows_dpi_awareness, read_json


CURVE_ARMS = (("residual_mlp", "Residual MLP", "#1264a3"), ("transformer", "Transformer", "#ab501c"))
CURVE_METRICS = (("loss", "Training latent MSE"), ("mel_log1p", "Validation MEL-log1p"),
                 ("spectral_loss", "Validation shared #185 loss"))


def configure_dpi(root):
    if os.name == "nt":
        try:
            root.update_idletasks()
            window_dpi = ctypes.windll.user32.GetDpiForWindow
            window_dpi.argtypes = [ctypes.c_void_p]
            window_dpi.restype = ctypes.c_uint
            dpi = window_dpi(root.winfo_id())
            if dpi:
                root.tk.call("tk", "scaling", dpi / 72)
        except (AttributeError, OSError):
            pass
    configure_fonts(root)
    return float(root.tk.call("tk", "scaling")) * 72 / 96


def curve_points(run, reference):
    result = {}
    for name, _, _ in CURVE_ARMS:
        filename = f"arm-latent-{name}.json"
        report = read_json(run / filename) or read_json(reference / filename) or {}
        result[name] = {"loss": [(row["update"], row["loss"]) for row in report.get("logs", [])]}
        for metric, _ in CURVE_METRICS[1:]:
            result[name][metric] = sorted((int(step), row[metric]) for step, row in report.get("checkpoints", {}).items()
                                          if row.get(metric) is not None)
    return result


def live_curves(parent, run, reference):
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    options = ttk.Frame(parent)
    options.pack(fill="x")
    full_history = tk.BooleanVar(value=False)
    ttk.Checkbutton(options, text="Show full training history", variable=full_history).pack(side="left")
    ttk.Label(options, text="Training shown every 100 updates. Validation shown every 500.").pack(side="right")
    figure = Figure(figsize=(10, 3), dpi=96, layout="constrained")
    axes = figure.subplots(1, len(CURVE_METRICS), sharex=True)
    canvas = FigureCanvasTkAgg(figure, master=parent)
    canvas.get_tk_widget().pack(fill="both", expand=True, pady=("3p", "4p"))
    previous = None

    def redraw(force=False):
        nonlocal previous
        points = curve_points(run, reference)
        if points == previous and not force:
            return
        previous = points
        minimum = 0 if full_history.get() else 4000
        latest = max((step for metrics in points.values() for series in metrics.values() for step, _ in series), default=6000)
        for axis, (metric, title) in zip(axes, CURVE_METRICS, strict=True):
            axis.clear()
            for name, label, color in CURVE_ARMS:
                series = [(step, value) for step, value in points[name][metric] if step >= minimum]
                if series:
                    updates, values = zip(*series, strict=True)
                    axis.plot(updates, values, label=label, color=color, linewidth=1.5,
                              marker="o" if metric != "loss" else None, markersize=3)
            axis.axvline(6000, color="#657587", linestyle="--", linewidth=.9)
            axis.set(title=title, xlabel="Optimizer updates", xlim=(minimum, max(6500, latest + 250)))
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
            axis.grid(alpha=.22)
            axis.spines[["top", "right"]].set_visible(False)
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(fontsize=8, frameon=False)
        canvas.draw_idle()

    full_history.trace_add("write", lambda *_: redraw(force=True))
    return redraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--title", default="OBRUXO · Stage 3 Vital patch recovery")
    parser.add_argument("--stop-request", type=Path, help="request a cooperative stop at the next matched checkpoint")
    parser.add_argument("--training-reference", type=Path, help="show live SAME-S curves with the original training reports as history")
    args = parser.parse_args()
    enable_windows_dpi_awareness()
    root = tk.Tk()
    root.title(args.title)
    scale = configure_dpi(root)
    width, height = (1240, 660) if args.training_reference else (790, 345)
    width = round(min(width * scale, root.winfo_screenwidth() * .94))
    height = round(min(height * scale, root.winfo_screenheight() * .87))
    root.geometry(f"{width}x{height}")
    root.minsize(min(width, round(790 * scale)), min(height, round((520 if args.training_reference else 300) * scale)))
    panel = ttk.Frame(root, padding="10p")
    panel.pack(fill="both", expand=True)
    phase = ttk.Label(panel, text="Waiting for worker status", font=("Segoe UI", 13, "bold"))
    phase.pack(anchor="w")
    stage = ttk.Progressbar(panel)
    stage.pack(fill="x", pady=(8, 4))
    details = ttk.Label(panel)
    details.pack(anchor="w")
    overall = ttk.Progressbar(panel)
    overall.pack(fill="x", pady=(8, 4))
    total = ttk.Label(panel)
    total.pack(anchor="w")
    controls = ttk.Frame(panel)
    controls.pack(side="bottom", fill="x")
    events = ttk.Label(panel, justify="left", wraplength=width - round(28 * scale))
    events.pack(side="bottom", fill="x", expand=args.training_reference is None, pady="5p", anchor="w")
    refresh_curves = live_curves(panel, args.runs[-1], args.training_reference) if args.training_reference else None
    paused = False

    def refresh():
        if not paused:
            if refresh_curves is not None:
                refresh_curves()
            for index, run in reversed(list(enumerate(args.runs))):
                try:
                    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                count, limit = status["completed"], max(status["total"], 1)
                training = refresh_curves is not None and status["phase"].endswith(" updates")
                offset = limit - 500 if training else 0
                phase.config(text=f"{status['phase']} · {status['state']}")
                stage.config(maximum=limit - offset, value=max(0, count - offset))
                timestamp = datetime.fromisoformat(status["updated_at"]).astimezone().strftime("%H:%M:%S")
                details.config(text=f"{count:,} / {limit:,} · {status['failures']} failures · updated {timestamp}")
                stage_fraction = max(0, status["stage_index"] - 1 + max(0, count - offset) / (limit - offset)) / status["stage_count"]
                overall.config(maximum=len(args.runs), value=index + stage_fraction)
                total.config(text=f"Phase {status['stage_index']} of {status['stage_count']} · Worker {index + 1} of {len(args.runs)}")
                if args.stop_request is not None:
                    requested = args.stop_request.exists()
                    request_stop.config(text="Stop requested" if requested else "Stop after this round",
                                        state="disabled" if requested or status["state"] in {"complete", "stopped", "failed"} else "normal")
                try:
                    with (run / "events.log").open("rb") as stream:
                        stream.seek(max(0, stream.seek(0, 2) - 4096))
                        events.config(text="\n".join(stream.read().decode("utf-8", errors="replace").splitlines()[-5:]))
                except OSError:
                    pass
                break
        root.after(2500, refresh)

    def toggle():
        nonlocal paused
        paused = not paused
        play.config(text="Play monitor" if paused else "Pause monitor")

    play = ttk.Button(controls, text="Pause monitor", command=toggle)
    play.pack(side="left")
    ttk.Button(controls, text="Stop monitor", command=root.destroy).pack(side="left", padx=6)
    ttk.Label(controls, text="Play/Pause and Stop monitor affect the display only").pack(side="left")
    if args.stop_request is not None:
        def stop_worker():
            args.stop_request.touch()
            request_stop.config(text="Stop requested", state="disabled")

        request_stop = ttk.Button(controls, text="Stop after this round", command=stop_worker)
        request_stop.pack(side="right", padx=6)
    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
