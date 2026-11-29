"""Display Stage 3 worker status and recent events from disk."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    root = tk.Tk()
    root.title("OBRUXO · Stage 3 Vital patch recovery")
    root.geometry("790x345")
    root.minsize(680, 300)
    panel = ttk.Frame(root, padding=14)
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
    events = ttk.Label(panel, justify="left", wraplength=730)
    events.pack(fill="both", expand=True, pady=8, anchor="w")
    controls = ttk.Frame(panel)
    controls.pack(fill="x")
    paused = False

    def refresh():
        if not paused:
            for index, run in reversed(list(enumerate(args.runs))):
                try:
                    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                count, limit = status["completed"], max(status["total"], 1)
                phase.config(text=f"{status['phase']} · {status['state']}")
                stage.config(maximum=limit, value=count)
                timestamp = datetime.fromisoformat(status["updated_at"]).astimezone().strftime("%H:%M:%S")
                details.config(text=f"{count:,} / {limit:,} · {status['failures']} failures · updated {timestamp}")
                stage_fraction = max(0, status["stage_index"] - 1 + count / limit) / status["stage_count"]
                overall.config(maximum=len(args.runs), value=index + stage_fraction)
                total.config(text=f"Phase {status['stage_index']} of {status['stage_count']} · Worker {index + 1} of {len(args.runs)}")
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
    ttk.Label(controls, text="Controls affect monitoring only").pack(side="left")
    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
