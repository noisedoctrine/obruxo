"""Display the current Issue 174 worker stage and recent durable events."""

import json
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk


def main(directory, title="OBRUXO · Issue 174 inverse model pilot"):
    root = tk.Tk()
    root.title(title)
    root.geometry("730x290")
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    phase = ttk.Label(frame, text="Waiting for worker", font=("Segoe UI", 13, "bold"))
    phase.pack(anchor="w")
    stage = ttk.Progressbar(frame)
    stage.pack(fill="x", pady=5)
    details = ttk.Label(frame)
    details.pack(anchor="w")
    overall = ttk.Progressbar(frame)
    overall.pack(fill="x", pady=5)
    events = ttk.Label(frame, justify="left", wraplength=690)
    events.pack(anchor="w", fill="x", pady=8)
    controls = ttk.Frame(frame)
    controls.pack(side="bottom", fill="x")
    paused = False

    def refresh():
        if not paused:
            try:
                status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
                phase.configure(text=f"{status['phase']} · {status['state']}")
                done, total = status["completed"], max(status["total"], 1)
                stage.configure(value=done, maximum=total)
                index, count = status["stage_index"], status["stage_count"]
                overall.configure(value=(index - 1) + done / total, maximum=count)
                details.configure(text=f"{done}/{total} · Stage {index}/{count} · {status['failures']} failures · Updated {status['updated_at']}")
                with (directory / "events.log").open("rb") as handle:
                    handle.seek(max(0, handle.seek(0, 2) - 4096))
                    lines = handle.read().decode("utf-8", errors="replace").splitlines()[-4:]
                events.configure(text="\n".join(lines))
            except (OSError, ValueError):
                pass
        root.after(3000, refresh)

    def toggle():
        nonlocal paused
        paused = not paused
        play.configure(text="Play monitor" if paused else "Pause monitor")

    play = ttk.Button(controls, text="Pause monitor", command=toggle)
    play.pack(side="left")
    ttk.Button(controls, text="Stop monitor", command=root.destroy).pack(side="left", padx=6)
    ttk.Label(controls, text="The worker continues independently.").pack(side="left")
    refresh()
    root.mainloop()


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
