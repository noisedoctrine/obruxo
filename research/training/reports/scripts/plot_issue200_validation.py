"""Plot recorded validation and training curves for Issue 200."""
import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

NAMES = {"baseline":"Audio baseline", "known":"Supplied oscillator descriptions",
         "joint":"Joint component prediction", "paired":"Paired edit loss"}
COLORS = {"baseline":"#295593", "known":"#287459", "joint":"#ae5634", "paired":"#82499a"}


def render(folder):
    fig = Figure(figsize=(10, 6.3), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex="col")
    for col,(run,title) in enumerate((("components","Component binding"),("paired-edits","Paired edit training"))):
        run_path = folder / run
        rows = json.loads((run_path/"curves.json").read_text(encoding="utf-8"))
        config = json.loads((run_path/"protocol.json").read_text(encoding="utf-8"))
        for arm in sorted({r["arm"] for r in rows}):
            for seed,style in ((config["seed"],"-"),(config["seed"]+1,"--")):
                series = [r for r in rows if r["arm"]==arm and r["seed"]==seed]
                updates = [r["round"]*config["updates"] for r in series]
                label = NAMES[arm] if style=="-" else None
                axes[0,col].plot(updates,[r["validation"] for r in series],style,color=COLORS[arm],label=label)
                axes[1,col].plot(updates,[r["train_loss"] for r in series],style,color=COLORS[arm])
        axes[0,col].set(title=title, ylabel="Validation score", ylim=(.075,.185))
        axes[1,col].set(xlabel="Optimizer updates", ylabel="Training loss")
        axes[0,col].legend(frameon=False,fontsize=8,loc="lower left")
        for ax in axes[:,col]:
            ax.grid(alpha=.25)
    fig.suptitle("Held-out validation stalls while training loss falls\nSolid: seed 200   Dashed: seed 201")
    fig.savefig(folder/"validation-curves.png",dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    render(p.parse_args().folder)
