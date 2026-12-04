"""Matched simple/corpus training × simple/corpus testing of the #197 temporal readout."""
from types import SimpleNamespace

import numpy as np

from issue193_corpus_prepare import load_features, read
from issue197_models import GRID, Temporal, state
from issue197_native import clock_check, draw, host, score, spectrum
from issue200_common import order, save_outcomes
from obruxo_data.hashing import canonical_sha256
from obruxo_training.audit import write_json


def run(args, render, progress):
    prior = args.workspace / "tmp/issue195-routing"
    old = args.workspace / "tmp/issue197-recovery"
    groups = read(prior / "manifest.json")["groups"]
    depths = read(prior / "calibration.json")["depths"]
    hosts = SimpleNamespace(corpus=args.corpus.parent)
    selected = {}
    reserved = set()
    used_groups = set()
    confirmation = [r for r in groups["train"] if order("temporal-confirm/" + r["group"])[0] < 32]
    groups = {**groups, "confirmation":confirmation,
              "train":[r for r in groups["train"] if order("temporal-confirm/" + r["group"])[0] >= 32]}
    for fold, limit in (("test",args.presets[2]), ("dev",args.presets[1]), ("confirmation",args.presets[2]),
                        ("train",args.presets[0])):
        candidates = sorted(groups[fold], key=lambda r: order(r["id"]))
        donor = "anchor" if fold == "train" else "swap"
        selected[fold] = [r for r in candidates if canonical_sha256(r[donor]) not in reserved
                          and r["group"] not in used_groups][:limit]
        reserved.update(canonical_sha256(r[donor]) for r in selected[fold])
        used_groups.update(r["group"] for r in selected[fold])
    if any(not members for members in selected.values()):
        raise ValueError("Cannot form nonempty family- and donor-disjoint temporal folds")
    write_json(args.output / "membership.json", {k:[[r["id"],r["group"], canonical_sha256(r["anchor" if k=="train" else "swap"])]
               for r in v] for k,v in selected.items()})
    clock = clock_check(hosts, selected["train"][0], depths, render)
    write_json(args.output / "clock.json", clock)
    models, samples = {}, {"simple": [], "corpus": []}
    progress.set("Prepare paired temporal training spectra", len(selected["train"]), 2)
    for i,row in enumerate(selected["train"],1):
        spectra = {}
        for domain in samples:
            path = (old / "cache" / (row["id"]+".pt") if domain == "simple"
                    else prior / "bank" / (row["id"]+"-core.pt"))
            if path.is_file():
                data = load_features(path)
                spectra[domain] = data.get("cutoff", {}).get("spectrum", [None])[0]
            else:
                r, doc = host(hosts,row,domain)
                target = state(row["anchor"],"cutoff",row["rate"],row["strength"])
                spec = spectrum(draw(render,r,doc,depths,[target],0,"train-"+domain)[0])
                spectra[domain] = spec[0] if spec else None
        if all(spec is not None for spec in spectra.values()):
            for domain,spec in spectra.items():
                samples[domain].append((row,spec))
        progress.update(i)
    if not samples["corpus"]:
        raise ValueError("No paired training spectra survived native QA")
    for domain,data in samples.items():
        models[domain] = Temporal(data,clock)
    mean = np.mean([r["anchor"] for r,_ in samples["corpus"]],axis=0)
    write_json(args.output/"training.json", {"matched_presets":len(samples["corpus"]),
               "ids":[r["id"] for r,_ in samples["corpus"]], "mean_curve":mean.tolist(), "ridge_alpha":100.})
    results = []
    panels = ("dev", "test", "confirmation")
    progress.set("Score temporal recovery on independent phrases", sum(len(selected[f]) for f in panels), 5)
    for fold in panels:
        for row in selected[fold]:
            case = []
            for domain in models:
                r, doc = host(hosts,row,domain)
                truth = state(row["swap"], "cutoff",row["rate"],row["strength"])
                spec = spectrum(draw(render,r,doc,depths,[truth],0,"input-"+domain)[0])
                if spec is None:
                    break
                curves, traces = {"mean":mean}, {}
                for arm,model in models.items():
                    curve,trace,phase = model.predict(row,spec[0])
                    curves[arm] = curve
                    traces[arm] = float(np.mean(abs(trace - np.interp(phase,GRID,truth["curve"]))))
                traces["mean"] = float(np.mean(abs(np.interp(phase,GRID,mean)-np.interp(phase,GRID,truth["curve"]))))
                candidates = [truth, truth, {**truth,"label":"off"}, *[{**truth,"curve":c.tolist()} for c in curves.values()]]
                specs = [spectrum(w) for w in draw(render,r,doc,depths,candidates,2,"transfer-"+domain)]
                errors = [score(specs[0], s) for s in specs[1:]]
                if specs[0] is None or any(err is None for err in errors):
                    break
                floor,off,*prediction = errors
                for (arm,c),err in zip(curves.items(),prediction,strict=True):
                    case.append({"id":row["id"],"family":row["group"],"fold":fold,"domain":domain,"arm":arm,
                                 "trace_mae":traces[arm],"curve_mae":float(np.mean(abs(c-row["swap"]))),
                                 "error":err,"off":off,"repeat":floor,
                                 "recovery":1-(err-floor)/(off-floor) if off>max(1e-6,2*floor) else None})
            if len(case) == 6:
                for item in case:
                    base = next(x for x in case if x["domain"]==item["domain"] and x["arm"]=="simple")
                    item["gain_over_simple_training"] = (item["recovery"]-base["recovery"]
                                                         if item["recovery"] is not None else None)
                results.extend(case)
            progress.update(progress.done+1)
    save_outcomes(args.output, results, ("trace_mae","curve_mae","error","recovery","gain_over_simple_training"),
                  ("fold","domain","arm"))
