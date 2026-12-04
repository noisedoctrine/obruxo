"""Score stopped Issue 200 runs from render receipts and matching Issue 198 features."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("tmp")
SIGNS = ("A", "B", "off", "both")
SEED = 200
SNAPSHOT = None


def load(run, name):
    if SNAPSHOT is not None and name == "membership.json":
        with gzip.open(SNAPSHOT / run.name.removeprefix("issue200-") / "membership.json.gz", "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads((run/name).read_text(encoding="utf-8"))


def receipts(path):
    if SNAPSHOT is None:
        stream = path.open(encoding="utf-8")
    else:
        name = path.parent.name
        relative = (Path("issue198-matched-receipts.jsonl.gz") if name == "issue198-routing" else
                    Path(name.removeprefix("issue200-")) / "accepted-receipts.jsonl.gz")
        stream = gzip.open(SNAPSHOT / relative, "rt", encoding="utf-8")
    with stream as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["status"] == "accepted":
                yield row


def feature(row):
    qa = row["qa"]
    left, right = qa["dc_offset"]
    return [np.log10(max(1e-12, qa[k])) for k in ("rms", "peak", "tail_rms")] + [left, right]


def intervals(items):
    groups = defaultdict(list)
    for family, answer in items:
        groups[family].append(float(answer))
    shares = np.asarray([np.mean(a) for a in groups.values()])
    if not len(shares):
        return {"n":0,"families":0,"rate":None}
    rng = np.random.default_rng(SEED)
    bootstrap = shares[rng.integers(len(shares),size=(2000,len(shares)))].mean(axis=1)
    return {"n":len(items),"families":len(groups),"rate":float(shares.mean()),
            "case_rate":float(np.mean([a for _,a in items])),
            "ci95":np.quantile(bootstrap,[.025,.975]).tolist()}


def fit(groups):
    def arrays(rows):
        return np.stack([r[2] for r in rows]), [r[1] for r in rows]
    x,y = arrays(groups["train"])
    w,z = arrays(groups["validation"])
    models = [make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1200)).fit(x,y)
              for c in (.01,.1,1.)]
    return max(models,key=lambda model:model.score(w,z))


def assignments():
    run = ROOT/"issue200-assignments-retry"
    prior = ROOT/"issue198-routing"
    members = load(run,"membership.json")
    accepted = defaultdict(dict)
    for row in receipts(run/"renders.jsonl"):
        preset,label = row["label"].split("/")
        accepted[preset][label] = row
    complete = {p:c for p,c in accepted.items() if set(SIGNS+("repeatA","repeatB")) <= c.keys()}
    by_fold = {fold:[(p,family) for p,family in members[fold] if p in complete]
               for fold in ("train","validation","test")}
    print("assignments complete", {fold:len(v) for fold,v in by_fold.items()},flush=True)
    active = {r["provenance"]["request_id"] for cases in complete.values() for label,r in cases.items() if label in SIGNS}
    matched = {}
    for r in receipts(prior/"renders.jsonl"):
        identity = r["provenance"]["request_id"]
        bits = r["label"].split("/")
        if identity in active and len(bits)==3 and bits[0] in by_fold:
            matched[identity] = bits[2]
    def lookup(cases):
        return {label:matched.get(cases[label]["provenance"]["request_id"]) for label in SIGNS}
    def score(groups):
        model = fit(groups)
        paired = defaultdict(dict)
        for p,label,x,family in groups["test"]:
            paired[p][label] = (family,model.predict(x[None])[0] == label)
        return {"both_sides":intervals([(v["A"][0],v["A"][1] and v["B"][1]) for v in paired.values()]),
                "all_clips":intervals([(f,ok) for v in paired.values() for f,ok in v.values()])}
    qa = {fold:[(p,label,np.asarray(feature(complete[p][label])),family)
                for p,family in rows for label in SIGNS] for fold,rows in by_fold.items()}
    result = {"qa":score(qa)}
    audibility = []
    for p,fam in by_fold["test"]:
        c=complete[p]
        f={k:v["qa"]["audio_float32_sha256"] for k,v in c.items()}
        if f["A"]==f["repeatA"] and f["B"]==f["repeatB"]:
            audibility.append((fam,f["A"]!=f["B"]))
    result["wave_diff_when_repeats_bit_exact"] = intervals(audibility)
    print("assignments receipt scores",json.dumps(result),flush=True)

    # Match the original audio request before reusing temporal CLAP features.
    import torch
    signature = load(prior,"preparation.json")["signature"]
    by_clip = {}
    cache = defaultdict(list)
    for fold,rows in by_fold.items():
        for p,family in rows:
            mapping=lookup(complete[p])
            if any(case is None for case in mapping.values()) or len(set(mapping.values()))!=4:
                continue
            pack=torch.load(prior/"cache"/f"{p}.pt",map_location="cpu",weights_only=True)
            if pack["signature"] != signature:
                raise ValueError("CLAP cache signature mismatch")
            c={r["case"]:r["features"].numpy().astype(np.float32).mean(0) for r in pack["records"]}
            if not set(mapping.values()) <= c.keys():
                continue
            by_clip[p]=mapping
            cache[fold].extend((p,k,c[v],family) for k,v in mapping.items())
    print("assignments matching CLAP quartets",{f:len(rows)//4 for f,rows in cache.items()},flush=True)
    if all(cache.get(fold) for fold in by_fold):
        result["clap"] = score(cache)
        result["qa_same_clap_cases"] = score({fold:[r for r in rows if r[0] in by_clip] for fold,rows in qa.items()})
    prior_predictions={(r["id"],r["case"]):r for r in load(prior,"predictions.json")}
    def target(graph):
        return {int(edge[1]) for edge in graph}
    hits=defaultdict(list)
    for p,family in by_fold["test"]:
        if p not in by_clip:
            continue
        cases={k:prior_predictions.get((p,v)) for k,v in by_clip[p].items()}
        if not all(cases.values()):
            continue
        background=target(cases["off"]["truth"])
        for arm in ("retrieval","flat-198","flat-733","factored-198","factored-733"):
            correct=[(target(cases[k]["first_graphs"][arm])-background)==(target(cases[k]["truth"])-background)
                     for k in ("A","B")]
            hits[arm].append((family,all(correct)))
    result["prior_heads_exact_destination_changes"]={arm:intervals(items) for arm,items in hits.items()}
    return result


def shared():
    run=ROOT/"issue200-shared-source-retry"
    members=load(run,"membership.json")
    lookup={p:(fold,f) for fold,rows in members.items() for p,f in rows}
    accepted=defaultdict(dict)
    for row in receipts(run/"renders.jsonl"):
        parts=row["label"].split("/")
        if len(parts)==4:
            p,sep,direction,label=parts
            if p in lookup and lookup[p][0]=="train":
                accepted[p,sep][direction,label]=row
    groups=defaultdict(list)
    cohort=defaultdict(set)
    for (p,sep),cells in accepted.items():
        if len(cells)!=4:
            continue
        family=lookup[p][1]
        val=sha256(("early-source-score/"+family).encode()).digest()[0]
        fold="test" if val<46 else "validation" if val<85 else "train"
        cohort[fold].add((p,family))
        for (direction,label),row in cells.items():
            groups[fold].append((p,label,np.asarray(feature(row)),family,sep,direction))
    print("shared receipt cohort",{k:{"presets":len(v),"families":len({f for _,f in v})} for k,v in cohort.items()},flush=True)
    probes=fit(groups)
    score=defaultdict(list)
    pairs=defaultdict(dict)
    for p,label,x,family,sep,direction in groups["test"]:
        correct = probes.predict(x[None])[0] == label
        score[sep].append((family,correct))
        pairs[p,sep,direction][label]=(family,correct)
    dual=defaultdict(list)
    for (_,sep,_),v in pairs.items():
        dual[sep].append((v["0"][0],v["0"][1] and v["1"][1]))
    return {"qa":{sep:intervals(v) for sep,v in score.items()},
            "paired":{sep:intervals(v) for sep,v in dual.items()}}


def main():
    global SNAPSHOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="Read the checked-in receipt snapshot")
    args = parser.parse_args()
    SNAPSHOT = args.snapshot
    result={"shared_source":shared()}
    print("shared results",json.dumps(result),flush=True)
    result["assignments"]=assignments()
    args.output.write_text(json.dumps(result,indent=2) + "\n",encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
