"""Matched component-binding and paired-edit objectives on Issue 198 features."""
from collections import defaultdict
from copy import copy, deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from issue193_corpus_data import midi
from issue193_corpus_prepare import load_features, read
from issue198_data import COMPONENTS, PAIRS, apply, read_preset
from issue198_fit import RouteHead, THRESHOLDS, align_graph, batch_data, decode, oscillator_set, selection_score, set_loss
from issue198_score import aggregate, audio_summary, metrics, subsets, transfer
from issue200_common import clap_features, matched_differences, membership, order, oscillators, save_outcomes
from issue200_interventions import whole_swap
from obruxo_training.audit import write_json
from obruxo_training.trainer import atomic_torch_save


def load_rows(args, folds, components):
    signature = read(args.prior / "preparation.json")["signature"]
    records = defaultdict(list)
    for fold, members in folds.items():
        for row in members:
            path = args.prior / "cache" / (row["id"]+".pt")
            if not path.is_file():
                raise FileNotFoundError(f"Missing #198 cache for {fold}/{row['id']}. Finish preparation first.")
            pack = load_features(path)
            if pack["signature"] != signature:
                raise ValueError(f"Incompatible cached preset {row['id']}")
            desc, swap = None, None
            if components and pack["records"]:
                doc = read_preset(args.corpus,row)
                desc = oscillators(doc["settings"])
                a,b = [i for i,active in enumerate(row["inventory"][:3]) if active]
                if whole_swap(doc,a,b) is not None:
                    swap = (a,b)
            for r in pack["records"]:
                records[fold].append({**r, "_target":r["graph"], "desc":desc, "swap":swap})
    if any(not records[fold] for fold in folds):
        raise ValueError("An enrolled split contains no accepted feature records")
    write_json(args.output/"coverage.json",{k:{"presets":len({r["id"] for r in v}),"examples":len(v),
               "families":len({r["family"] for r in v})} for k,v in records.items()})
    return records


def pairs(rows):
    indices = {(r["id"],r["case"]):i for i,r in enumerate(rows)}
    result = []
    for i,row in enumerate(rows):
        for a,b,kind in row["contrasts"]:
            j = indices.get((row["id"],b))
            if a == row["case"] and j is not None:
                result.append((i,j,kind))
    return result


def permute_graph(graph, swap):
    if swap is None:
        return graph
    a,b = swap
    def dest(d):
        i,c = PAIRS[d]
        return PAIRS.index(({a:b,b:a}.get(i,i),c))
    return [(s,dest(d),v) for s,d,v in graph]


class BindingHead(RouteHead):
    """Each description and all outgoing destination scores share one oscillator index."""
    def __init__(self, shape, factored, width):
        super().__init__(shape,factored)
        self.describe = nn.Linear(96,3*width)
        self.describe_key = nn.Linear(width,96)
        self.pointer = nn.Linear(96,96)
        self.width = width

    def forward(self, x, mask, desc=None, arm="baseline"):
        if arm in ("baseline","paired"):
            return super().forward(x,mask), None
        memory = self.encode(self.audio(x[..., :-12]) + self.stereo(x[..., -12:]) + self.pos)
        predicted = self.describe(memory.mean(1)).reshape(-1,3,self.width)
        keys = self.describe_key(desc if arm=="known" else predicted)
        tokens = self.norm(self.decode(self.queries.unsqueeze(0).expand(len(x),-1,-1),memory))
        common, logits = self.route(tokens), self.destination(tokens)
        if self.factored:
            logits = logits[...,self.component_ids] + logits[...,len(COMPONENTS)+self.control_ids]
        pointers = self.pointer(tokens) @ keys.transpose(1,2) / 96**.5
        pointers = F.pad(pointers,(0,2))
        return (common[...,0],common[...,1:-1],logits+pointers[...,self.component_ids],common[...,-1].tanh()), predicted


def bind(row, prediction):
    """Choose one mapping from descriptions alone; apply it to the entire route bundle."""
    target, swap = row["desc"], row["swap"]
    if swap is None:
        return target, None
    a,b = swap
    different = target.copy()
    different[[a,b]] = target[[b,a]]
    if np.square(prediction-different).sum() < np.square(prediction-target).sum():
        return different, swap
    return target,None


def pair_loss(output, rows):
    p,s,d,_ = output
    expected = torch.einsum("bq,bqs,bqd->bsd", p.sigmoid(),s.softmax(-1),d.softmax(-1))
    labels = torch.zeros_like(expected)
    for i,row in enumerate(rows):
        for source,dest,_ in row["_target"]:
            labels[i,source,dest] = 1
    target = labels[1::2]-labels[::2]
    residual = (expected[1::2]-expected[::2]-target).square()
    changed = target != 0
    # Give the single intended change equal weight to the many preserved endpoints.
    kept = residual[~changed].mean()
    return kept + (residual[changed].mean() if changed.any() else 0.)


def batch(model, rows, ids, arm, device):
    selected,x,mask = batch_data(rows,ids,device)
    desc = torch.as_tensor(np.stack([r["desc"] for r in selected]),device=device) if arm=="known" else None
    logits,pred = model(x,mask,desc,arm)
    return selected,logits,pred


@torch.no_grad()
def predict(model,rows,arm,device):
    model.eval()
    outputs, extras = [],[]
    for start in range(0,len(rows),64):
        selected,(p,s,d,v),pred = batch(model,rows,range(start,min(start+64,len(rows))),arm,device)
        for i,row in enumerate(selected):
            dest = d[i].argmax(-1).cpu().numpy()
            info = {}
            if arm == "joint":
                estimates = pred[i].cpu().numpy()
                assigned,swap = bind(row,estimates)
                info = {"descriptions":estimates.tolist(), "description_mae":float(abs(assigned-estimates).mean()),
                        "scoring_swap":swap}
                dest = np.asarray([edge[1] for edge in permute_graph([(0,int(k),0.) for k in dest],swap)])
            outputs.append((p[i].sigmoid().cpu().numpy(),s[i].argmax(-1).cpu().numpy(),dest,v[i].cpu().numpy()))
            extras.append(info)
    return outputs,extras


def train(args,records,arms,factored,progress):
    rows,dev = records["train"],records["validation"]
    contrasts = pairs(rows)
    if "paired" in arms and not contrasts:
        raise ValueError("No complete training edit pairs")
    states = {}
    for seed in (args.seed,args.seed+1):
        for arm in arms:
            torch.manual_seed(seed)
            model = BindingHead(rows[0]["features"].shape,factored,21).to(args.device)
            states[arm,seed] = {"model":model,"optimizer":torch.optim.AdamW(model.parameters(),lr=4e-4),
                                "best":-1., "stale":0}
    history = []
    progress.set("Fit matched arms and select validation checkpoints",len(states)*args.rounds,3)
    for epoch in range(args.rounds):
        active = {s for s in (args.seed,args.seed+1) if any(states[a,s]["stale"]<args.patience for a in arms)}
        if not active:
            break
        for (arm,seed),st in states.items():
            if seed not in active:
                continue
            if (args.output/"stop.request").exists():
                raise InterruptedError("Stop requested")
            rng = np.random.default_rng(seed+epoch*10007)
            torch.manual_seed(seed+epoch*10007)
            model,opt = st["model"],st["optimizer"]
            model.train()
            total_loss = 0.
            for _ in range(args.updates):
                if "paired" in arms:
                    ids = [i for k in rng.integers(len(contrasts),size=16) for i in contrasts[k][:2]]
                    ids.extend(rng.integers(len(rows),size=16))
                else:
                    ids = rng.integers(len(rows),size=48)
                selected,output,desc = batch(model,rows,ids,arm,args.device)
                extra = 0.
                if arm=="joint":
                    targets = [bind(r,p) for r,p in zip(selected,desc.detach().cpu().numpy(),strict=True)]
                    extra = F.mse_loss(desc,torch.as_tensor(np.stack([d for d,_ in targets]),device=args.device))
                    selected = [{**r,"_target":permute_graph(r["graph"],sw)} for r,(_,sw) in zip(selected,targets,strict=True)]
                loss = set_loss(output,selected) + extra
                if arm == "paired":
                    loss = loss + pair_loss(tuple(v[:32] for v in output),selected[:32])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                total_loss += float(loss.detach())
            output,_ = predict(model,dev,arm,args.device)
            val,threshold = max((selection_score(dev,output,t),t) for t in THRESHOLDS)
            st["stale"] += 1
            if val>st["best"]:
                st.update(best=val,threshold=threshold,weights=deepcopy(model.state_dict()),stale=0)
                atomic_torch_save(args.output/f"{arm}-{seed}.pt",{"model":st["weights"],"threshold":threshold,"round":epoch+1})
            history.append({"arm":arm,"seed":seed,"round":epoch+1,"train_loss":total_loss/args.updates,"validation":val})
            write_json(args.output/"curves.json",history)
            progress.update(len(history),log=True,message=f"{arm}/{seed} validation {val:.3f}")
    return states


def endpoints(g):
    return {(s,d) for s,d,_ in g}


def repeat_clips(args, rows, render, encode):
    """Draw a held-out native repeat panel independent of model predictions."""
    selected = sorted((r for r in rows if r["case"] == "native"),
                      key=lambda r: order("repeat/" + r["id"]))[:args.repeat_presets]
    jobs = [(f"repeat/{r['id']}", read_preset(args.corpus,r), midi(r["id"],r["style"])) for r in selected]
    waves = render(jobs) if jobs else []
    return selected, [{**r, "features":encode(wave)} for r,wave in zip(selected,waves,strict=True) if wave is not None]


def common_pair(i, j, pred, extra, rows):
    """Keep the same oscillator label mapping before and after an edit."""
    if "scoring_swap" not in extra[i]:
        return pred[i], pred[j]
    desc = np.mean([extra[k]["descriptions"] for k in (i, j)], axis=0)
    _, mapping = bind(rows[i], desc)
    # Each relabeling is a transposition, so its inverse is itself.
    return tuple(permute_graph(permute_graph(pred[k], extra[k]["scoring_swap"]), mapping) for k in (i,j))


def run(args,render,progress):
    components = args.experiment == "components"
    folds = membership(args,lambda r: not components or sum(r["inventory"][:3])==2)
    records = load_rows(args,folds,components)
    arms = ("baseline","known","joint") if components else ("baseline","paired")
    # Only prior validation metrics select the architecture. All arms are freshly fitted.
    curves = read(args.prior / "curves.json")
    scores = {name:np.mean([max(r["validation_score"] for r in curves if r["arm"]==name and r["seed"]==s)
                           for s in (198,733)]) for name in ("flat","factored")}
    factored = scores["factored"]>scores["flat"]
    write_json(args.output/"architecture.json",{"validation_scores":scores,"factored":bool(factored)})
    states = train(args,records,arms,factored,progress)
    details, comparison, edits = [], {}, []
    encode = clap_features(args) if not components and args.repeat_presets else None
    for fold in ("test","confirmation"):
        rows = records[fold]
        graphs, extras = {}, {}
        requested, repeats = repeat_clips(args, rows, render, encode) if encode else ([], [])
        for (arm,seed),st in states.items():
            st["model"].load_state_dict(st["weights"])
            output, extras[arm,seed] = predict(st["model"],rows,arm,args.device)
            graphs[arm,seed] = [decode(o,st["threshold"]) for o in output]
        directory = args.output/fold
        directory.mkdir()
        sub = copy(args)
        sub.output = directory
        named = {f"{a}-{s}":g for (a,s),g in graphs.items()}
        transferred, labels = transfer(sub,rows,named,render,progress)
        comparison[fold] = {"audio":audio_summary(rows,transferred,labels,subsets(rows)),"graph":{},
                            "repeat_panel":{"requested":len(requested), "accepted":len(repeats)}}
        index = {(row["id"],row["case"]):i for i,row in enumerate(rows)}
        for (arm,seed),pred in graphs.items():
            items = [metrics(g,r["graph"],r["equivalence"]) for g,r in zip(pred,rows,strict=True)]
            native_groups = {k:aggregate([items[i] for i in idx]) for k,idx in subsets(rows).items()}
            comparison[fold]["graph"][f"{arm}-{seed}"] = native_groups
            for i,(g,r) in enumerate(zip(pred,rows,strict=True)):
                details.append({"fold":fold,"family":r["family"],"id":r["id"],"case":r["case"],"arm":arm,"seed":seed,
                                "truth":r["graph"],"graph":g,"metrics":items[i],**extras[arm,seed][i]})
            for i,j,kind in pairs(rows):
                a,b = (endpoints(rows[k]["graph"]) for k in (i,j))
                first,second = common_pair(i,j,pred,extras[arm,seed],rows)
                p,q = endpoints(first),endpoints(second)
                edits.append({"id":rows[i]["id"],"family":rows[i]["family"],"fold":fold,"kind":kind,"arm":arm,
                              "left_case":rows[i]["case"],"right_case":rows[j]["case"],
                              "seed":seed,"delta_exact":(a-b,b-a)==(p-q,q-p),"edited_and_preserved":a==p and b==q,
                              "oscillator_pair_correct":oscillator_set(first)==oscillator_set(rows[i]["graph"])
                              and oscillator_set(second)==oscillator_set(rows[j]["graph"])})
            if repeats:
                st = states[arm,seed]
                st["model"].load_state_dict(st["weights"])
                output,_ = predict(st["model"],repeats,arm,args.device)
                for row,logits in zip(repeats,output,strict=True):
                    before = pred[index[row["id"],"native"]]
                    after = align_graph(decode(logits,st["threshold"]),before,row["equivalence"])
                    edits.append({"id":row["id"],"family":row["family"],"fold":fold,"kind":"repeat",
                                  "left_case":"native","right_case":"repeat",
                                  "arm":arm,"seed":seed,"spurious_edit":endpoints(before)!=endpoints(after)})
    write_json(args.output/"first-graphs.json",details)
    write_json(args.output/"graph-and-audio.json",comparison)
    save_outcomes(args.output,edits,("delta_exact","edited_and_preserved","oscillator_pair_correct","spurious_edit"),
                  ("fold","arm","seed","kind"))
    comparisons = {}
    keys = ("id","seed","left_case","right_case")
    for fold in ("test","confirmation"):
        for kind in ("add","remove","move","repeat"):
            for seed in (args.seed,args.seed+1):
                group = [r for r in edits if (r["fold"],r["kind"],r["seed"]) == (fold,kind,seed)]
                outcome = "spurious_edit" if kind == "repeat" else "edited_and_preserved"
                comparisons[f"{fold}/{kind}/{seed}"] = {
                    arm:matched_differences(group,outcome,arm,"baseline",keys) for arm in arms if arm != "baseline"}
    write_json(args.output/"paired-differences.json",comparisons)
