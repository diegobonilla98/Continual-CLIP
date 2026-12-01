import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.encode import CACHE, ROOT
from research.confirmation.evaluate import compare, metrics
from research.confirmation.tasks import CELLS, ORACLE
from research.final_study.experiment import softmax


def assignments(z, n):
    train = z[:n].reshape(-1,z.shape[-1])
    center = train.mean(axis=0)
    centered = train-center
    leading = np.linalg.eigh(centered @ centered.T)[1][:,-1]
    direction = centered.T @ leading
    direction /= max(np.linalg.norm(direction),1e-8)
    projection = (z-center) @ direction
    spread = max(np.median(abs(projection[:n])),1e-5)
    probability = 1/(1+np.exp(-np.clip(3*projection/spread,-40,40)))
    return np.where(CELLS[None,:,:],probability[:,None,:],1-probability[:,None,:]).prod(axis=2)


def visual_rule(z, labels):
    membership = assignments(z, len(labels))
    grammar = np.unique(np.concatenate((ORACLE, ORACLE[:,::-1])), axis=0)
    predictions = membership @ grammar.T
    support = np.where(labels[:,None]==1,predictions[:len(labels)],1-predictions[:len(labels)])
    weights = softmax(np.log(.05+.9*support).sum(axis=0))
    return 2*predictions[len(labels):]@weights-1


def oracle_rule(cells, labels, pedagogical):
    targets = labels==1
    consistent = ORACLE[(ORACLE[:, cells]==targets).all(axis=1)]
    if not pedagogical:
        return consistent.mean(axis=0)
    n_pos = consistent.sum(axis=1)
    n_neg = 8-n_pos
    unseen_pos = n_pos-len(np.unique(cells[targets]))
    unseen_neg = n_neg-len(np.unique(cells[~targets]))
    possible = (unseen_pos>0) & (unseen_neg>0)
    assert possible.any()
    pos, neg = n_pos[possible],n_neg[possible]
    probability = (unseen_pos[possible]/pos)*(unseen_neg[possible]/neg)
    probability /= (pos-1.)**targets.sum() * (neg-1.)**(~targets).sum()
    return probability @ consistent[possible]/probability.sum()


def main():
    rows = json.loads((ROOT / "flower_test.json").read_bytes())
    with np.load(CACHE / "flowers_features.npz") as arrays:
        vectors = {key:arrays[key] for key in ("siglip","hand")}
    follow = []
    for row in rows:
        y = np.asarray(row["signs"])
        task = {**row,"rule":np.asarray(row["rule"])}
        idx = np.array(row["support"]+row["query"])
        names = {name+"_grammar":visual_rule(v[idx],y) for name,v in vectors.items()}
        for name, condition in (("oracle_uniform",False),("oracle_teacher",True)):
            score = 2*oracle_rule(np.array(row["cells"]),y, condition)-1
            names[name] = np.tile(score,len(row["query"])//8)
        out = {k:metrics(pred,task) for k,pred in names.items()}
        follow.append(dict(block=row["block"],family=row["family"],repeat=row["repeat"],shots=row["shots"],
                           scores={**out,**{m:row["scores"][m] for m in ("siglip","interaction_0.03")}},
                           omitted=row["omitted"],identified=row["identified"]))
    primary = [r for r in follow if r["family"]!="single" and r["shots"]==4]
    summary = {}
    for family in ("relational",*sorted({r["family"] for r in primary})):
        selected = [r for r in primary if family in ("relational",r["family"])]
        summary[family] = {m:dict(withheld=float(np.mean([r["scores"][m]["withheld"] for r in selected])),
                              balanced=float(np.mean([r["scores"][m]["balanced"] for r in selected])),
                              contrast=compare(selected,m,"interaction_0.03"),
                              by_identifiability={str(flag):float(np.mean([
                                  r["scores"][m]["cells"][c] for r in selected
                                  for c,i in zip(r["omitted"],r["identified"]) if i==flag]))
                                 if any(flag in r["identified"] for r in selected) else None for flag in (True,False)})
                       for m in selected[0]["scores"]}
    output = dict(summary=summary,trials=follow)
    (ROOT / "grammar_results.json").write_text(json.dumps(output,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")
    for group, methods in summary.items():
        print(group, {k:round(v["withheld"],3) for k,v in methods.items()},flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
