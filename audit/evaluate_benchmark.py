import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


OUT = Path(__file__).resolve().parent
SHOTS = (1, 2, 5, 10, 16)
SEEDS = range(12)
MIX = (0., .1, .25, .5, .75, .9, 1.)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def average_precision(scores):
    count, size = scores.shape
    y = np.repeat(np.arange(count), size // count)
    ranks = np.argsort(-scores, axis=1, kind="stable")
    hits = y[ranks] == np.arange(count)[:,None]
    return ((hits.cumsum(1) / np.arange(1,size+1)) * hits).sum(1) / hits.sum(1)


def setup(data, fold, seed, shots):
    images = data["images"].reshape(48,32,-1)[fold]
    text = data["species_text"][fold]
    rng = np.random.default_rng(seed)
    indices = np.stack([rng.permutation(16)[:shots] for _ in images])
    support = images[np.arange(len(images))[:,None],indices]
    proto = unit(support.mean(1))
    gallery = images[:,16:].reshape(-1, images.shape[-1])
    return text, support, proto, gallery


def sparse_projection(proto, background, atoms):
    residual = proto-background
    reconstructed = np.zeros_like(proto)
    for _ in range(4):
        corr = residual @ atoms.T
        idx = corr.argmax(1)
        step = np.maximum(corr.max(1),0)[:,None] * atoms[idx]
        reconstructed += step
        residual -= step
    return reconstructed


def score_grid(text, support, proto, gallery):
    base = text @ gallery.T
    sims = support @ gallery.T
    scores = {f"mix_{w}":unit((1-w)*text+w*proto)@gallery.T for w in MIX}
    for beta in (1.,5.5,15.):
        cache = np.exp(beta*(sims-1)).sum(1)
        for alpha in (1.,5.,20.,50.):
            scores[f"cache_{beta}_{alpha}"] = 100*base + alpha*cache
    return scores


def intervals(a):
    rng = np.random.default_rng(9917)
    a = np.asarray(a)
    return [float(a.mean()), *np.quantile(rng.choice(a,(4000,len(a))).mean(1),[.025,.975]).tolist()]


def modifiers(data, proto, gal):
    anns = data["attributes"].reshape(48,32,-1)[12:,16:]
    delta = unit(data["attr_text"] - data["generic"])
    result = []
    for i in range(len(proto)):
        for j, direction in enumerate(delta):
            votes = anns[i,:,j]
            if (votes==1).sum()<2 or (votes==0).sum()<2:
                continue
            mask = votes>=0
            gallery = gal[i*16:(i+1)*16][mask]
            identity, attr = gallery@proto[i], gallery@direction
            y = votes[mask]
            result.append(dict(species=i,attr=j,n=len(y),positives=int(y.sum()),ap_identity=average_precision_score(y,identity),
                               ap_plus=average_precision_score(y,identity+.5*attr),ap_attr=average_precision_score(y,attr),
                               ap_wrong=average_precision_score(y,identity+.5*(gallery@delta[(j+1)%len(delta)]))))
    return result


def stream(data, seed):
    _, _, dev, dg = setup(data,slice(0,12),seed,5)
    calibration = (dg[6*16:] @ dev[:6].T).max(1)
    threshold = np.quantile(calibration,.95)
    _, _, proto, gal = setup(data,slice(12,None),seed,5)
    rng = np.random.default_rng(seed+144)
    order = rng.permutation(36)
    scores = gal.reshape(36,16,-1)[order] @ proto[order].T
    early = scores[:6]
    unknown = scores[30:]
    return [dict(bank_size=n,threshold=float(threshold),early_top1=float((early[:,:,:n].argmax(2)==np.arange(6)[:,None]).mean()),
                 unknown_accept=float((unknown[:,:,:n].max(2)>=threshold).mean()),
                 correct_and_accepted=float(((scores[:n,:,:n].argmax(2)==np.arange(n)[:,None]) & (scores[:n,:,:n].max(2)>=threshold)).mean()))
            for n in (6,12,24,30)]


def run(data):
    raw = data["images"]
    assert np.isfinite(raw).all() and np.max(abs(np.linalg.norm(raw,axis=1)-1))<1e-5
    bg = unit(raw.reshape(48,32,-1)[:12,:16].mean(axis=(0,1)))
    atoms = unit(data["attr_text"]-data["generic"])
    rng = np.random.default_rng(777)
    random_atoms = atoms[:,rng.permutation(atoms.shape[1])]*rng.choice([-1.,1.],atoms.shape[1]).astype("f")
    report = dict(seconds=float(data["image_seconds"]),device=str(data["device"]),torch=str(data["torch"]),transformers=str(data["transformers"]),shots={})
    for n in SHOTS:
        dev = {}
        for seed in SEEDS:
            for key,m in score_grid(*setup(data,slice(0,12),seed,n)).items():
                dev.setdefault(key,[]).append(average_precision(m).mean())
        choice = {family:max((k for k in dev if k.startswith(family)),key=lambda k:np.mean(dev[k])) for family in ["mix","cache"]}
        per_seed = []
        for seed in SEEDS:
            text,support,proto,gal = setup(data,slice(12,None),seed,n)
            grid = score_grid(text,support,proto,gal)
            contaminated = support.copy()
            contaminated[:,0] = np.roll(support[:,0],1,axis=0)
            matrices = dict(text=text@gal.T,centroid=proto@gal.T, nearest=(support@gal.T).max(1),
                            mix=grid[choice["mix"]],cache=grid[choice["cache"]], wrong=np.roll(proto,1,axis=0)@gal.T,
                            contaminated=unit(contaminated.mean(1))@gal.T,
                            semantic_atoms=sparse_projection(proto,bg,atoms)@gal.T,
                            rotated_atoms=sparse_projection(proto,bg,random_atoms)@gal.T)
            per_seed.append({k:average_precision(m).tolist() for k,m in matrices.items()})
        mean_by_class = {k:np.mean([s[k] for s in per_seed],axis=0) for k in per_seed[0]}
        report["shots"][n] = dict(dev_choices=choice,per_seed=per_seed,mean_ci={k:intervals(v) for k,v in mean_by_class.items()},
                                  mix_minus_centroid=intervals(mean_by_class["mix"]-mean_by_class["centroid"]),
                                  mix_minus_text=intervals(mean_by_class["mix"]-mean_by_class["text"]),
                                  semantic_minus_rotated=intervals(mean_by_class["semantic_atoms"]-mean_by_class["rotated_atoms"]))
    _,_,proto,gal = setup(data,slice(12,None),0,5)
    parents = raw.reshape(48,32,-1)[12:,:16].reshape(576,-1)
    keep = (parents@gal.T).max(0)<.98
    labels = np.repeat(np.arange(36),16)
    sensitivity = []
    for seed in SEEDS:
        text,support,proto_seed,gallery = setup(data,slice(12,None),seed,5)
        grid = score_grid(text,support,proto_seed,gallery[keep])
        cache_scores = grid[report["shots"][5]["dev_choices"]["cache"]]
        sensitivity.append([average_precision_score(labels[keep]==c, cache_scores[c]) for c in range(36)])
    report["exclude_near_duplicates_5shot"] = dict(excluded=int((~keep).sum()),cache_mAP=float(np.mean(sensitivity)))
    report["modifier_probe"] = modifiers(data,proto,gal)
    report["stream"] = [stream(data,seed) for seed in SEEDS]
    paired = data["scenes"].reshape(32,2,-1) @ data["binding_text"].T
    a = paired[:,0,0]>paired[:,1,0]
    b = paired[:,1,1]>paired[:,0,1]
    report["paired_shapes"] = dict(pairs=32,text_to_image_correct=int(a.sum()+b.sum()),both_texts=int((a&b).sum()),
                                    assignment_correct=int((paired[:,0,0]+paired[:,1,1]>paired[:,1,0]+paired[:,0,1]).sum()))
    return report


def main():
    manifest = json.loads((OUT/"cub_manifest.json").read_text())
    assert len(set(manifest["names"])) == 48
    for i,r in enumerate(manifest["records"]):
        assert r["name"]==manifest["names"][i//32] and r["train"]==(i%32<16) and r["fold"]==("dev" if i//32<12 else "test")
    for tag in ("clip","siglip"):
        with np.load(OUT/f"features_{tag}.npz") as file:
            data = dict(file)
        results = run(data)
        (OUT/f"benchmark_{tag}.json").write_text(json.dumps(results,allow_nan=False))
        print(tag,{n:round(v["mean_ci"]["mix"][0],3) for n,v in results["shots"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
