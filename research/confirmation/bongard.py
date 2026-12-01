import io
import json
import time

import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from research.confirmation.banks import fit, fitted
from research.confirmation.bongard_sources import IMAGES, REVISION, puzzles
from research.confirmation.encode import CACHE, ROOT, digest, encode
from research.final_study.features import unit


SELECTORS = ("siglip", "clip", "dino", "hand")
REGULARIZATION = (.03, .15, 1.)


def available_tasks(availability):
    test_hash = {im["pixel_sha256"] for items in availability["test"].values() for im in items if "sha256" in im}
    output = {}
    for split in ("val", "test"):
        episodes = []
        for episode in puzzles(split):
            uid = episode["uid"]
            images = availability[split][uid]
            layout = [file.split("/")[-1].split("__")[:2] for file in episode["imageFiles"]]
            assert layout == [[sign, str(i)] for sign in ("pos","neg") for i in range(7)]
            if any("sha256" not in images[i] for i in (6,13)):
                continue
            query = [images[i] for i in (6,13)]
            if query[0]["pixel_sha256"] == query[1]["pixel_sha256"]:
                continue
            used = {im["pixel_sha256"] for im in query}
            if split == "val":
                if used & test_hash:
                    continue
                used.update(test_hash)
            subsets = []
            for side in (images[:6], images[7:13]):
                chosen = []
                for item in side:
                    h = item.get("pixel_sha256")
                    if h is None or h in used:
                        continue
                    chosen.append(item["key"])
                    used.add(h)
                subsets.append(chosen)
            count = min(map(len,subsets))
            if count >= 3:
                episodes.append(dict(id=uid, positive=subsets[0][:count],negative=subsets[1][:count],
                                     query=[im["key"] for im in query],count=count))
        output[split] = episodes
    return output


def views(content):
    with Image.open(io.BytesIO(content)) as file:
        rgb = ImageOps.exif_transpose(file).convert("RGB")
    rgb.thumbnail((300, 300), Image.Resampling.LANCZOS)
    w, h = rgb.size
    cw, ch = (2*w+2)//3, (2*h+2)//3
    return [rgb, *(rgb.crop((x,y,x+cw,y+ch)) for x,y in ((0,0),(w-cw,0),(0,h-ch),(w-cw,h-ch)))]


def descriptors(tasks):
    keys = sorted({key for split in tasks.values() for task in split
                   for key in task["positive"]+task["negative"]+task["query"]})
    path = CACHE / "bongard_features.npz"
    if path.exists():
        with np.load(path) as cache:
            if keys == cache["keys"].tolist():
                return {name:cache[name] for name in SELECTORS}, keys, None
    start = time.perf_counter()
    images = [view for key in keys for view in views((IMAGES / key).read_bytes())]
    decode = time.perf_counter()-start
    start = time.perf_counter()
    features = {key:v.reshape(len(keys),5,-1) for key,v in encode(images).items()}
    encoding = time.perf_counter()-start
    np.savez_compressed(path, keys=keys, **features)
    return features, keys, dict(images=len(keys), computed_views=5*len(keys), decode_seconds=decode,
                               encoding_seconds=encoding, descriptors_sha256=digest(path))


def bank(v):
    whole, crops = v[:,0], v[:,1:]
    pooled = unit(crops.mean(axis=1))
    all_crop = np.einsum("icd,jcd->cij",crops,crops)
    cosine = whole @ whole.T
    rbf = lambda z: np.exp(5*(z-1))
    full = rbf(cosine)
    local = rbf(pooled @ pooled.T)
    return np.stack((full,rbf(all_crop).mean(axis=0),local,full*local)), cosine


def model(task, lookup, features, count):
    y = np.r_[np.ones(count),-np.ones(count)]
    n = len(y)
    paths = task["positive"][:count]+task["negative"][:count]+task["query"]
    indexes = [lookup[k] for k in paths]
    weights = {}
    for name in SELECTORS:
        k, cosine = bank(features[name][indexes])
        w, readers = fitted(k,y)
        weights[name] = w
        if name == "siglip":
            primary, predictions, global_cosine = k, readers, cosine
    scores = {name:w @ predictions for name,w in weights.items()}
    global_k = primary[0]
    scores.update(exemplar=global_k[n:,:n] @ y/count, centroid=global_cosine[n:,:n] @ y/count,
                  uniform=predictions.mean(axis=0), ridge=predictions[0])
    combined = primary.mean(axis=0)
    for penalty in REGULARIZATION:
        scores[f"combined_{penalty}"] = combined[n:,:n] @ fit(combined[:n,:n],y,penalty)
    return scores, weights, predictions


def score(value):
    return float((1 + np.sign(value)*np.array([1,-1])).mean()/2)


def mean(rows, name):
    return float(np.mean([r["scores"][name] for r in rows]))


def report(rows, baseline):
    if not rows:
        return None
    names = rows[0]["scores"]
    values = np.asarray([r["scores"]["siglip"]-r["scores"][baseline] for r in rows])
    sample = np.random.default_rng(97762).integers(len(rows),size=(10000,len(rows)))
    interval = np.quantile(values[sample].mean(axis=1), [.025,.975]).tolist()
    return dict(puzzles=len(rows), means={name:mean(rows,name) for name in names}, paired_gain=float(values.mean()),
                interval=interval, supports={str(n):sum(r["count"]==n for r in rows) for n in range(3,7)})


def main():
    source = ROOT / "bongard_availability.json"
    availability = json.loads(source.read_bytes())
    tasks = available_tasks(availability)
    if not tasks["val"] or not tasks["test"]:
        raise ValueError(f"No source-disjoint evaluation tasks: {list(map(len,tasks.values()))}")
    features, keys, timing = descriptors(tasks)
    lookup = {name:i for i,name in enumerate(keys)}
    outcomes = {}
    for budget in ("available", "three"):
        predictions = {}
        for split in ("val","test"):
            predictions[split] = []
            for task in tasks[split]:
                count = task["count"] if budget == "available" else 3
                predictions[split].append((task, model(task,lookup,features,count)))
        val = predictions["val"]
        prepared = {}
        for split in ("val","test"):
            records = []
            for task,(scores,_,readers) in predictions[split]:
                donor = [entry[1][1]["siglip"] for entry in val if entry[0]["id"]!=task["id"]]
                scores["fixed"] = np.mean(donor,axis=0) @ readers
                records.append(dict(id=task["id"],count=task["count"], scores={k:score(v) for k,v in scores.items()}))
            prepared[split] = records
        methods = [n for n in prepared["val"][0]["scores"] if n not in SELECTORS]
        baseline = max(methods,key=lambda k:mean(prepared["val"],k))
        outcomes[budget] = dict(baseline=baseline, validation=report(prepared["val"],baseline),
                                test=report(prepared["test"],baseline), trials=prepared,
                                full_support_test=report([r for r in prepared["test"] if r["count"]==6],baseline))
    output = dict(revision=REVISION, availability_sha256=digest(source),
                  published_puzzles={k:len(v) for k,v in availability.items()}, retrieved_puzzles={k:len(v) for k,v in tasks.items()},
                  timing=timing, tasks=tasks, outcomes=outcomes)
    (ROOT / "bongard_results.json").write_text(json.dumps(output,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")
    print({k:dict(baseline=v["baseline"],test=v["test"],full=v["full_support_test"])
           for k,v in outcomes.items()})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
