import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from encoder_utils import CLIP, SIGLIP, embedding_space
from retrieval import score_catalog, top_indices, unit


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/"audit"
OUTPUT = Path(__file__).resolve().parent/"cub_shared_scoring.json"
SHOTS = (1, 2, 5, 10, 16)
SEEDS = range(12)
GRID = {"blend": [(w, 5.5) for w in (0., .1, .25, .5, 1., 2.)],
        "kernel": [(w, beta) for w in (0., .25, .5, 1., 2., 4.) for beta in (1., 5.5, 15.)]}


def select_episode(images, names, labels, n, seed):
    rng = np.random.default_rng(seed)
    rows = [rng.permutation(16)[:n] for _ in names]
    return [(label, images[i,indices]) for i,(label,indices) in enumerate(zip(labels, rows))]


def ap_by_class(gallery, query_vectors, targets, episode, method, weight=0., beta=5.5):
    return np.array([average_precision_score(targets==label,score_catalog(gallery,query,(support,),method,weight,beta))
                     for query,(label,support) in zip(query_vectors,episode)])


def cluster_interval(difference):
    rng = np.random.default_rng(9891)
    draws = rng.choice(difference, (5000,len(difference)), replace=True)
    return [float(difference.mean()), *np.quantile(draws.mean(axis=1), [.025,.975]).tolist()]


def performance(data, grouping, n):
    validation, test = grouping
    images = data["images"].reshape(48,32,-1)
    queries = data["species_text"]
    results = {}
    for split in (validation,test):
        indices,gallery,targets = split
        episodes = [select_episode(images[indices,:16],queries[indices],indices,n,seed) for seed in SEEDS]
        if split is validation:
            selected = {}
            for method,points in GRID.items():
                selected[method] = max(points,key=lambda hp:np.mean([ap_by_class(gallery,queries[indices],targets,e,method,*hp)
                                                                     for e in episodes]))
            results["selected_on_development"] = selected
        else:
            methods = {"base":(0.,5.5),"centroid":(1.,5.5),**selected}
            values = {method:np.stack([ap_by_class(gallery,queries[indices],targets,e,method,*hp) for e in episodes])
                      for method,hp in methods.items()}
            results["mAP"] = {method:float(method_values.mean()) for method,method_values in values.items()}
            results["delta_vs_base"] = {method:cluster_interval((v-values["base"]).mean(0)) for method,v in values.items() if method!="base"}
            results["per_seed_and_species"] = {method:v.tolist() for method,v in values.items()}
    return results


def grouping(data, blocked):
    images = data["images"].reshape(48,32,-1)
    groups = []
    for selected in (np.arange(12),np.arange(12,48)):
        gallery = images[selected,16:].reshape(len(selected)*16,-1)
        targets = np.repeat(selected,16)
        eligible = ~blocked[selected].reshape(-1)
        groups.append((selected,gallery[eligible],targets[eligible]))
    return groups


def near_neighbors(data):
    images = data["images"].reshape(48,32,-1)
    supports = images[:,:16].reshape(768,-1)
    gallery = images[:,16:].reshape(768,-1)
    return ((supports @ gallery.T).max(0)>=.98).reshape(48,16)


def profile(vectors, query):
    rng = np.random.default_rng(213)
    support = unit(rng.standard_normal((5,vectors.shape[1]), dtype=np.float32))
    dataset = np.tile(vectors, (max(1,100000//len(vectors)+1),1))[:100000]
    results = {}
    for method in ("base","blend","kernel"):
        start = time.perf_counter()
        for _ in range(3):
            top_indices(score_catalog(dataset,query,(support,),method,.25),100)
        results[method] = (time.perf_counter()-start)*1000/3
    return results


def main():
    source = AUDIT/"cub_manifest.json"
    manifest = json.loads(source.read_text())
    hashes = [r["sha256"] for r in manifest["records"]]
    assert len(set(hashes)) == len(hashes) == 1536
    features = {}
    for tag in ("clip","siglip"):
        with np.load(AUDIT/f"features_{tag}.npz") as data:
            features[tag] = dict(data)
    blocked = np.logical_or.reduce([near_neighbors(data) for data in features.values()])
    output = {"manifest_sha256":hashlib.sha256(source.read_bytes()).hexdigest(), "development_species":manifest["names"][:12],
              "test_species":manifest["names"][12:], "removed_cross_split_near_neighbor_rows":int(blocked.sum()),
              "protocol":"fixed gallery, original CUB splits, shared scorer, independent development species"}
    for tag,name in (("clip",CLIP),("siglip",SIGLIP)):
        data = features[tag]
        parts = grouping(data,blocked)
        output[tag] = dict(embedding_space=embedding_space(name), gallery_size=len(parts[1][1]), shots={},
                           running_time_synthetic_100k_ms=profile(parts[1][1],data["species_text"][12]))
        for n in SHOTS:
            result = performance(data,parts,n)
            output[tag]["shots"][n] = result
            print(tag,n,result["mAP"], flush=True)
    OUTPUT.write_text(json.dumps(output,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
