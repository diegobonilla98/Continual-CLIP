import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.encode import CACHE, ROOT
from research.confirmation.evaluate import CLOUDS, FEATURES, cloud, cloud_base


def statistics(z, labels):
    first, second = z[~labels],z[labels]
    centers = np.stack((first.mean(axis=0),second.mean(axis=0)))
    within = ((first-centers[0])**2).sum(axis=1).mean() + ((second-centers[1])**2).sum(axis=1).mean()
    return .5*within, np.linalg.norm(centers[0]-centers[1])


def main():
    outcomes = json.loads((ROOT / "results.json").read_bytes())
    all_rows = json.loads((ROOT / "flower_test.json").read_bytes())
    rows = [r for r in all_rows if r["family"]!="single" and r["shots"]==4]
    with np.load(CACHE / "flowers_features.npz") as arrays:
        cats = arrays["categories"]
        vectors = {name:arrays[name] for name in FEATURES}
    noise = {name:cloud_base(len(cats),name) for name in CLOUDS}
    distances = []
    for row in rows:
        gallery = np.unique(row["query"])
        mask = cats[gallery] == row["group"][1]
        z = {name:f[gallery] for name,f in vectors.items()}
        for name,f in noise.items():
            z[name] = cloud(f[gallery],mask,outcomes["selection"]["geometry"][name]["signal"])
        distances.append(dict(block=row["block"],family=row["family"],repeat=row["repeat"],
                              measures={name:[float(v) for v in statistics(vectors,mask)] for name,vectors in z.items()}))
    averages = {name:np.mean([r["measures"][name] for r in distances],axis=0).tolist() for name in distances[0]["measures"]}
    grouped = [[r["rank"] for r in rows if r["block"]==b and r["rank"] is not None] for b in sorted({r["block"] for r in rows})]
    blocks = np.array([np.mean(values) for values in grouped])
    sample = np.random.default_rng(998).integers(len(blocks),size=(10000,len(blocks)))
    result = dict(mean_geometry=averages, columns=["within_squared_dispersion","between_centroid_distance"],
                  rank_mean=float(blocks.mean()),rank_block_interval=np.quantile(blocks[sample].mean(axis=1),[.025,.975]).tolist(),
                  records=distances)
    (ROOT / "geometry_results.json").write_text(json.dumps(result,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")
    print({k:v for k,v in result.items() if k!="records"})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
