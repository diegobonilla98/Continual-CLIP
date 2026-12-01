import json
from hashlib import sha256
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.bongard import SELECTORS, model, report, score, views
from research.confirmation.bongard_sources import image_record
from research.confirmation.encode import CACHE, ROOT, digest, encode


ARCHIVE = CACHE / "bongard_rwr.zip"
REVISION = "0856fa07a193d7dae6bc3b4edda79c36d8efb000"


def read_source(blocked):
    images, source, groups = {}, {}, {}
    with ZipFile(ARCHIVE) as archive:
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if path.suffix not in (".jpeg", ".jpg", ".png") or path.parent.name not in ("left","right"):
                continue
            assert path.parts[0].endswith(REVISION)
            data = archive.read(name)
            record = image_record(data)
            assert "sha256" in record
            key = sha256(name.encode()).hexdigest()
            source[key] = dict(path=name, **record)
            images[key] = data
            puzzle = groups.setdefault(path.parent.parent.name, {})
            puzzle.setdefault(path.parent.name, {})[int(path.stem)] = key
    rows = []
    for puzzle, group in sorted(groups.items(),key=lambda x:int(x[0])):
        assert set(group)=={"left","right"} and all(set(subset)==set(range(7)) for subset in group.values())
        for fold in range(7):
            query = [group[side][fold] for side in ("left","right")]
            query_hash = {source[key]["pixel_sha256"] for key in query}
            if query_hash & blocked or len(query_hash)!=2:
                continue
            used = query_hash | blocked
            support = []
            for side in ("left","right"):
                keys = []
                for i,key in group[side].items():
                    content = source[key]["pixel_sha256"]
                    if i==fold or content in used:
                        continue
                    keys.append(key)
                    used.add(content)
                support.append(keys)
            n = min(map(len,support))
            if n>=3:
                rows.append(dict(id=puzzle,fold=fold,positive=support[0][:n],negative=support[1][:n],query=query,count=n))
    return groups,rows,images,source


def load_prior_and_baseline():
    selection = json.loads((ROOT / "bongard_results.json").read_bytes())
    with np.load(CACHE / "bongard_features.npz") as arrays:
        keys = arrays["keys"].tolist()
        features = {tag:arrays[tag] for tag in SELECTORS}
    lookup = {name:i for i,name in enumerate(keys)}
    dev = selection["tasks"]["val"]
    return selection["outcomes"]["available"]["baseline"], np.mean([
        model(task,lookup,features,task["count"])[1]["siglip"] for task in dev],axis=0)


def main():
    baseline, weights = load_prior_and_baseline()
    availability = json.loads((ROOT / "bongard_availability.json").read_bytes())
    blocked = {item["pixel_sha256"] for task in availability["val"].values() for item in task if "sha256" in item}
    groups,tasks,images,source = read_source(blocked)
    cache_file = CACHE / "rwr_features.npz"
    keys = sorted(images)
    if cache_file.exists():
        with np.load(cache_file) as cache:
            assert cache["keys"].tolist() == keys
            vectors = {k:cache[k] for k in SELECTORS}
    else:
        views_all = [v for k in keys for v in views(images[k])]
        vectors = {k:v.reshape(len(keys),5,-1) for k,v in encode(views_all).items()}
        np.savez_compressed(cache_file,keys=keys,**vectors)
    lookup = {k:i for i,k in enumerate(keys)}
    rows = []
    for task in tasks:
        scores, _, reads = model(task,lookup,vectors,task["count"])
        scores["fixed"] = weights @ reads
        rows.append(dict(**task,scores={k:score(v) for k,v in scores.items()}))
    grouped = {k:[row for row in rows if row["id"]==k] for k in groups}
    means = [dict(id=k,count=min(r["count"] for r in values),
                  scores={m:float(np.mean([r["scores"][m] for r in values])) for m in values[0]["scores"]})
             for k,values in grouped.items() if values]
    summary = report(means,baseline)
    output = dict(revision=REVISION,archive_sha256=digest(ARCHIVE),source=source,
                  original_puzzles=len(groups),observed_folds=len(rows),baseline=baseline,summary=summary,
                  folds=rows,puzzle_means=means)
    (ROOT / "rwr_results.json").write_text(json.dumps(output,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")
    print(summary,flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
