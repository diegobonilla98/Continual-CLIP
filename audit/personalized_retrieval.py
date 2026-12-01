import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image
from threadpoolctl import threadpool_limits
from transformers import AutoConfig, AutoModel, AutoProcessor

from audit.encode_benchmark import BATCH, HUB, MODELS, features
from audit.evaluate_benchmark import OUT, unit


CACHE = Path("D:/hf/conconchi_audit")
FILES = {
    "images.zip": (21067, "e09990bcce6025fb79aefcdefde2c812"),
    "train.json": (21076, "29c609d79196782e1cfbf3c71ea3abf0"),
    "val.json": (21075, "df3388962dac348ef9f6696e0e25a76d"),
    "test_unseen.json": (21074, "e1c2b278f3e78f4445e974ed04d9e112"),
}
WEIGHTS = (0., .1, .25, .5, 1., 2.)


def obtain():
    CACHE.mkdir(exist_ok=True, parents=True)
    for name,(file_id,md5) in FILES.items():
        dest = CACHE/name
        if not dest.exists():
            temp = dest.with_suffix(".part")
            with requests.get(f"https://dataverse.iit.it/api/access/datafile/{file_id}", stream=True,timeout=(15,90)) as r, temp.open("wb") as out:
                r.raise_for_status()
                for chunk in r.iter_content(1024*1024):
                    out.write(chunk)
            temp.replace(dest)
        with dest.open("rb") as handle:
            assert hashlib.file_digest(handle,"md5").hexdigest()==md5


def rows(name):
    data = json.loads((CACHE/f"{name}.json").read_text())["data"]
    return [dict(id=k,**{f:col[k] for f,col in data.items()}) for k in data["LABEL"]]


def phrases(row, vocab):
    out = row["LABEL"]
    for c in row["CONCEPTS"]:
        out = out.replace("*",vocab[str(c)],1)
    return out


def metrics(scores, positives):
    order = np.argsort(-scores,kind="stable")
    ranks = np.flatnonzero(np.isin(order,positives))+1
    return [float((np.arange(1,len(ranks)+1)/ranks).mean()),float(1/ranks[0]),float((ranks<=10).mean())]


def evaluate(rows_in_split, features_by_name, descriptions, proto, residuals, text_by_phrase, blocked, weight=None):
    pool = sorted({p for r in rows_in_split for p in r["GTS"]} - blocked)
    pool_index = {p:i for i,p in enumerate(pool)}
    gallery = np.stack([features_by_name[p] for p in pool])
    queries = [r for r in rows_in_split if r["KIND"]!="negative"]
    result = []
    for r in queries:
        ids = np.array(r["CONCEPTS"])
        truth = [pool_index[p] for p in set(r["GTS"] + r["ADDITIONAL GTS"]) if p in pool_index]
        if not truth:
            continue
        coarse,rich,alias,context,nonce = [text_by_phrase[phrases(r,v)]@gallery.T for v in descriptions]
        vision = unit(proto[ids].mean(0)) @ gallery.T
        wrong = unit(proto[(ids+1)%len(proto)].mean(0)) @ gallery.T
        baselines = dict(coarse=coarse,rich=rich,context=context,nonce=nonce)
        if weight is None:
            values = {k:{str(w):metrics(v+w*vision,truth)[0] for w in WEIGHTS} for k,v in baselines.items()}
        else:
            w = weight["coarse"]
            scores = dict(alias=alias,**baselines,identity=vision,mixed=coarse+w*vision,
                          wrong_identity=coarse+w*wrong,rich_mixed=rich+weight["rich"]*vision,
                          context_mixed=context+weight["context"]*vision,nonce_mixed=nonce+weight["nonce"]*vision,
                          nonce_wrong=nonce+weight["nonce"]*wrong,
                          ideal_words=coarse+residuals[ids].mean(0)@gallery.T,
                          first_only=coarse+w*(proto[ids[0]]@gallery.T))
            values = {k:metrics(v,truth) for k,v in scores.items()}
        result.append(dict(id=r["id"],concepts=ids.tolist(),kind=r["KIND"],q=r["LABEL"],n_pos=len(truth),metrics=values))
    return result


def main():
    obtain()
    learn, val, test = [rows(s) for s in ("train","val","test_unseen")]
    desc = json.loads((CACHE/"train.json").read_text())["concepts"]
    desc = [desc["coarse"],desc["rich"],desc["concepts"],{k:"object" for k in desc["coarse"]},
            {k:f"vexal{int(k)+71}" for k in desc["coarse"]}]
    text = sorted({phrases(r,v) for r in val+test if r["KIND"]!="negative" for v in desc})
    splits = [{p for r in rs for p in r["GTS"]} for rs in (learn,val,test)]
    names = sorted(set.union(*splits))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with zipfile.ZipFile(CACHE/"images.zip") as archive:
        members = {Path(p).name:p for p in archive.namelist() if Path(p).name in names and "__MACOSX" not in p}
        assert set(members)==set(names)
        hashes = {p:hashlib.sha256(archive.read(members[p])).hexdigest() for p in names}
        digests = [{hashes[p] for p in split} for split in splits]
        blocked = {p for p in names if hashes[p] in digests[0]}
        assert not ((digests[1]-digests[0]) & (digests[2]-digests[0]))
        for tag,(model_id,rev,weights) in MODELS.items():
            base = HUB/("models--"+model_id.replace("/","--"))/"snapshots"
            model = AutoModel.from_pretrained(base/weights,config=AutoConfig.from_pretrained(base/rev)).eval().to(device)
            processor = AutoProcessor.from_pretrained(base/rev)
            encoded_text = features(text,"text",model,processor,device,tag=="siglip")
            batches = []
            for start in range(0,len(names),BATCH):
                images = [Image.open(io.BytesIO(archive.read(members[n]))).convert("RGB") for n in names[start:start+BATCH]]
                batches.append(features(images,"image",model,processor,device,tag=="siglip"))
            encoded = np.concatenate(batches)
            visual = dict(zip(names,encoded))
            lang = dict(zip(text,encoded_text))
            support = [[visual[p] for r in learn if r["CONCEPTS"]==[idx] for p in r["GTS"]] for idx in range(20)]
            assert all(len(items)==5 for items in support)
            means = np.stack(support).mean(1)
            proto = unit(means)
            coarse_classes = np.array([desc[0][str(i)] for i in range(20)])
            residuals = np.stack([m-means[coarse_classes==c].mean(0) for m,c in zip(means,coarse_classes)])
            grid = evaluate(val,visual,desc,proto,residuals,lang,blocked)
            dev = {k:{w:float(np.mean([r["metrics"][k][str(w)] for r in grid])) for w in WEIGHTS} for k in grid[0]["metrics"]}
            weight = {k:max(v,key=v.get) for k,v in dev.items()}
            result = evaluate(test,visual,desc,proto,residuals,lang,blocked,weight)
            out = dict(dataset="ConCon-Chi",split="test_unseen",gallery_sizes=list(map(len,splits)),unique_hashes=list(map(len,digests)),
                       excluded_test_images=len(splits[2]&blocked),test_queries_before=sum(r["KIND"]!="negative" for r in test),
                       val_queries=len(grid),val_mAP=dev,weight=weight,metric_order=["AP","reciprocal_rank","fraction_relevant_in_top_10"],queries=result)
            (OUT/f"personalized_{tag}.json").write_text(json.dumps(out,allow_nan=False))
            print(tag,len(result),weight,{k:np.mean([r["metrics"][k][0] for r in result]) for k in result[0]["metrics"]},flush=True)
            del model


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
