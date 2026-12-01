import hashlib
import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from audit.personalized_retrieval import CACHE, FILES, metrics, obtain, phrases, rows
from encoder_utils import CHECKPOINTS, embedding_space, encode_images, encode_texts, load_model_and_processor
from retrieval import Concept, route_query, score_catalog


OUTPUT = Path(__file__).resolve().parent/"personalized_shared_scoring.json"
MANIFEST = OUTPUT.with_name("personalized_manifest.json")
BATCH = 16
GRID = {"blend": [(w, 5.5) for w in (0., .1, .25, .5, 1., 2.)],
        "kernel": [(w,beta) for w in (0., .25, .5, 1., 2.) for beta in (1., 5.5, 15.)]}


def gallery_rows(rows_in_split, excluded):
    paths = sorted({p for row in rows_in_split for p in row["GTS"]} - excluded)
    index = {p:i for i,p in enumerate(paths)}
    queries = []
    for row in rows_in_split:
        if row["KIND"]=="negative":
            continue
        relevant = sorted({index[p] for p in row["GTS"]+row["ADDITIONAL GTS"] if p in index})
        if relevant:
            queries.append((row,relevant))
    return paths, queries


def save_manifest(splits, support_paths, hashes, excluded, test_rows):
    output = {"schema":1,"source":"https://doi.org/10.48557/QJ1166","source_files":FILES,
              "support":{str(i):[hashes[p] for p in items] for i,items in enumerate(support_paths)},
              "file_sha256":hashes,"support_images_excluded_from_test":sorted({p for row in test_rows for p in row["GTS"]}&excluded),
              "ordinary_test_queries":[row["LABEL"] for row in test_rows if row["KIND"]=="negative"]}
    for name,(paths,queries) in zip(("development","test"),splits):
        output[name] = {"gallery":[hashes[p] for p in paths],
                        "queries":[{"id":row["id"],"template":row["LABEL"],"concepts":row["CONCEPTS"],
                                    "relevant":[hashes[paths[i]] for i in relevant]} for row,relevant in queries]}
    MANIFEST.write_text(json.dumps(output,allow_nan=False),encoding="utf-8")


def confidence_interval(rows_in_split, method, baseline):
    groups = {}
    for row in rows_in_split:
        scores = row["metrics"]
        groups.setdefault(row["template"], []).append(scores[method][0]-scores[baseline][0])
    values = np.array([(np.sum(items),len(items)) for items in groups.values()])
    rng = np.random.default_rng(101)
    counts = rng.integers(len(values), size=(5000,len(values)))
    totals = values[counts].sum(axis=1)
    return [float(values[:,0].sum()/values[:,1].sum()), *np.quantile(totals[:,0]/totals[:,1],[.025,.975]).tolist()]


def encode_split(archive, members, names, model, processor):
    vectors = []
    for start in range(0, len(names), BATCH):
        images = []
        for name in names[start:start+BATCH]:
            with Image.open(io.BytesIO(archive.read(members[name]))) as image:
                images.append(image.convert("RGB"))
        vectors.extend(encode_images(model, processor, images).cpu().numpy())
    return dict(zip(names, vectors))


def effective_queries(pairs, concepts, descriptions):
    cases = []
    aliases, coarse, rich = descriptions
    by_name = {concept.name:idx for idx,concept in enumerate(concepts)}
    for row,truth in pairs:
        ids = tuple(row["CONCEPTS"])
        raw = phrases(row, aliases)
        resolved, rewritten = route_query(raw, concepts)
        routed = tuple(by_name[concept.name] for concept in resolved)
        correct = tuple(dict.fromkeys(ids))==routed
        cases.append((row,truth,ids,raw,rewritten,phrases(row,coarse),phrases(row,rich),routed,correct))
    return cases


def run_model(name, archive, members, names, splits, support_paths, descriptions):
    model, processor, _ = load_model_and_processor(name)
    visuals = encode_split(archive,members,names,model,processor)
    support = tuple(np.stack([visuals[p] for p in paths]) for paths in support_paths)
    aliases, coarse, _ = descriptions
    labels = np.array([coarse[str(i)] for i in range(len(support))])
    means = np.stack([s.mean(axis=0) for s in support])
    deltas = tuple(m - means[labels==group].mean(axis=0) for m,group in zip(means,labels))
    concepts = tuple(Concept(aliases[str(i)], (aliases[str(i)],), coarse[str(i)], s, frozenset(), frozenset()) for i,s in enumerate(support))
    cases = [effective_queries(items,concepts,descriptions) for _,items in splits]
    text = list(dict.fromkeys(t for split in cases for case in split for t in case[3:7]))
    language = dict(zip(text,encode_texts(model,processor,text,batch_size=32).cpu().numpy()))
    development_paths, test_paths = (paths for paths,_ in splits)
    development = np.stack([visuals[p] for p in development_paths])
    gallery = np.stack([visuals[p] for p in test_paths])

    @lru_cache(maxsize=None)
    def reference(ids):
        return tuple(support[i] for i in dict.fromkeys(ids))

    dev_scores = {}
    for method, grid in GRID.items():
        for weight,beta in grid:
            dev_scores[(method,weight,beta)] = float(np.mean([
                metrics(score_catalog(development,language[raw],reference(ids),method,weight,beta),truth)[0]
                for _,truth,ids,raw,*_ in cases[0]
            ]))
    chosen = max(dev_scores,key=dev_scores.get)
    best_blend = max((p for p in dev_scores if p[0]=="blend"),key=dev_scores.get)
    records = []
    for row,truth,ids,raw,rewritten,generic,detailed,routed,correct in cases[1]:
        wrong = tuple((i+1)%len(support) for i in ids)
        values = {"nonce_text":score_catalog(gallery,language[raw]),
                  "coarse_text":score_catalog(gallery,language[generic]),
                  "rich_text":score_catalog(gallery,language[detailed]),
                  "centroid":score_catalog(gallery,language[raw],reference(ids),"centroid"),
                  "dev_selected_oracle":score_catalog(gallery,language[raw],reference(ids),*chosen),
                  "wrong_memory":score_catalog(gallery,language[raw],reference(wrong),*chosen),
                  "dev_selected_exact_alias":score_catalog(gallery,language[raw],reference(routed),*chosen),
                  "exact_with_description":score_catalog(gallery,language[rewritten],reference(routed),*best_blend),
                  "coarse_residual":score_catalog(gallery,language[generic],reference(ids),"residual",1.,5.5,
                                                  tuple(deltas[i] for i in dict.fromkeys(ids)))}
        records.append(dict(id=row["id"], template=row["LABEL"], entities=len(ids), route_correct=correct, relevant=len(truth),
                            metrics={key:metrics(v,truth) for key,v in values.items()}))
    overall = {key:np.mean([r["metrics"][key] for r in records],axis=0).tolist() for key in records[0]["metrics"]}
    return dict(space=embedding_space(name), selected=chosen, selected_blend=best_blend, validation=[[*k,v] for k,v in dev_scores.items()],
                mAP_MRR_recall_at_10=overall, delta_over_nonce_text=confidence_interval(records,"dev_selected_exact_alias","nonce_text"),
                delta_over_rich_text=confidence_interval(records,"dev_selected_exact_alias","rich_text"),
                routing_accuracy=float(np.mean([r["route_correct"] for r in records])), queries=records)


def main(encode=True):
    obtain()
    train, dev, test = (rows(name) for name in ("train","val","test_unseen"))
    vocab = json.loads((CACHE/"train.json").read_text())["concepts"]
    descriptions = [{k:f"vexal{int(k)+71}" for k in vocab["coarse"]},vocab["coarse"],vocab["rich"]]
    support_paths = [[p for row in train if row["CONCEPTS"]==[i] for p in row["GTS"]] for i in range(len(descriptions[0]))]
    assert all(len(paths)==5 for paths in support_paths)
    names = sorted({n for split in (train,dev,test) for row in split for n in row["GTS"]})
    with zipfile.ZipFile(CACHE/"images.zip") as archive:
        members = {Path(p).name:p for p in archive.namelist() if Path(p).name in names and "__MACOSX" not in p}
        hashes = {n:hashlib.sha256(archive.read(members[n])).hexdigest() for n in names}
        support_hashes = {hashes[n] for paths in support_paths for n in paths}
        excluded = {n for n in names if hashes[n] in support_hashes}
        splits = [gallery_rows(split,excluded) for split in (dev,test)]
        assert not ({hashes[n] for n in splits[0][0]} & {hashes[n] for n in splits[1][0]})
        save_manifest(splits,support_paths,hashes,excluded,test)
        if not encode:
            return
        output = dict(files=FILES, dev_images=len(splits[0][0]), test_images=len(splits[1][0]),
                      dev_queries=len(splits[0][1]), test_queries=len(splits[1][1]), support_images=len(support_hashes),
                      excluded_supports_in_test=len({n for row in test for n in row["GTS"]}&excluded), models={})
        for name in CHECKPOINTS:
            result = run_model(name,archive,members,names,splits,support_paths,descriptions)
            output["models"][name] = result
            print(name,result["selected"],result["mAP_MRR_recall_at_10"],flush=True)
    OUTPUT.write_text(json.dumps(output,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
