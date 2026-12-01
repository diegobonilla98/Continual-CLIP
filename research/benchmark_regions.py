import hashlib
import io
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from audit.personalized_retrieval import CACHE, metrics, obtain, phrases, rows
from encoder_utils import CHECKPOINTS, embedding_space, encode_images, encode_texts, load_model_and_processor
from research.benchmark_personalized import confidence_interval
from retrieval import unit


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT/"personalized_manifest.json"
OUTPUT = ROOT/"regional_composition.json"
FEATURE_DIR = CACHE/"regional_features"
REGIONS = ((0.,0.,.65,.65),(.35,0.,1.,.65),(0.,.35,.65,1.),(.35,.35,1.,1.),(.175,.175,.825,.825))
WEIGHT = .25
MAX_IOU = .35
IMAGE_BATCH = 8
SHORTLIST = 200


def overlap(first, second):
    ax,ay,bx,by = first
    cx,cy,dx,dy = second
    shared = max(0,min(bx,dx)-max(ax,cx))*max(0,min(by,dy)-max(ay,cy))
    return shared/((bx-ax)*(by-ay)+(dx-cx)*(dy-cy)-shared)


REGION_COMPATIBLE = np.array([[overlap(a,b)<=MAX_IOU for b in REGIONS] for a in REGIONS])


def assignment_scores(similarities, ids):
    first = similarities[:,:,ids[0]]
    if len(ids)==1:
        return first.max(axis=1), first.max(axis=1)
    second = similarities[:,:,ids[1]]
    independent = (first.max(axis=1)+second.max(axis=1))/2
    paired = (first[:,:,None]+second[:,None,:])/2
    distinct = np.where(REGION_COMPATIBLE[None,:,:],paired,-np.inf).max(axis=(1,2))
    return independent, distinct


def load_image(archive, members, file_name):
    with Image.open(io.BytesIO(archive.read(members[file_name]))) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return image


def encode_gallery(archive, members, file_names, model, processor):
    vectors = []
    for start in range(0,len(file_names),IMAGE_BATCH):
        views = []
        for file_name in file_names[start:start+IMAGE_BATCH]:
            image = load_image(archive,members,file_name)
            width,height = image.size
            views.extend([image,*(image.crop((round(a*width),round(b*height),round(c*width),round(d*height))) for a,b,c,d in REGIONS)])
        encoded = encode_images(model,processor,views,batch_size=32).cpu().numpy()
        vectors.append(encoded.reshape(-1,len(REGIONS)+1,encoded.shape[-1]))
    return np.concatenate(vectors)


def encode_supports(archive, members, file_names, model, processor):
    images = [load_image(archive,members,file_name) for file_name in file_names]
    return encode_images(model,processor,images).cpu().numpy()


def cache_gallery(name, archive, members, file_names, digest, model, processor):
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([digest,embedding_space(name),REGIONS,file_names,"oriented-rgb-v1"],sort_keys=True).encode()).hexdigest()
    path = FEATURE_DIR/f"{key}.npy"
    if path.is_file():
        return np.load(path,allow_pickle=False)
    result = encode_gallery(archive,members,file_names,model,processor)
    staged = path.with_suffix(".part")
    with staged.open("wb") as handle:
        np.save(handle,result,allow_pickle=False)
    staged.replace(path)
    return result


def evaluate(gallery, prototypes, queries, judgments, coarse, rich, language):
    similarities = gallery[:,1:] @ prototypes.T
    whole = gallery[:,0]
    records = []
    for record,truth in zip(queries,judgments):
        ids = list(dict.fromkeys(record["concepts"]))
        query = {"LABEL":record["template"],"CONCEPTS":record["concepts"]}
        coarse_text = whole @ language[phrases(query,coarse)]
        rich_text = whole @ language[phrases(query,rich)]
        global_identity = whole @ unit(prototypes[ids].mean(axis=0))
        independent,distinct = assignment_scores(similarities,ids)
        _,wrong_distinct = assignment_scores(similarities,[(i+1)%len(prototypes) for i in ids])
        global_score = coarse_text+WEIGHT*global_identity
        regional_score = coarse_text+WEIGHT*distinct
        base_order = np.argsort(-global_score,kind="stable")
        chosen = base_order[:SHORTLIST]
        reranked = chosen[np.argsort(-regional_score[chosen],kind="stable")]
        shortlist_score = np.empty(len(base_order),dtype=np.int64)
        shortlist_score[np.concatenate((reranked,base_order[SHORTLIST:]))] = -np.arange(len(base_order))
        output = {
            "coarse_text":coarse_text,
            "rich_text":rich_text,
            "global":global_score,
            "independent":coarse_text+WEIGHT*independent,
            "distinct":regional_score,
            "distinct_shortlist":shortlist_score,
            "wrong_memory":coarse_text+WEIGHT*wrong_distinct,
        }
        records.append(dict(id=record["id"],template=record["template"],concepts=ids,
                            shortlist_relevant_recall=float(np.mean(np.isin(truth,chosen))),
                            metrics={method:metrics(score,truth) for method,score in output.items()}))
    return records


def role_probe(gallery, prototypes, queries, judgments, coarse, language):
    lookup = {(q["template"],tuple(q["concepts"])):(q,truth) for q,truth in zip(queries,judgments)}
    whole = gallery[:,0]
    result = []
    for (template,ids),(query,relevant) in lookup.items():
        if len(set(ids))!=2 or not ids < tuple(reversed(ids)) or (template,ids[::-1]) not in lookup:
            continue
        _,swapped_relevant = lookup[template,ids[::-1]]
        first = sorted(set(relevant)-set(swapped_relevant))
        second = sorted(set(swapped_relevant)-set(relevant))
        if not first or not second:
            continue
        caption = phrases({"LABEL":template,"CONCEPTS":ids},coarse)
        swapped_caption = phrases({"LABEL":template,"CONCEPTS":ids[::-1]},coarse)
        gap = whole @ (language[caption]-language[swapped_caption])
        affinity = whole @ unit(prototypes[list(ids)].mean(axis=0))
        order_pairs = (gap[first,None]-gap[None,second]).reshape(-1)
        result.append({"template":template,"concepts":ids,"pair_comparisons":len(order_pairs),
                       "role_accuracy":float(((order_pairs>0)+.5*(order_pairs==0)).mean()),
                       "identical_coarse_replacements":caption==swapped_caption,
                       "identity_role_gap_max":float(np.max(abs(affinity-whole @ unit(prototypes[list(ids[::-1])].mean(axis=0)))))})
    return result


def summary(records):
    groups = defaultdict(list)
    for row in records:
        groups[str(len(row["concepts"]))].append(row)
        groups["all"].append(row)
    return {key:dict(queries=len(group),mAP={m:float(np.mean([q["metrics"][m][0] for q in group])) for m in group[0]["metrics"]},
                     mean_shortlist_relevant_recall=float(np.mean([q["shortlist_relevant_recall"] for q in group])),
                     paired_distinct_over_global=confidence_interval(group,"distinct","global"),
                     paired_distinct_over_independent=confidence_interval(group,"distinct","independent"),
                     paired_shortlist_over_rich=confidence_interval(group,"distinct_shortlist","rich_text"))
            for key,group in groups.items()}


def main():
    obtain()
    document = MANIFEST.read_bytes()
    manifest = json.loads(document)
    digest = hashlib.sha256(document).hexdigest()
    by_hash = {value:key for key,value in manifest["file_sha256"].items()}
    vocab = json.loads((CACHE/"train.json").read_text())["concepts"]
    coarse,rich = vocab["coarse"],vocab["rich"]
    supports = [manifest["support"][str(i)] for i in range(len(manifest["support"]))]
    with zipfile.ZipFile(CACHE/"images.zip") as archive:
        members = {Path(p).name:p for p in archive.namelist() if Path(p).name in by_hash.values() and "__MACOSX" not in p}
        assert len(members)==len(by_hash)
        output = dict(manifest_sha256=digest,weight=WEIGHT,crops=REGIONS,max_proposal_iou=MAX_IOU,shortlist=SHORTLIST,models={})
        for name in CHECKPOINTS:
            started = time.perf_counter()
            model,processor,_ = load_model_and_processor(name)
            support_vectors = encode_supports(archive,members,[by_hash[h] for group in supports for h in group],model,processor)
            prototypes = unit(support_vectors.reshape(len(supports),5,-1).mean(axis=1))
            model_output = {"space":embedding_space(name),"splits":{}}
            for split in ("development","test"):
                data = manifest[split]
                files = [by_hash[h] for h in data["gallery"]]
                gallery = cache_gallery(name,archive,members,files,digest,model,processor)
                texts = sorted({phrases({"LABEL":q["template"],"CONCEPTS":ids},coarse)
                                for q in data["queries"] for ids in (q["concepts"],list(reversed(q["concepts"])))}
                               | {phrases({"LABEL":q["template"],"CONCEPTS":q["concepts"]},rich) for q in data["queries"]})
                language = dict(zip(texts,encode_texts(model,processor,texts).cpu().numpy()))
                by_position = {h:i for i,h in enumerate(data["gallery"])}
                judgments = [[by_position[h] for h in q["relevant"]] for q in data["queries"]]
                records = evaluate(gallery,prototypes,data["queries"],judgments,coarse,rich,language)
                model_output["splits"][split] = dict(summary=summary(records),queries=records,
                                                    role_probe=role_probe(gallery,prototypes,data["queries"],judgments,coarse,language))
                print(name,split,model_output["splits"][split]["summary"],flush=True)
            model_output["seconds_including_encode_or_cache"] = time.perf_counter()-started
            output["models"][name] = model_output
            OUTPUT.write_text(json.dumps(output,allow_nan=False),encoding="utf-8")
            del model


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
