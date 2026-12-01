import hashlib
import itertools
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from audit.personalized_retrieval import CACHE, obtain
from encoder_utils import CHECKPOINTS, embedding_space, encode_images, encode_texts, load_model_and_processor
from research.benchmark_regions import MANIFEST, WEIGHT, encode_supports, load_image
from retrieval import unit


OUTPUT = Path(__file__).resolve().parent/"controlled_role_swaps.json"
CONTEXTS = ("a close-up of * alone","* resting on a black desk chair in a home office")
TILE = 168
MARGIN = 12
SEED = 1697
SLOTS = ("ordered","role_swap","left_duplicate","right_duplicate")


def fixtures(manifest):
    by_context = {
        context:{q["concepts"][0]:sorted(q["relevant"]) for q in manifest["test"]["queries"]
                 if q["template"]==context and len(q["concepts"])==1}
        for context in CONTEXTS
    }
    rng = np.random.default_rng(SEED)
    examples = []
    for context,pool in by_context.items():
        for first,second in itertools.combinations(sorted(pool),2):
            if rng.integers(2):
                first,second = second,first
            examples.append(dict(context=context,concepts=[first,second],photos=[str(rng.choice(pool[c])) for c in (first,second)]))
    return examples


def collage(left,right):
    side = 2*TILE+3*MARGIN
    top = (side-TILE)//2
    layout = Image.new("RGB",(side,side),(132,132,132))
    layout.paste(left,(MARGIN,top))
    layout.paste(right,(TILE+2*MARGIN,top))
    return layout


def query_phrases(ids,coarse,rich):
    left,right = map(str,ids)
    return (
        f"vexal{int(left)+71} on the left and vexal{int(right)+71} on the right",
        f"{coarse[left]} on the left and {coarse[right]} on the right",
        f"{rich[left]} on the left and {rich[right]} on the right",
    )


def score_trials(examples, archive, members, by_hash, coarse, rich, prototypes, model, processor):
    prompts = [query_phrases(case["concepts"],coarse,rich) for case in examples]
    unique = sorted({text for prompt in prompts for text in prompt})
    texts = dict(zip(unique,encode_texts(model,processor,unique).cpu().numpy()))

    @lru_cache(maxsize=256)
    def tile(digest):
        return ImageOps.fit(load_image(archive,members,by_hash[digest]),(TILE,TILE),method=Image.Resampling.BICUBIC)

    result = []
    for start in range(0,len(examples),16):
        chunk = examples[start:start+16]
        views = []
        for case in chunk:
            left,right = map(tile,case["photos"])
            views.extend([collage(left,right),collage(right,left),collage(left,left),collage(right,right),left,right])
        features = encode_images(model,processor,views,batch_size=32).cpu().numpy().reshape(len(chunk),6,-1)
        for i,(case,feature) in enumerate(zip(chunk,features)):
            nonce,generic,detailed = [feature[:4] @ texts[text] for text in prompts[start+i]]
            ids = case["concepts"]
            identity = feature[:4] @ unit(prototypes[ids].mean(axis=0))
            evidence = feature[4:] @ prototypes[ids].T
            order_scores = np.array([
                evidence[0,0]+evidence[1,1],
                evidence[1,0]+evidence[0,1],
                evidence[0,0]+evidence[0,1],
                evidence[1,0]+evidence[1,1],
            ])/2
            unordered = np.array([max(order_scores[:2]),max(order_scores[:2]),*order_scores[2:]])
            scores = dict(nonce=nonce,coarse=generic,rich=detailed,global_memory=generic+WEIGHT*identity,
                          local_unordered=generic+WEIGHT*unordered,
                          spatial_memory=generic+WEIGHT*order_scores,
                          spatial_only=order_scores,
                          reversed_control=generic+WEIGHT*order_scores[[1,0,2,3]])
            result.append(dict(**case,same_coarse=coarse[str(ids[0])]==coarse[str(ids[1])],
                               scores={k:score.tolist() for k,score in scores.items()}))
    return result


def summarize(records):
    scores = {k:np.array([row["scores"][k] for row in records]) for k in records[0]["scores"]}
    result = {}
    for key,value in scores.items():
        role_gap = value[:,0]-value[:,1]
        top_gap = value[:,0]-value[:,1:].max(axis=1)
        ties = (value==value[:,0,None]).sum(axis=1)
        result[key] = {"correct_role":float(np.mean((role_gap>0)+.5*(role_gap==0))),
                       "top_1_among_four":float(np.mean((top_gap>=0)/ties)),
                       "both_distinct_objects":float(np.mean(np.maximum(value[:,0],value[:,1])>value[:,2:].max(axis=1)))}
    return result


def main():
    obtain()
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    vocab = json.loads((CACHE/"train.json").read_text())["concepts"]
    examples = fixtures(manifest)
    by_hash = {value:key for key,value in manifest["file_sha256"].items()}
    supports = [manifest["support"][str(i)] for i in range(len(manifest["support"]))]
    support_set = set(itertools.chain.from_iterable(supports))
    assert examples and all(not support_set.intersection(example["photos"]) for example in examples)
    result = dict(contexts=CONTEXTS,manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),seed=SEED,
                  candidates=SLOTS,cases=len(examples),role_weight=WEIGHT,models={})
    with zipfile.ZipFile(CACHE/"images.zip") as archive:
        members = {Path(p).name:p for p in archive.namelist() if Path(p).name in by_hash.values() and "__MACOSX" not in p}
        for name in CHECKPOINTS:
            model,processor,_ = load_model_and_processor(name)
            support_vectors = encode_supports(archive,members,[by_hash[h] for group in supports for h in group],model,processor)
            prototypes = unit(support_vectors.reshape(len(supports),5,-1).mean(axis=1))
            output = score_trials(examples,archive,members,by_hash,vocab["coarse"],vocab["rich"],prototypes,model,processor)
            all_rows = summarize(output)
            by_context = {ctx:summarize([row for row in output if row["context"]==ctx]) for ctx in CONTEXTS}
            result["models"][name] = dict(space=embedding_space(name),overall=all_rows,
                                          by_context=by_context,same_coarse=summarize([row for row in output if row["same_coarse"]]),records=output)
            OUTPUT.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
            print(name,all_rows,flush=True)
            del model


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
