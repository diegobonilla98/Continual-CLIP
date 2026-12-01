import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, embedding_space, encode_images, encode_texts, load_model_and_processor
from research.cache_whatsup import RELEASE, SUBSETS, obtain, open_frame, read_subset
from retrieval import unit


OUTPUT = Path(__file__).with_name("photographic_binding.json")
REGIONS = ((0., .5), (.25, .75), (.5, 1.))
WEIGHTS = (0., .25, .5, 1., 2., 4.)
SUPPORT_FRACTION = .45
SPLIT_SEED = 2241
CANDIDATES = 20
BATCH = 16
IDENTITY_SHOTS = (1, 3)
INSPECTED = {"A": [("armchair", "scarf"), ("mug", "table")], "B": [("knife", "mug"), ("bowl", "cup")]}


def partition(pairs, reserved):
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled = [tuple(row) for row in rng.permutation(sorted(pairs)).tolist()]
    support = list(dict.fromkeys(reserved))
    if not set(support).issubset(pairs):
        raise ValueError("Pre-inspected pairs must stay in the support split")
    uncovered = {label for pair in shuffled for label in pair} - {label for pair in support for label in pair}
    while uncovered:
        candidate = max(shuffled, key=lambda key: sum(label in uncovered for label in key))
        support.append(candidate)
        uncovered.difference_update(candidate)
    for pair in shuffled:
        if len(support) >= round(SUPPORT_FRACTION*len(pairs)):
            break
        if pair not in support:
            support.append(pair)
    heldout = [pair for pair in shuffled if pair not in support]
    dev_end = round(len(heldout)*.45)
    return {"support":support,"development":heldout[:dev_end],"test":heldout[dev_end:]}


def support_plan(pairs, split):
    rng = np.random.default_rng(SPLIT_SEED+1)
    plan = defaultdict(list)
    for pair in split:
        group = pairs[pair]
        position = sorted(group)[rng.integers(len(group))]
        frame = group[position]
        for region, label in zip((0,len(REGIONS)-1),position):
            plan[label].append({"image":frame["id"],"region":region,"pair":pair})
    return {name:choices[:max(IDENTITY_SHOTS)] for name,choices in sorted(plan.items())}


def padded(image):
    width,height = image.size
    side = max(width,height)
    return ImageOps.pad(image,(side,side),color=(128,128,128))


def crop_windows(image):
    width,height = image.size
    return [padded(image.crop((round(width*a),0,round(width*b),height))) for a,b in REGIONS]


def dense_readout(model, processor, pictures, name):
    device = next(model.parameters()).device
    inputs = processor(images=pictures,return_tensors="pt").to(device)
    vision = model.get_image_features(**inputs)
    pooled = torch.nn.functional.normalize(vision.pooler_output.float(),dim=-1)
    states = vision.last_hidden_state
    if name==CLIP:
        states = model.visual_projection(model.vision_model.post_layernorm(states[:,1:]))
    step = model.config.vision_config.patch_size
    height,width = (length//step for length in inputs["pixel_values"].shape[-2:])
    if states.shape[1] != height*width:
        raise ValueError("The native patch grid and feature tensor disagree")
    x = (torch.arange(width,device=device)+.5).repeat(height)/width
    boxes = []
    for start,end in REGIONS:
        frame_tokens = states[:,(x>=start)&(x<end)]
        if name==CLIP:
            slot = frame_tokens.mean(dim=1)
        else:
            slot = model.vision_model.head(frame_tokens)
        boxes.append(torch.nn.functional.normalize(slot.float(),dim=-1))
    return pooled.cpu().numpy(),torch.stack(boxes,dim=1).cpu().numpy()


def encode_gallery(pictures, model, processor, name):
    features = {k:[] for k in ("native","padded","crop","dense")}
    elapsed = {k:0. for k in ("native","padded_and_dense","crop")}
    ids = sorted(pictures)
    warm = [open_frame(pictures[ids[0]])]
    encode_images(model,processor,warm).cpu()
    check_global, _ = dense_readout(model,processor,[padded(warm[0])],name)
    verify = encode_images(model,processor,[padded(warm[0])]).cpu().numpy()
    if not np.allclose(check_global,verify,atol=2.e-6):
        raise ValueError("Frozen dense pass changed the native pooled feature")
    encode_images(model,processor,crop_windows(warm[0])).cpu()
    for start in range(0,len(ids),BATCH):
        images = [open_frame(pictures[k]) for k in ids[start:start+BATCH]]
        begin = time.perf_counter()
        features["native"].append(encode_images(model,processor,images).cpu().numpy())
        elapsed["native"] += time.perf_counter()-begin
        begin = time.perf_counter()
        pool, dense = dense_readout(model,processor,[padded(image) for image in images],name)
        features["padded"].append(pool)
        features["dense"].append(dense)
        elapsed["padded_and_dense"] += time.perf_counter()-begin
        begin = time.perf_counter()
        crops = [crop for image in images for crop in crop_windows(image)]
        crop_features = encode_images(model,processor,crops,batch_size=BATCH).cpu().numpy()
        features["crop"].append(crop_features.reshape(len(images),len(REGIONS),-1))
        elapsed["crop"] += time.perf_counter()-begin
    stored = {key:np.concatenate(batches) for key,batches in features.items()}
    return {k:dict(zip(ids,values)) for k,values in stored.items()}, {
        "images":len(ids), "offline_ms_per_image":{k:1000*v/len(ids) for k,v in elapsed.items()},
        "descriptor_bytes_per_image":{k:v[0].nbytes for k,v in stored.items()},
        "vision_forwards_per_image": {"native":1,"padded_and_dense":1,"crop":len(REGIONS)},
    }


def display_label(label):
    return label.replace("-"," ")


def caption(left,right):
    return f"a photo of a {left} to the left of a {right}"


def prompts(pairs, aliases):
    named = {key:caption(display_label(key[0]),display_label(key[1])) for group in pairs.values() for key in group}
    invented = {key:caption(aliases[key[0]],aliases[key[1]]) for key in named}
    labels = {key:f"a photo of a {display_label(key)}" for key in aliases}
    return {"named":named,"alias":invented},labels


def spatial_scores(regions, left, right):
    first = np.einsum("nrd,qd->qnr", regions,left,optimize=True)
    second = np.einsum("nrd,qd->qnr", regions,right,optimize=True)
    assignment = (first[:,:,:,None]+second[:,:,None,:])/2
    ordered = np.triu(np.ones((len(REGIONS),len(REGIONS)),dtype=bool),1)
    forward = assignment[:,:,ordered].max(axis=-1)
    reverse = assignment[:,:,ordered.T].max(axis=-1)
    return {"binding":forward,"unordered":np.maximum(forward,reverse),"reverse":reverse,
            "first_object":(first[:,:,0]-first[:,:,-1])/2}


def score_components(rows, features, vectors, translations, labels, memories):
    identifiers = [row["id"] for row in rows]
    views = {key:np.stack([records[i] for i in identifiers]) for key,records in features.items()}
    text = np.stack([vectors[translations[row["left"],row["right"]]] for row in rows])
    memory = {}
    local = {}
    for family,prototype in {"words":labels,**memories}.items():
        left = np.stack([prototype[row["left"]] for row in rows])
        right = np.stack([prototype[row["right"]] for row in rows])
        if family!="words":
            memory[family] = unit(left+right)@views["padded"].T
        for view in ("crop","dense"):
            local[f"{view}_{family}"] = spatial_scores(views[view], left,right)
    return {"native":text@views["native"].T,"padded":text@views["padded"].T},memory,local


def rerank_order(base_order, score):
    selected = base_order[:,:CANDIDATES]
    reranked = np.take_along_axis(selected,np.argsort(-np.take_along_axis(score,selected,axis=1),axis=1,kind="stable"),axis=1)
    return np.concatenate((reranked,base_order[:,CANDIDATES:]),axis=1)


def metrics(scores, order):
    target = np.arange(len(scores))
    competitor = target ^ 1
    pos = np.nonzero(order==target[:,None])[1]+1
    difference = scores[target,target]-scores[target,competitor]
    decisions = (difference>1.e-7)+.5*(np.abs(difference)<=1.e-7)
    return np.column_stack((1./pos,pos<=1,pos<=10,decisions)),float((difference.reshape(-1,2)>1.e-7).all(axis=1).mean())


def tune(development):
    globals_, memory, local = development
    choices = {(name,"none",0.):matrix for name,matrix in globals_.items()}
    choices.update({("padded",key,w):globals_["padded"]+w*values for key,values in memory.items() for w in WEIGHTS if w})
    global_policy = max(choices,key=lambda k:metrics(choices[k],np.argsort(-choices[k],axis=1,kind="stable"))[0][:,0].mean())
    base = choices[global_policy]
    shortlist = np.argsort(-base,axis=1,kind="stable")
    comparison = {"global":global_policy,"local":{}}
    for family,components in local.items():
        variants = {}
        for kind in ("binding","unordered","first_object"):
            grid = {}
            for weight in WEIGHTS:
                score = base+weight*components[kind]
                grid[weight] = float(metrics(score,rerank_order(shortlist,score))[0][:,0].mean())
            chosen = max(grid,key=grid.get)
            variants[kind] = {"weight":chosen,"ap":grid[chosen]}
        comparison["local"][family] = variants
    tuned = comparison["local"]
    comparison["selected"] = {
        "best_visual_binding":max((f for f in tuned if "memory" in f),key=lambda f:tuned[f]["binding"]["ap"]),
        "best_lexical_binding":max((f for f in tuned if f.endswith("words")),key=lambda f:tuned[f]["binding"]["ap"]),
        "best_unordered":max((f for f in tuned if "memory" in f),key=lambda f:tuned[f]["unordered"]["ap"]),
        "best_first_object":max((f for f in tuned if "memory" in f),key=lambda f:tuned[f]["first_object"]["ap"]),
    }
    return comparison


def compare(a,b):
    delta = (a-b).reshape(-1,2,a.shape[1]).mean(axis=1)
    rng = np.random.default_rng(3069)
    sample = rng.integers(len(delta),size=(5000,len(delta)))
    draws = delta[sample].mean(axis=1)
    return {name:[float(delta[:,i].mean()),*np.quantile(draws[:,i],[.025,.975]).tolist()]
            for i,name in enumerate(("AP","hit1","recall10","paired_role")) if i in (0,3)}


def assess(data, policies):
    globals_,memory,local = data
    mode,key,w = policies["global"]
    baseline = globals_[mode] if key=="none" else globals_[mode]+w*memory[key]
    shortlist = np.argsort(-baseline,axis=1,kind="stable")
    methods = {"native":(globals_["native"],np.argsort(-globals_["native"],axis=1,kind="stable")),
               "strongest_global":(baseline,shortlist)}
    for family,grid in policies["local"].items():
        score = baseline+grid["binding"]["weight"]*local[family]["binding"]
        methods[f"{family}_binding"] = (score,rerank_order(shortlist,score))
    chosen = policies["selected"]
    ordered = chosen["best_visual_binding"]
    weight = policies["local"][ordered]["binding"]["weight"]
    for alias,family,kind,w in (
        ("visual_binding",ordered,"binding",weight),
        ("lexical_binding",chosen["best_lexical_binding"],"binding",policies["local"][chosen["best_lexical_binding"]]["binding"]["weight"]),
        ("matched_unordered",ordered,"unordered",weight),
        ("reversed_slots",ordered,"reverse",weight),
        ("best_unordered",chosen["best_unordered"],"unordered",policies["local"][chosen["best_unordered"]]["unordered"]["weight"]),
        ("first_object_only",chosen["best_first_object"],"first_object",policies["local"][chosen["best_first_object"]]["first_object"]["weight"]),
    ):
        score = baseline+w*local[family][kind]
        methods[alias] = (score,rerank_order(shortlist,score))
    measured = {method:metrics(score,ranking) for method,(score,ranking) in methods.items()}
    base_ceiling = np.mean((shortlist[:,:CANDIDATES]==np.arange(len(shortlist))[:,None]).any(axis=1))
    return {"candidate_positive_coverage":float(base_ceiling),"policy_selection":policies,
            "metrics_order":["AP","hit1","recall10","paired_role"],
            "means":{k:{"metrics":m.mean(axis=0).tolist(),"strict_both_roles":strict} for k,(m,strict) in measured.items()},
            "visual_binding_contrasts":{key:compare(measured["visual_binding"][0],measured[key][0])
                                        for key in ("strongest_global","matched_unordered","best_unordered","first_object_only","lexical_binding")},
            "per_query":{key:metrics.tolist() for key,(metrics,_) in measured.items()}}


def statements(pairs, split):
    return [pairs[pair][orientation] for pair in split for orientation in sorted(pairs[pair])]


def run_subset(pairs, split, plan, pictures, model, processor, name):
    features, cost = encode_gallery(pictures,model,processor,name)
    aliases = {key:f"vexal{2800+i}" for i,key in enumerate(plan)}
    queries, label_prompts = prompts(pairs,aliases)
    text = sorted({*label_prompts.values(),*(p for mapping in queries.values() for p in mapping.values())})
    language = dict(zip(text,encode_texts(model,processor,text).cpu().numpy()))
    labels = {key:language[value] for key,value in label_prompts.items()}
    memories = {f"memory_{shots}":{key:unit(np.stack([features["crop"][r["image"]][r["region"]] for r in examples[:shots]]).mean(axis=0))
                                   for key,examples in plan.items()} for shots in IDENTITY_SHOTS}
    dev = statements(pairs,split["development"])
    test = statements(pairs,split["test"])
    output = {"profile":cost,"queries":{}}
    for mode,translation in queries.items():
        development = score_components(dev,features,language,translation,labels,memories)
        evaluation = score_components(test,features,language,translation,labels,memories)
        output["queries"][mode] = assess(evaluation,tune(development))
    return output


def main():
    receipt = obtain()
    torch.set_float32_matmul_precision("highest")
    subsets = {key:read_subset(key) for key in SUBSETS}
    report = {"release":RELEASE,"sha256":receipt,"regions":REGIONS,"shortlist":CANDIDATES,"seed":SPLIT_SEED,
              "scope":"Author-labeled controlled photographs with known entities, pair-level holdout and fixed region proposals. No coordinate or box annotations enter test scoring.",
              "splits":{},"models":{}}
    for key,(pairs,_) in subsets.items():
        split = partition(pairs,INSPECTED[key])
        support = support_plan(pairs,split["support"])
        report["splits"][key] = {"pair_groups":split,"support_plan":support,
                                 "test_query_order":statements(pairs,split["test"])}
    for name in CHECKPOINTS:
        model,processor,_ = load_model_and_processor(name,local_files_only=True)
        results = {}
        for key,(pairs,pictures) in subsets.items():
            plan = report["splits"][key]
            results[key] = run_subset(pairs,plan["pair_groups"],plan["support_plan"],pictures,model,processor,name)
            for mode,values in results[key]["queries"].items():
                print(name,key,mode,values["policy_selection"]["selected"],
                      {method:[round(x,4) for x in values["means"][method]["metrics"]] for method in
                       ("strongest_global","visual_binding","lexical_binding","matched_unordered","first_object_only")},flush=True)
        report["models"][name] = {"space":embedding_space(name),"subsets":results}
        del model
    pending = OUTPUT.with_suffix(".part")
    pending.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")
    pending.replace(OUTPUT)


if __name__ == "__main__":
    with threadpool_limits(limits=1),torch.inference_mode():
        main()
