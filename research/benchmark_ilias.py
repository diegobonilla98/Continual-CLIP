import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space
from research.cache_ilias import MANIFEST, feature_path
from retrieval import unit


OUTPUT = Path(__file__).resolve().parent/"ilias_retrieval.json"
SEED = 29175
DEV_FRACTION = .2
BLEND_WEIGHTS = (0.,.1,.25,.5,1.,2.)
KERNEL_WEIGHTS = (0.,.25,.5,1.,2.)
KERNEL_BETAS = (1.,5.5,15.)
FIXED_BLEND_WEIGHT = .25


def make_partitions(manifest):
    concepts = manifest["concepts"]
    canonical = [next(i for i,r in enumerate(manifest["support"]) if r["concept"]==concept) for concept in concepts]
    available = [[] for _ in concepts]
    by_concept = {concept:i for i,concept in enumerate(concepts)}
    for idx,row in enumerate(manifest["gallery"]):
        available[by_concept[row["concept"]]].append(idx)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(concepts))
    dev = frozenset(order[:round(len(order)*DEV_FRACTION)])
    enriched = {}
    for i,entries in enumerate(available):
        distinct = {manifest["gallery"][j]["sha256"]:j for j in entries}
        if len(distinct)>=6:
            enriched[i] = rng.permutation(list(distinct.values()))[:4].tolist()
    excluded = {manifest["gallery"][j]["sha256"] for copies in enriched.values() for j in copies}
    clean = [j for j,row in enumerate(manifest["gallery"]) if row["sha256"] not in excluded]
    core = (np.arange(len(concepts)),np.arange(len(manifest["gallery"])),{})
    five = (np.array(sorted(i for i in enriched if len(set(available[i]).intersection(clean))>=2)),np.array(clean),enriched)
    return np.array(canonical),available,dev,core,five


def ranked_metrics(scores, relevance):
    ranked = np.take_along_axis(relevance,np.argsort(-scores,axis=1,kind="stable"),axis=1)
    relevant_count = ranked.sum(axis=1)
    assert np.all(relevant_count>0)
    precision = ranked.cumsum(axis=1)/np.arange(1,ranked.shape[1]+1)
    ap = (ranked*precision).sum(axis=1)/relevant_count
    ndcg_weights = 1/np.log2(np.arange(2,12))
    dcg = ranked[:,:10]@ndcg_weights
    upper = ndcg_weights.cumsum()[np.minimum(relevant_count,10)-1]
    return np.stack((ap,ranked[:,0],dcg/upper),axis=1)


def paired_ap(first,second):
    difference = first[:,0]-second[:,0]
    rng = np.random.default_rng(5031)
    draws = rng.choice(difference,size=(5000,len(difference)),replace=True).mean(axis=1)
    return [float(difference.mean()),*np.quantile(draws,[.025,.975]).tolist()]


def evaluate(data, manifest, canonical, development_ids, partition, enriched):
    concept_ids, gallery_ids, support_map = partition
    gallery = data["gallery"][gallery_ids]
    initial = data["support"][canonical[concept_ids]]
    if enriched:
        supports = np.stack([np.concatenate((q[None],data["gallery"][support_map[i]])) for i,q in zip(concept_ids,initial)])
    else:
        supports = initial[:,None,:]
    names = [manifest["concepts"][i] for i in concept_ids]
    gallery_names = np.array([manifest["gallery"][j]["concept"] for j in gallery_ids])
    relevance = np.array(names)[:,None]==gallery_names[None,:]
    dev = np.array([i in development_ids for i in concept_ids])
    descriptions = data["official"][concept_ids]@gallery.T
    nonce = data["nonce"][concept_ids]@gallery.T
    prototypes = unit(supports.mean(axis=1))
    memory = prototypes@gallery.T
    wrong = np.roll(prototypes,1,axis=0)@gallery.T
    affinity = np.stack([views@gallery.T for views in supports])
    kernels = {beta:np.exp(beta*(affinity-1)).mean(axis=1) for beta in KERNEL_BETAS}

    def choose(scores, options):
        return max(options,key=lambda entry:ranked_metrics((scores+entry[1]*entry[2])[dev],relevance[dev])[:,0].mean())

    blends = [("blend",w,memory) for w in BLEND_WEIGHTS]
    kernel_grid = [(f"kernel_{beta}",w,values) for beta,values in kernels.items() for w in KERNEL_WEIGHTS]
    winner = choose(descriptions,blends+kernel_grid)
    nonce_best = choose(nonce,blends+kernel_grid)
    blend_only = choose(descriptions,blends)
    scores = {"official_text":descriptions,"nonce_text":nonce,"memory_only":memory,
              "official_selected":descriptions+winner[1]*winner[2],
              "official_blend":descriptions+blend_only[1]*memory,
              "official_blend_fixed":descriptions+FIXED_BLEND_WEIGHT*memory,
              "nonce_selected":nonce+nonce_best[1]*nonce_best[2],
              "wrong_memory":descriptions+blend_only[1]*wrong}
    metrics = {name:ranked_metrics(values[~dev],relevance[~dev]) for name,values in scores.items()}
    return {
        "dev_concepts":int(dev.sum()),"test_concepts":int((~dev).sum()),"gallery":len(gallery_ids),
        "selected_official":winner[:2],"selected_nonce":nonce_best[:2],"selected_official_blend":blend_only[:2],
        "mAP_R1_nDCG10":{name:value.mean(axis=0).tolist() for name,value in metrics.items()},
        "paired_selected_vs_official":paired_ap(metrics["official_selected"],metrics["official_text"]),
        "paired_selected_vs_memory":paired_ap(metrics["official_selected"],metrics["memory_only"]),
        "paired_nonce_selected_vs_nonce":paired_ap(metrics["nonce_selected"],metrics["nonce_text"]),
        "per_concept":{name:{mode:value[i].tolist() for mode,value in metrics.items()} for i,name in enumerate(np.array(names)[~dev])},
    }


def main():
    content = MANIFEST.read_bytes()
    manifest = json.loads(content)
    digest = hashlib.sha256(content).hexdigest()
    canonical,available,development,core,enriched = make_partitions(manifest)
    enriched_gallery = set(enriched[1])
    result = {
        "dataset":manifest["dataset"],"revision":manifest["revision"],"manifest_sha256":digest,
        "official_percentages_used":False,"primary_comparison":"official description plus development-selected memory versus official description",
        "core_overlap_excluded":manifest["overlap_removed"],
        "development_ids":[manifest["concepts"][i] for i in sorted(development)],
        "fixed_blend_weight":FIXED_BLEND_WEIGHT,
        "enriched_concepts":[manifest["concepts"][i] for i in enriched[0]],
        "enriched_gallery_excluded":[r["id"] for i,r in enumerate(manifest["gallery"]) if i not in enriched_gallery],
        "models":{},
    }
    near_drop = set()
    enriched_near_drop = set()
    for name in CHECKPOINTS:
        with np.load(feature_path(name,digest),allow_pickle=False) as feature:
            gallery,support = feature["gallery"],feature["support"]
        for i,indices in enumerate(available):
            suspect = gallery[indices]@support[canonical[i]]>=.995
            near_drop.update(np.array(indices)[suspect].tolist())
            if i in enriched[2]:
                references = np.concatenate((support[canonical[i]][None],gallery[enriched[2][i]]))
                candidates = sorted(set(indices)&enriched_gallery)
                if candidates:
                    similar = (gallery[candidates]@references.T).max(axis=1)>=.98
                    enriched_near_drop.update(np.array(candidates)[similar].tolist())
    drop = near_drop-{j for indices in available if set(indices)<=near_drop for j in indices}
    sensitivity_gallery = np.array([j for j in core[1] if j not in drop])
    sensitivity = (core[0],np.sort(sensitivity_gallery),{})
    result["near_duplicate_sensitivity_exclusions"] = len(core[1])-len(sensitivity_gallery)
    screened_gallery = enriched_gallery-enriched_near_drop
    screened = (np.array([i for i in enriched[0] if len(set(available[i])&screened_gallery)>=2]),
                np.array(sorted(screened_gallery)),enriched[2])
    result["enriched_near_duplicate_sensitivity"] = {
        "gallery_drops":len(enriched_near_drop),"object_drop_count":len(enriched[0])-len(screened[0]),
        "cutoff_cosine":.98,
    }
    for name in CHECKPOINTS:
        with np.load(feature_path(name,digest),allow_pickle=False) as features:
            data = dict(features)
        variants = dict(core_1=evaluate(data,manifest,canonical,development,core,False),
                        enriched_1=evaluate(data,manifest,canonical,development,enriched,False),
                        enriched_5=evaluate(data,manifest,canonical,development,enriched,True))
        if len(sensitivity_gallery)!=len(core[1]):
            variants["sensitivity_1"] = evaluate(data,manifest,canonical,development,sensitivity,False)
        if enriched_near_drop:
            variants["enriched_screened_1"] = evaluate(data,manifest,canonical,development,screened,False)
            variants["enriched_screened_5"] = evaluate(data,manifest,canonical,development,screened,True)
        one = variants["enriched_1"]["per_concept"]
        five = variants["enriched_5"]["per_concept"]
        assert set(one)==set(five)
        contrast = {key:paired_ap(np.array([five[c][key] for c in one]),np.array([one[c][key] for c in one]))
                    for key in ("official_selected","official_blend_fixed","memory_only")}
        result["models"][name] = dict(space=embedding_space(name),variants=variants,paired_enriched_five_vs_one=contrast)
        OUTPUT.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
        for variant,stats in variants.items():
            print(name,variant,stats["test_concepts"],stats["mAP_R1_nDCG10"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
