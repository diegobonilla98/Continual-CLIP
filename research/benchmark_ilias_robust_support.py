import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space
from research.benchmark_ilias import BLEND_WEIGHTS, make_partitions, paired_ap, ranked_metrics
from research.cache_ilias import MANIFEST, feature_path
from retrieval import unit


OUTPUT = Path(__file__).resolve().parent / "ilias_robust_support.json"
SEEDS = (96, 132, 791, 2280, 3073, 5401)
METHODS = ("centroid", "trimmed_mean", "medoid", "geometric_median", "first_reference")


def support_directions(support):
    item_count = support.shape[1]
    if item_count != 5:
        raise ValueError("This support corruption replay uses five references")
    pairwise = support @ support.transpose(0, 2, 1)
    neighbors = pairwise[:, ~np.eye(item_count, dtype=bool)].reshape(len(support),item_count,item_count-1)
    consistency = np.median(neighbors, axis=-1)
    sorted_support = np.take_along_axis(support,np.argsort(-consistency, axis=-1,kind="stable")[:,:,None],axis=1)
    center = support.mean(axis=1)
    robust = center.copy()
    for _ in range(20):
        distances = np.linalg.norm(support-robust[:,None,:],axis=-1,keepdims=True)
        weights = 1/np.maximum(distances,1.e-4)
        robust = (support*weights).sum(axis=1)/weights.sum(axis=1)
    return {"centroid":unit(center),"trimmed_mean":unit(sorted_support[:,:4].mean(axis=1)),"medoid":sorted_support[:,0],
            "geometric_median":unit(robust),"first_reference":support[:,0]}


def nearest_wrong(features, canonical, identities, development):
    affinity = sum(model["support"][canonical[identities]] @ model["support"][canonical].T for model in features.values())
    split = np.array([i in development for i in range(len(canonical))])
    affinity[split[identities,None]!=split[None,:]] = -np.inf
    affinity[np.arange(len(identities)),identities] = -np.inf
    return np.argsort(-affinity,axis=-1,kind="stable")[:,:2]


def scenarios(clean, replacement, same_split, identities, canonical, ordered_wrong):
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        selected = np.stack([rng.choice(5,2,replace=False) for _ in identities])
        random_wrong = np.array([rng.choice(same_split[i][same_split[i]!=i]) for i in identities])
        random_support = clean.copy()
        hard_one = clean.copy()
        hard_two = clean.copy()
        rand_rows = np.arange(len(clean))
        random_support[rand_rows,selected[:,0]] = replacement[canonical[random_wrong]]
        hard_one[rand_rows,selected[:,0]] = replacement[canonical[ordered_wrong[:,0]]]
        hard_two[rand_rows[:,None],selected] = replacement[canonical[ordered_wrong]]
        yield seed, selected, random_wrong, {"random_one": random_support, "hard_one":hard_one, "hard_two":hard_two}


def run_model(data, manifest, canonical, partition, development, wrong):
    identities, kept, picked = partition
    enrolled = data["support"]
    clean = np.stack([np.vstack((enrolled[canonical[i]], data["gallery"][picked[i]])) for i in identities])
    gallery = data["gallery"][kept]
    labels = np.array([item["concept"] for item in manifest["gallery"]])[kept]
    concept_names = np.array(manifest["concepts"])[identities]
    relevance = concept_names[:,None] == labels[None,:]
    dev = np.array([i in development for i in identities])
    text = data["official"][identities] @ gallery.T
    directions = support_directions(clean)
    clean_memory = {key:value @ gallery.T for key,value in directions.items()}
    selected = {key:max(BLEND_WEIGHTS,key=lambda w:ranked_metrics(text[dev]+w*score[dev],relevance[dev])[:,0].mean())
                for key,score in clean_memory.items()}
    fixed = selected["centroid"]
    weights_by_policy = {**selected, **{f"{name}_matched_centroid_weight":fixed for name in METHODS[1:]}}
    methods_by_policy = {name:name.split("_matched_centroid_weight")[0] for name in weights_by_policy}
    text_metrics = ranked_metrics(text[~dev], relevance[~dev])

    def evaluate(memory):
        return {"text":text_metrics, **{name:ranked_metrics(text[~dev]+weights_by_policy[name]*memory[method][~dev],relevance[~dev])
                                       for name,method in methods_by_policy.items()}}

    groups = {"clean": [evaluate(clean_memory)],"random_one":[],"hard_one":[],"hard_two":[]}
    receipts = []
    dev_ids = np.array(sorted(development))
    test_ids = np.array(sorted(set(range(len(canonical)))-development))
    split = {i:(dev_ids if i in development else test_ids) for i in identities}
    for seed, positions, random_wrong, corruptions in scenarios(clean,enrolled,split,identities,canonical,wrong):
        receipts.append(dict(seed=seed,replaced_positions=positions.tolist(),random_wrong=random_wrong.tolist()))
        for condition, corrupted in corruptions.items():
            memory = {k:value @ gallery.T for k,value in support_directions(corrupted).items()}
            groups[condition].append(evaluate(memory))
    clean_results = groups["clean"][0]
    result = {}
    for scenario, episodes in groups.items():
        aggregate = {key:np.stack([episode[key] for episode in episodes]).mean(axis=0) for key in episodes[0]}
        result[scenario] = {"mAP_hit1_nDCG10":{name:value.mean(axis=0).tolist() for name,value in aggregate.items()},
                            "paired_ap_vs_centroid":{name:paired_ap(value,aggregate["centroid"]) for name,value in aggregate.items()},
                            "paired_ap_vs_own_clean":{name:paired_ap(value,clean_results[name]) for name,value in aggregate.items()},
                            "per_identity":{key:value.tolist() for key,value in aggregate.items()}}
    return {"development_identities":int(dev.sum()),"test_identities":concept_names[~dev].tolist(),"weights_selected_on_clean_dev":selected,
            "matched_weight":fixed,"scenario_results":result,"episode_receipts":receipts}


def main():
    content = MANIFEST.read_bytes()
    hash_value = hashlib.sha256(content).hexdigest()
    manifest = json.loads(content)
    canonical, _, development, _, partition = make_partitions(manifest)
    features = {}
    for name in CHECKPOINTS:
        with np.load(feature_path(name,hash_value), allow_pickle=False) as stored:
            features[name] = dict(stored)
    identities, kept, _ = partition
    wrong = nearest_wrong(features,canonical,identities,development)
    result = {"core_sha256":hash_value,"gallery_size":len(kept),"candidate_identities":identities.tolist(),
              "hard_impostor_canonical_identities":wrong.tolist(),"models":{}}
    for name,feature in features.items():
        run = run_model(feature, manifest, canonical, partition, development, wrong)
        result["models"][name] = {"space":embedding_space(name), **run}
        for key,row in run["scenario_results"].items():
            p = row["mAP_hit1_nDCG10"]
            print(name,key,{method:round(p[method][0],4) for method in ("text", "centroid", "trimmed_mean", "medoid", "geometric_median")},flush=True)
    OUTPUT.write_text(json.dumps(result,allow_nan=False,separators=(",", ":")),encoding="utf-8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
