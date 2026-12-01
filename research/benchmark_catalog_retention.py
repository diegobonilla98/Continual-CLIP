import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from audit.personalized_retrieval import CACHE as PERSONALIZED_CACHE, FILES as PERSONALIZED_FILES
from encoder_utils import CHECKPOINTS, embedding_space
from research.benchmark_ilias import BLEND_WEIGHTS, make_partitions, paired_ap
from research.benchmark_ilias_alias_stream import alias, alias_prompt
from research.benchmark_ilias_scale import cached_common_prefix, catalog_tensor
from research.cache_ilias import MANIFEST, feature_path
from research.cache_ilias_distractors import load_state
from retrieval import Asset, Concept, Gallery, SearchEngine, route_query, scoring_query


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "catalog_retention.json"
PERSONALIZED_MANIFEST = ROOT / "personalized_manifest.json"
QUERY_MODES = ("official", "nonce")
SHOTS = (1, 2, 3, 4, 5)
QUERY_BATCH = 16
DISTRACTORS = 100_000
SOURCE_DRAWS = (5704, 7511, 8650)
NEAR_COPY_COSINE = .98
DISCOUNTS = 1 / np.log2(np.arange(2, 12))
METRIC_NAMES = ("AP_initial", "nDCG10_initial", "AP_eligible", "nDCG10_eligible", "fraction_relevant_remaining")
SCENARIOS = ("start_core", "start_expanded", "expanded_mask_only", "expanded_mask_and_update",
             "protected_one", "protected_updated")


def measures(order, relevance, eligible, initial_positives):
    ranked = order[eligible[order]]
    hits = np.flatnonzero(relevance[ranked])
    precision_sum = (np.arange(1, len(hits)+1) / (hits+1)).sum()
    dcg = DISCOUNTS[hits[hits < len(DISCOUNTS)]].sum()
    eligible_positives = len(hits)
    return np.array([precision_sum / initial_positives, dcg / DISCOUNTS[:initial_positives].sum(),
                     precision_sum / eligible_positives if eligible_positives else 0.,
                     dcg / DISCOUNTS[:eligible_positives].sum() if eligible_positives else 0.,
                     eligible_positives / initial_positives])


def personalized_overlap():
    raw = (PERSONALIZED_CACHE / "test_unseen.json").read_bytes()
    if hashlib.md5(raw).hexdigest() != PERSONALIZED_FILES["test_unseen.json"][1]:
        raise ValueError("ConCon-Chi test judgments differ from the pinned release")
    manifest_bytes = PERSONALIZED_MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    judgments = json.loads(raw)["data"]
    digests = manifest["file_sha256"]
    pool = {digests[name] for paths in judgments["GTS"].values() for name in paths}
    owners = defaultdict(set)
    for key, refs in manifest["support"].items():
        for identifier in refs:
            owners[identifier].add(int(key))
    clean = 0
    query_count = 0
    cross_identity = []
    for key, identities in judgments["CONCEPTS"].items():
        if judgments["KIND"][key] == "negative":
            continue
        gt = judgments["GTS"][key] + judgments["ADDITIONAL GTS"][key]
        positives = {digests[name] for name in gt if name in digests and digests[name] in pool}
        query_count += 1
        clean += bool(positives - owners.keys())
        late = sorted(photo for photo in positives & owners.keys() if owners[photo].isdisjoint(identities))
        if late:
            cross_identity.append({"query": key, "support_photo_hashes": late})
    return {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "gallery_unique_hashes": len(pool),
            "exact_support_gallery_overlaps": len(pool & owners.keys()), "positive_queries": query_count,
            "queries_with_positive_after_global_holdout": clean, "cross_identity_risk_queries": cross_identity}


def enrollment(data, manifest, canonical, concept_ids, support_rows):
    gallery_rows = manifest["gallery"]
    gallery = Gallery({}, tuple(Asset(r["sha256"], r["sha256"], r["id"]) for r in gallery_rows), data["gallery"])
    histories = []
    masks = []
    for shots in SHOTS:
        bank = []
        for i in concept_ids:
            reference = manifest["support"][canonical[i]]
            subsequent = support_rows[i][:shots-1]
            rows = [reference, *(gallery_rows[j] for j in subsequent)]
            features = np.vstack((data["support"][canonical[i]], data["gallery"][subsequent]))
            excluded = frozenset(row["sha256"] for row in rows)
            name = alias(i)
            bank.append(Concept(name, (name,), "", features, excluded, excluded))
        engine = SearchEngine(gallery, bank)
        for concept in bank:
            resolved, _ = route_query(alias_prompt(concept.name), engine.concepts, engine.aliases)
            if len(resolved)!=1 or resolved[0] is not concept:
                raise ValueError("An enrollment update changed the explicit alias route")
        eligible = np.ones(len(gallery_rows), dtype=bool)
        eligible[engine.excluded] = False
        histories.append(bank)
        masks.append(eligible)
    if not masks[0].all():
        raise ValueError("The initial canonical references overlap the core gallery")
    return histories, masks


def query_vectors(texts, support, weight):
    return np.stack([scoring_query(text, (item,), "blend", weight) for text,item in zip(texts,support)])


def choose_weight(text, supports, gallery, label):
    eligible = np.ones(gallery.shape[0], dtype=bool)
    counts = label.sum(axis=1)
    if not all(counts):
        raise ValueError("The protected development pool needs a positive per identity")
    weights = {}
    for weight in BLEND_WEIGHTS:
        values = []
        for support in supports:
            scores = query_vectors(text, support, weight) @ gallery.T
            ranking = np.argsort(-scores, axis=1, kind="stable")
            values.extend(measures(order, relevance, eligible, count)[0]
                          for order,relevance,count in zip(ranking,label,counts))
        weights[weight] = float(np.mean(values))
    return max(weights, key=weights.get), weights


def contrast(left, right):
    result = {}
    for i,label in enumerate(METRIC_NAMES):
        delta = left[:,i]-right[:,i]
        result[label] = {"mean_ci95": paired_ap(left[:,i:i+1], right[:,i:i+1]),
                         "p10": float(np.quantile(delta,.1)),
                         "identities_decreased": int(np.count_nonzero(delta < -1.e-12))}
    return result


def rank_batch(vectors, catalog, start, end):
    scores = (vectors[start:end] @ catalog.T).cpu().numpy()
    return np.argsort(-scores, axis=1, kind="stable").astype(np.int32)


def score_queries(vectors, catalog, masks, protected, positives, sizes):
    results = [{name: np.zeros((len(positives),len(METRIC_NAMES))) for name in SCENARIOS} for _ in SHOTS]
    available = [np.pad(mask, (0, sizes[1]-sizes[0]), constant_values=True) for mask in masks]
    protected_full = np.pad(protected, (0, sizes[1]-sizes[0]), constant_values=True)
    core_mask = np.arange(sizes[1]) < sizes[0]
    device_vectors = [torch.from_numpy(q).to(catalog.device) for q in vectors]
    for start in range(0, len(positives), QUERY_BATCH):
        end = min(start+QUERY_BATCH, len(positives))
        baseline = None
        for step, indexed in enumerate(device_vectors):
            order = rank_batch(indexed, catalog, start, end)
            if step == 0:
                baseline = order
            for i, (before, after) in enumerate(zip(baseline,order), start=start):
                relevant = np.zeros(sizes[1], dtype=bool)
                relevant[positives[i]] = True
                initial = int(np.count_nonzero(relevant & available[0]))
                independent = int(np.count_nonzero(relevant & protected_full))
                if initial == 0 or independent == 0:
                    raise ValueError("Every streamed identity needs independent positives")
                base = results[0]
                if step == 0:
                    base["start_core"][i] = measures(before, relevant, core_mask, initial)
                    base["start_expanded"][i] = measures(before, relevant, available[0], initial)
                    base["protected_one"][i] = measures(before, relevant, protected_full, independent)
                stage = results[step]
                for name in ("start_core", "start_expanded", "protected_one"):
                    stage[name][i] = base[name][i]
                stage["expanded_mask_only"][i] = measures(before, relevant, available[step], initial)
                stage["expanded_mask_and_update"][i] = measures(after, relevant, available[step], initial)
                stage["protected_updated"][i] = measures(after, relevant, protected_full, independent)
    return results


def run_model(data, manifest, canonical, development, partition, positives, catalog):
    identities, protected_indices, picked = partition
    if set(identities) != set(picked):
        raise ValueError("The enrichment split and its proposed support bank differ")
    banks, masks = enrollment(data, manifest, canonical, identities, picked)
    protected = np.zeros(len(manifest["gallery"]), dtype=bool)
    protected[protected_indices] = True
    if not np.array_equal(protected,masks[-1]):
        raise ValueError("The final mask must match the pre-reserved evaluation gallery")
    dev = [i for i,key in enumerate(identities) if key in development]
    test = [i for i,key in enumerate(identities) if key not in development]
    output = {"development_identities": [manifest["concepts"][identities[i]] for i in dev],
              "test_identities": [manifest["concepts"][identities[i]] for i in test],
              "eligible_core_gallery_by_shot": {str(k):int(m.sum()) for k,m in zip(SHOTS,masks)}, "queries": {}}
    for mode in QUERY_MODES:
        texts = data[mode][identities]
        dev_truth = np.array([np.isin(protected_indices, positives[identities[i]]) for i in dev])
        weight, grid = choose_weight(texts[dev], [[bank[i].support for i in dev] for bank in banks],
                                     data["gallery"][protected_indices], dev_truth)
        vectors = [query_vectors(texts[test], [bank[i].support for i in test], weight) for bank in banks]
        scores = score_queries(vectors, catalog, masks, protected, [positives[identities[i]] for i in test],
                               (len(protected),len(catalog)))
        stages = {}
        for shots, result in zip(SHOTS,scores):
            named = {"catalog_growth": ("start_expanded", "start_core"),
                     "support_withdrawal": ("expanded_mask_only", "start_expanded"),
                     "centroid_update": ("expanded_mask_and_update", "expanded_mask_only"),
                     "total_from_start": ("expanded_mask_and_update", "start_core"),
                     "joint_at_fixed_scale": ("expanded_mask_and_update", "start_expanded"),
                     "fixed_protected_gallery_update": ("protected_updated", "protected_one")}
            stages[str(shots)] = {"means": {key:matrix.mean(axis=0).tolist() for key,matrix in result.items()},
                                  "contrasts": {k:contrast(result[a], result[b]) for k,(a,b) in named.items()},
                                  "per_identity": {key:matrix.tolist() for key,matrix in result.items()}}
        output["queries"][mode] = {"fixed_weight": weight, "protected_core_development_mean_ap": grid, "stages": stages}
        print(mode, weight, stages["5"]["means"], flush=True)
    return output


def source_draws(manifest, canonical, positives):
    core_hashes = {row["sha256"] for row in manifest["gallery"]}
    external = defaultdict(dict)
    for index,item in enumerate(manifest["support"]):
        if item["sha256"] not in core_hashes:
            external[item["concept"]].setdefault(item["sha256"], index)
    alternatives = {}
    for i,name in enumerate(manifest["concepts"]):
        original = manifest["support"][canonical[i]]["sha256"]
        refs = [index for key,index in external[name].items() if key != original]
        if original not in core_hashes and refs and len(positives[i]) >= 2:
            alternatives[i] = refs
    identities = sorted(alternatives)
    episodes = []
    for seed in SOURCE_DRAWS:
        rng = np.random.default_rng(seed)
        copies = [int(rng.choice(positives[i])) for i in identities]
        revision = [int(rng.choice(alternatives[i])) for i in identities]
        episodes.append({"seed":seed, "external_support_indices":revision, "catalog_support_indices":copies})
    return identities, episodes


def source_comparison(data, manifest, canonical, development, positives, catalog, model):
    identities, draws = source_draws(manifest,canonical,positives)
    test_positions = [j for j,i in enumerate(identities) if i not in development]
    test = [identities[j] for j in test_positions]
    anchors = data["support"][canonical[test]]
    full = np.ones(len(catalog),dtype=bool)
    names = ("one", "two_external", "two_external_shared_pool", "two_from_catalog")
    cases = []
    nearest_remaining = {key:[] for key in ("canonical", "external", "catalog")}
    for draw in draws:
        chosen = np.array(draw["catalog_support_indices"],dtype=int)
        withdrawn = {manifest["gallery"][i]["sha256"] for i in chosen}
        core_mask = full.copy()
        core_mask[:len(manifest["gallery"])] = [row["sha256"] not in withdrawn for row in manifest["gallery"]]
        external = data["support"][np.array(draw["external_support_indices"],dtype=int)[test_positions]]
        inside = data["gallery"][chosen[test_positions]]
        for j,i in enumerate(test):
            same_identity = np.array(positives[i],dtype=int)
            remaining = data["gallery"][same_identity[core_mask[same_identity]]]
            for key,reference in zip(nearest_remaining,(anchors[j],external[j],inside[j])):
                nearest_remaining[key].append(float((remaining @ reference).max()))
        cases.append((core_mask,np.stack((anchors,external),axis=1),np.stack((anchors,inside),axis=1)))
    output = {"all_identities": [manifest["concepts"][i] for i in identities],
              "test_identities": [manifest["concepts"][i] for i in test], "draws":draws, "queries":{},
              "same_identity_near_copy_screen": {"cosine_threshold":NEAR_COPY_COSINE,
                  "sources":{key:{"draw_identity_pairs":len(values),"maximum":max(values),
                                  "median":float(np.median(values)),"at_threshold":sum(v >= NEAR_COPY_COSINE for v in values)}
                             for key,values in nearest_remaining.items()}}}
    for mode in QUERY_MODES:
        texts = data[mode][test]
        weight = model["queries"][mode]["fixed_weight"]
        first = torch.from_numpy(query_vectors(texts, anchors[:,None,:], weight)).to(catalog.device)
        pairs = [(mask,torch.from_numpy(query_vectors(texts, ext, weight)).to(catalog.device),
                  torch.from_numpy(query_vectors(texts, own, weight)).to(catalog.device)) for mask,ext,own in cases]
        measured = {key:np.zeros((len(draws),len(test),len(METRIC_NAMES))) for key in names}
        for start in range(0,len(test),QUERY_BATCH):
            stop = min(start+QUERY_BATCH,len(test))
            before = rank_batch(first,catalog,start,stop)
            for draw,(mask,external,inside) in enumerate(pairs):
                ext_rank = rank_batch(external,catalog,start,stop)
                own_rank = rank_batch(inside,catalog,start,stop)
                for i,(base,ext,own) in enumerate(zip(before,ext_rank,own_rank),start=start):
                    truth = np.zeros(len(catalog),dtype=bool)
                    truth[positives[test[i]]] = True
                    number = len(positives[test[i]])
                    for key,order,pool in zip(names,(base,ext,ext,own),(full,full,mask,mask)):
                        measured[key][draw,i] = measures(order,truth,pool,number)
        averages = {key:array.mean(axis=0) for key,array in measured.items()}
        comparisons = {"external_minus_one": ("two_external", "one"),
                       "catalog_minus_one": ("two_from_catalog", "one"),
                       "external_minus_catalog_live": ("two_external", "two_from_catalog"),
                       "external_minus_catalog_shared_pool": ("two_external_shared_pool", "two_from_catalog"),
                       "external_eligibility_effect": ("two_external", "two_external_shared_pool")}
        output["queries"][mode] = {"fixed_weight":weight, "means":{k:m.mean(axis=0).tolist() for k,m in averages.items()},
                                    "contrasts": {k:contrast(averages[a],averages[b]) for k,(a,b) in comparisons.items()},
                                    "per_identity":{k:m.tolist() for k,m in averages.items()}}
        print("two-shot",mode,len(test),output["queries"][mode]["means"],flush=True)
    return output


def main(replay=True):
    content = MANIFEST.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    manifest = json.loads(content)
    canonical, positives, development, _, partition = make_partitions(manifest)
    chunks = cached_common_prefix(load_state(fingerprint))
    if sum(c["image_count"] for c in chunks) != DISTRACTORS:
        raise ValueError("The replay requires the pinned 100,000-image distractor sample")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("highest")
    report = {"core_sha256": fingerprint, "distractor_sample_sha256": [c["sample_sha256"] for c in chunks],
              "distractor_images": DISTRACTORS, "metric_order": METRIC_NAMES, "device": str(device),
              "scope": "Replayed ingestion and support revision. The added historical distractors serve as negatives. Gallery-exclusion groups use exact image hashes.",
              "concon_chi_overlap": personalized_overlap(), "models": {}}
    if not replay:
        prior = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if any(prior[key] != report[key] for key in ("core_sha256", "distractor_sample_sha256")):
            raise ValueError("The cached replay comes from a different gallery")
        report["models"] = prior["models"]
    for name in CHECKPOINTS:
        with np.load(feature_path(name,fingerprint), allow_pickle=False) as saved:
            data = dict(saved)
        catalog = catalog_tensor(data, chunks, name, device)
        print(name, len(catalog), "catalog entries", flush=True)
        space = embedding_space(name)
        if replay:
            report["models"][name] = {"space": space, **run_model(data,manifest,canonical,development,partition,positives,catalog)}
        model = report["models"][name]
        if model["space"] != space:
            raise ValueError("The cached replay uses a different embedding space")
        model["two_shot_source_comparison"] = source_comparison(data,manifest,canonical,development,positives,catalog,model)
        del catalog
    pending = OUTPUT.with_suffix(".part")
    pending.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pending.replace(OUTPUT)


if __name__ == "__main__":
    with threadpool_limits(limits=1), torch.inference_mode():
        main()
