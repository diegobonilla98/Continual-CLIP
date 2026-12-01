import json
from collections import defaultdict
from datetime import date
from itertools import combinations
from math import fsum
from pathlib import Path

import numpy as np
from huggingface_hub import try_to_load_from_cache
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space, encode_images, encode_texts, load_model_and_processor
from research.cohort_review import digest, file_sha256, safe_media_path
from research.validate_cohort import MANIFEST_PATH, MIN_TEST_IDENTITIES, PRIMARY_QUERY_KIND, require, validate
from retrieval import ROUTER_VERSION, Concept, alias_index, mean_direction, open_image, route_query, score_catalog, top_indices


OUTPUT = Path(__file__).resolve().parent/"prospective_results.json"
CHECKPOINT_PROVENANCE = Path(__file__).with_name("prospective_checkpoint_provenance.json")
MEDIA_ROOT = Path("data/prospective_media")
EXPECTED_MANIFEST_SHA256 = ""
SCORE_CONFIRMATION = False
SHOTS = 5
SUBSET_SHOTS = (1, 2, 3)
METRICS = ("ap", "ndcg10", "recall10")
WEIGHTS = (.1,.25,.5,1.)
BETAS = (1.,5.5,15.)
TEXT_VARIANTS = ("requested","coarse","detailed")
MEMORY_METHODS = (("blend",5.5),*tuple(("kernel",beta) for beta in BETAS))
TEXT_BASELINES = tuple((view,"base",0.,5.5) for view in TEXT_VARIANTS)
MEMORY = (("requested","blend",0.,5.5),*tuple((view,method,weight,beta)
          for view in TEXT_VARIANTS for method,beta in MEMORY_METHODS for weight in WEIGHTS))
CONTROLS = (("coarse","residual",1.,5.5),("requested","centroid",1.,5.5))
GRID = (*TEXT_BASELINES,*MEMORY,*CONTROLS)
FIXED_NAME_BLEND = ("requested", "blend", .25, 5.5)
PRIMARY_MEMORY = tuple(policy for policy in MEMORY if policy[:2] == ("requested", "blend"))
SELECTION_AUDIT_POOLS = {
    "full_memory_grid": MEMORY,
    "name_blend_only": PRIMARY_MEMORY,
    "selected_text": TEXT_BASELINES,
    "selected_text_or_centroid": (*TEXT_BASELINES, CONTROLS[1]),
    "fixed_name_blend": (FIXED_NAME_BLEND,),
    "real_name_text": (TEXT_BASELINES[0],),
    "support_centroid": (CONTROLS[1],),
}


def verify_checkpoint_provenance(name, weights_revision, cutoff, record):
    require(record["pinned_weights_revision"] == weights_revision, f"The published weight lineage does not cover {name}")
    require(date.fromisoformat(record["earlier_release_date"]) <= date.fromisoformat(cutoff),
            f"The verified release of {name} follows the study cutoff")
    local = try_to_load_from_cache(name, "model.safetensors", revision=weights_revision)
    require(isinstance(local, str) and file_sha256(Path(local)) == record["pinned_weights_sha256"],
            f"The local weight bytes differ from the verified release lineage for {name}")


def asset_features(manifest, media_root, model, processor, batch_size=16):
    rows = [*manifest["support"],*manifest["gallery"]]
    embeddings = {}
    for start in range(0,len(rows),batch_size):
        images = []
        batch = rows[start:start+batch_size]
        for row in batch:
            path = safe_media_path(media_root,row["path"])
            require(file_sha256(path)==row["sha256"],f"Asset changed after annotation: {row['id']}")
            images.append(open_image(path))
        batch_features = encode_images(model,processor,images).cpu().numpy()
        embeddings.update((row["id"],feature) for row,feature in zip(batch,batch_features))
    return embeddings


def support_bank(manifest, embeddings):
    refs = defaultdict(dict)
    for asset in sorted(manifest["support"],key=lambda row:row["sha256"]):
        refs[asset["concepts"][0]].setdefault(asset["group"],asset["id"])
    banks = {}
    for concept in manifest["concepts"]:
        key = concept["id"]
        chosen = list(refs[key].values())[:SHOTS]
        features = np.stack([embeddings[identifier] for identifier in chosen])
        aliases = tuple(dict.fromkeys((concept["name"],*concept.get("aliases",[]))))
        banks[key] = Concept(key, aliases, "", features, frozenset(chosen), frozenset(list(refs[key])[:SHOTS]),
                             tuple(concept.get("excluded_aliases", ())))
    return banks


def relevance_metrics(scores, grades):
    order = np.argsort(-scores,kind="stable")
    positives = grades[order]>=2
    total = int(positives.sum())
    if total==0:
        return None
    retrieved = np.flatnonzero(positives)+1
    precision = np.arange(1,total+1)/retrieved
    gains = 2.0**grades-1.
    weights = 1/np.log2(np.arange(2,2+min(10,len(grades))))
    ideal = np.sort(gains)[::-1][:10]@weights
    return {"ap":float(precision.mean()),"ndcg10":float(gains[order[:10]]@weights/ideal),
            "recall10":float((retrieved<=10).mean())}


def matched_capture_pairs(candidates, grades, gallery, control_ids):
    positives = defaultdict(list)
    controls = defaultdict(list)
    for index, (identifier, grade) in enumerate(zip(candidates, grades)):
        photo = gallery[identifier]
        if grade >= 2:
            positives[photo["group"]].append(index)
        elif grade == 0 and photo.get("control_id") in control_ids:
            controls[photo["group"]].append(index)
    return tuple((p, n) for group in sorted(positives.keys() & controls.keys())
                 for p in positives[group] for n in controls[group])


def cases(manifest, split, bank, images, language):
    partition = {c["id"]:c for c in manifest["concepts"] if c["partition"]==split}
    gallery = {row["id"]: row for row in manifest["gallery"] if row["partition"] == split}
    development = {c["id"]:c for c in manifest["concepts"] if c["partition"]=="development"}
    by_family = defaultdict(list)
    for key,record in development.items():
        by_family[record["family"]].append(key)
    centroids = {key:mean_direction(bank[key].support) for key in bank}
    usable = [bank[key] for key in sorted(partition)]
    output = []
    cached_pools = {}
    for query in manifest["queries"]:
        if query["partition"]!=split:
            continue
        locked = query["model_text"]
        matches,_ = route_query(locked["requested"],usable)
        ids = tuple(x.name for x in matches)
        candidates = tuple(sorted(query["relevance"]))
        if candidates not in cached_pools:
            cached_pools[candidates] = np.stack([images[i] for i in candidates])
        residuals = []
        substitutions = []
        unavailable = set(ids)|set(query["concepts"])
        for key in ids:
            anchors = [centroids[c] for c in by_family[partition[key]["family"]] if c != key and np.any(centroids[c])]
            if anchors and np.any(centroids[key]):
                residuals.append(centroids[key]-np.stack(anchors).mean(axis=0))
            wrong = sorted((c for c in partition if c not in unavailable),key=lambda c:(partition[c]["family"]!=partition[key]["family"],c))
            if wrong:
                substitutions.append(bank[wrong[0]].support)
                unavailable.add(wrong[0])
        families = tuple(sorted({partition[c]["family"] for c in query["concepts"]}))
        grades = np.array([query["relevance"][i] for i in candidates])
        controls = set(partition[query["concepts"][0]].get("matched_control_ids", ())) if query["kind"] == PRIMARY_QUERY_KIND else set()
        pairs = matched_capture_pairs(candidates, grades, gallery, controls) if controls else ()
        output.append(dict(id=query["id"],kind=query["kind"],families=families,expected=query["concepts"],actual=ids,
                           support=tuple(c.support for c in matches),residuals=tuple(residuals),wrong_support=tuple(substitutions),
                           requested=locked["requested"],candidates=candidates,vectors=cached_pools[candidates],grades=grades,matched_capture_pairs=pairs,
                           texts={view:language[t] for view,t in locked.items()},pool=len(candidates)))
    return output


def case_metrics(row, policy, supports):
    view,method,weight,beta = policy
    residuals = row["residuals"]
    if method!="base" and not supports:
        scores = row["vectors"]@row["texts"]["requested"]
    elif method=="residual" and len(residuals)!=len(supports):
        scores = row["vectors"]@row["texts"][view]
    else:
        scores = score_catalog(row["vectors"],row["texts"][view],supports,method,weight,beta,residuals=residuals)
    metrics = relevance_metrics(scores, row["grades"])
    if row.get("matched_capture_pairs"):
        positive, control = np.asarray(row["matched_capture_pairs"]).T
        differences = scores[positive] - scores[control]
        metrics["matched_capture_accuracy"] = float(np.mean((differences > 0) + .5 * (differences == 0)))
    return metrics


def score_cases(rows, policy, control=None):
    metrics = {}
    for row in rows:
        supports = row["support"]
        if control=="wrong":
            if len(row["wrong_support"])!=len(supports):
                metrics[row["id"]] = None
                continue
            supports = row["wrong_support"]
        elif control=="one_shot":
            supports = tuple(s[:1] for s in supports)
        metrics[row["id"]] = case_metrics(row, policy, supports)
    return metrics


def sample_efficiency(rows, policy, measures, blocks):
    require(policy[1] in {"blend", "kernel"}, "Subset scoring requires a visual memory scoring rule")
    primary = [row for row in rows if row["kind"] == PRIMARY_QUERY_KIND and len(row["expected"]) == 1]
    by_query = {}
    reduced = {n: {} for n in SUBSET_SHOTS}
    for row in primary:
        key = row["id"]
        supports = row["support"]
        require(all(len(refs) == SHOTS for refs in supports), f"Expected {SHOTS} enrollment groups for routed query {key}")
        record = {}
        for n in SUBSET_SHOTS:
            if supports:
                trials = [case_metrics(row, policy, tuple(refs[list(indices)] for refs in supports))
                          for indices in combinations(range(SHOTS), n)]
                mean = {name: fsum(trial[name] for trial in trials) / len(trials) for name in trials[0]}
                ap = [trial["ap"] for trial in trials]
            else:
                trials = []
                mean = measures["memory"][key]
                ap = [mean["ap"]]
            reduced[n][key] = mean
            record[str(n)] = {"reference_subsets": len(trials), "routed": bool(supports),
                              "ap_min": min(ap), "ap_max": max(ap), "mean": mean}
        by_query[key] = record
    zero = identity_means(primary, measures["requested_text"], "ap")
    strongest_text = identity_means(primary, measures["strongest_text"], "ap")
    by_shot = {n: identity_means(primary, values, "ap") for n, values in reduced.items()}
    by_shot[0] = zero
    by_shot[SHOTS] = identity_means(primary, measures["memory"], "ap")
    return reduced[1], {
        "policy": policy,
        "identities": len(zero),
        "by_shot": {str(n): {"macro_ap": float(np.mean(list(scores.values()))),
                             "paired_minus_zero": paired_interval(scores, zero, blocks=blocks),
                             "paired_minus_strongest_text": paired_interval(scores, strongest_text, blocks=blocks)}
                    for n, scores in sorted(by_shot.items())},
        "subsets_by_primary_query": by_query,
    }


def reference_license_sensitivity(manifest, rows, bank, images, policy, full_scores):
    restricted = {asset["id"] for asset in manifest["support"] if asset["license"].upper().startswith("CC BY-NC")}
    if not restricted:
        return {}
    affected = {key: tuple(sorted(concept.support_ids)) for key, concept in bank.items()
                if not restricted.isdisjoint(concept.support_ids)}
    by_query = {}
    for row in rows:
        if row["kind"] != PRIMARY_QUERY_KIND or len(row["expected"]) != 1 or row["expected"][0] not in affected:
            continue
        key, = row["expected"]
        refs = affected[key]
        retained = tuple(asset for asset in refs if asset not in restricted)

        def score_subset(subset):
            supports = tuple(np.stack([images[asset] for asset in subset]) if active == key else support
                             for active, support in zip(row["actual"], row["support"]) if active != key or subset)
            return case_metrics(row, policy, supports)["ap"]

        alternatives = list(combinations(refs, len(retained)))
        by_query[row["id"]] = {
            "identity": key, "routed": key in row["actual"], "retained_support_ids": list(retained),
            "excluded_support_ids": sorted(set(refs) - set(retained)), "shots": len(retained),
            "full_reference_ap": full_scores[row["id"]]["ap"], "filtered_reference_ap": score_subset(retained),
            "same_shot_subset_count": len(alternatives),
            "same_shot_mean_ap": fsum(score_subset(subset) for subset in alternatives) / len(alternatives),
        }
    return by_query


def identity_means(rows, metrics, name):
    groups = defaultdict(list)
    for row in rows:
        if row["kind"]==PRIMARY_QUERY_KIND and len(row["expected"])==1 and metrics[row["id"]] is not None:
            groups[row["expected"][0]].append(metrics[row["id"]][name])
    return {key:float(np.mean(values)) for key,values in groups.items()}


def identity_capture_blocks(groups_by_identity):
    parents = {key: key for key in groups_by_identity}
    owners = {}

    def root(key):
        while parents[key] != key:
            key = parents[key]
        return key

    for key, groups in sorted(groups_by_identity.items()):
        for group in sorted(groups):
            previous = owners.setdefault(group, key)
            parents[root(key)] = root(previous)
    blocks = defaultdict(list)
    for key in sorted(parents):
        blocks[root(key)].append(key)
    return sorted(blocks.values())


def primary_capture_blocks(manifest, split):
    targets = {row["id"]: set(row.get("matched_control_ids", ())) for row in manifest["concepts"] if row["partition"] == split}
    gallery = {row["id"]: row for row in manifest["gallery"] if row["partition"] == split}
    memberships = {key: set() for key in targets}
    for row in manifest["support"]:
        if row["partition"] == split:
            memberships[row["concepts"][0]].add(row["group"])
    for query in manifest["queries"]:
        if query["partition"] != split or query["kind"] != PRIMARY_QUERY_KIND:
            continue
        key, = query["concepts"]
        memberships[key].update(gallery[asset]["group"] for asset, grade in query["relevance"].items()
                                if grade >= 2 or gallery[asset].get("control_id") in targets[key])
    return identity_capture_blocks(memberships)


def paired_interval(first, second, seed=7151, blocks=None):
    require(bool(first) and set(first)==set(second),"The primary comparisons need the same nonempty concept set")
    blocks = [[key] for key in sorted(first)] if blocks is None else blocks
    require(all(blocks) and sorted(key for block in blocks for key in block)==sorted(first),
            "Capture blocks must cover the comparison identities exactly once")
    deltas = np.array([sum(first[key]-second[key] for key in block) for block in blocks])
    sizes = np.array([len(block) for block in blocks])
    mean = float(deltas.sum()/sizes.sum())
    if len(blocks)==1:
        return [mean,None,None]
    draws = np.random.default_rng(seed).integers(len(blocks),size=(5000,len(blocks)))
    resamples = deltas[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return [mean,*np.quantile(resamples,[.025,.975]).tolist()]


def enrollment_batches(manifest, split, bank):
    assets = {row["id"]: row for row in manifest["support"]}
    by_date = defaultdict(list)
    for row in manifest["concepts"]:
        if row["partition"] != split:
            continue
        key = row["id"]
        references = [assets[name] for name in bank[key].support_ids]
        require(len(references) == SHOTS, f"The enrollment replay requires {SHOTS} references for {key}")
        latest = [ref["captured"] if "captured" in ref else ref["capture_window"]["latest"] for ref in references]
        by_date[max(row["first_available"], *latest)].append(key)
    return [(day, sorted(keys)) for day, keys in sorted(by_date.items())]


def enrollment_routes(batches, bank, requests):
    added = set()
    snapshots = [{"day": None, "added": [], "bank_size": 0, "routes": {key: () for key in requests}}]
    for day, keys in batches:
        added.update(keys)
        concepts = [bank[key] for key in sorted(added)]
        index = alias_index(concepts)
        routes = {key: tuple(match.name for match in route_query(query, concepts, index)[0]) for key, query in requests.items()}
        snapshots.append({"day": day, "added": keys, "bank_size": len(added), "routes": routes})
    return snapshots


def retention_trace(row, routes, policy, bank, ready):
    cache = {}
    history = []
    view, method, weight, beta = policy
    for active in routes:
        if active not in cache:
            references = tuple(bank[key].support for key in active)
            values = score_catalog(row["vectors"], row["texts"][view], references, method, weight, beta)
            cache[active] = {"route": active, "metrics": relevance_metrics(values, row["grades"]),
                             "top10": [row["candidates"][i] for i in top_indices(values, 10)]}
        history.append(cache[active])
    baseline = history[ready]
    after = history[ready + 1:]
    final = history[-1]
    deltas = {}
    if baseline["metrics"] is not None and after:
        for name in ("ap", "ndcg10"):
            initial = baseline["metrics"][name]
            later = [state["metrics"][name] for state in after]
            deltas[name] = {"at_enrollment": initial, "final": later[-1], "worst_after_enrollment": min(later),
                            "peak_since_enrollment": max(initial, *later)}
    expected = set(row["expected"])
    exact = [set(state["route"]) == expected for state in history[ready:]]
    return {"kind": row["kind"], "expected": row["expected"], "ready_step": ready,
            "unexpected_route_before_ready": any(set(active) - expected for active in routes[:ready]),
            "correct_at_ready": exact[0], "ever_incorrect_after_ready": not all(exact),
            "lost_correct_route_after_ready": any(before and not after for before, after in zip(exact, exact[1:])),
            "top10_changed_after_ready": any(state["top10"] != baseline["top10"] for state in after),
            "final_top10_changed": final["top10"] != baseline["top10"], "deltas": deltas, "history": history}


def retention_summary(rows, traces, blocks):
    by_identity = {name: defaultdict(list) for name in ("initial", "final", "worst_delta", "peak_delta")}
    for row in rows:
        ndcg = traces[row["id"]]["deltas"].get("ndcg10")
        if row["kind"] == PRIMARY_QUERY_KIND and ndcg:
            key, = row["expected"]
            by_identity["initial"][key].append(ndcg["at_enrollment"])
            by_identity["final"][key].append(ndcg["final"])
            by_identity["worst_delta"][key].append(ndcg["worst_after_enrollment"] - ndcg["at_enrollment"])
            by_identity["peak_delta"][key].append(ndcg["final"] - ndcg["peak_since_enrollment"])
    means = {name: {key: fsum(values) / len(values) for key, values in values_by_identity.items()}
             for name, values_by_identity in by_identity.items()}
    ids = set(means["initial"])
    retained_blocks = [sorted(ids.intersection(block)) for block in blocks if not ids.isdisjoint(block)]
    drops = sorted(means["final"][key] - means["initial"][key] for key in ids)
    tail = drops[:max(1, (len(drops) + 9) // 10)]
    return {"primary_identities_with_later_enrollment": len(ids), "primary_capture_blocks": retained_blocks,
            "final_minus_enrollment_ndcg10": paired_interval(means["final"], means["initial"], blocks=retained_blocks) if ids else None,
            "worst_decile_final_delta_ndcg10": fsum(tail) / len(tail) if tail else None, "identity_scores": means,
            "queries_losing_correct_route_after_ready": sum(t["lost_correct_route_after_ready"] for t in traces.values()),
            "queries_with_ranking_change_after_ready": sum(t["top10_changed_after_ready"] for t in traces.values()),
            "no_target_queries": sum(not t["expected"] for t in traces.values()),
            "no_target_ever_activated": sum(not t["expected"] and t["ever_incorrect_after_ready"] for t in traces.values())}


def evaluate_retention(manifest, split, rows, bank, selected, blocks):
    require(selected in PRIMARY_MEMORY, "The prospective replay uses the selected real-name blend policy")
    batches = enrollment_batches(manifest, split, bank)
    requests = {row["id"]: row["requested"] for row in rows}
    steps = enrollment_routes(batches, bank, requests)
    enrolled_at = {key: index for index, state in enumerate(steps) for key in state["added"]}
    policies = {"selected_blend": selected, "fixed_blend": FIXED_NAME_BLEND}
    reports = {}
    for name, policy in policies.items():
        traces = {}
        for row in rows:
            key = row["id"]
            routes = [state["routes"][key] for state in steps]
            require(routes[-1] == row["actual"], f"The complete replay bank changed the static route for {key}")
            ready = max((enrolled_at[identity] for identity in row["expected"]), default=0)
            traces[key] = retention_trace(row, routes, policy, bank, ready)
        reports[name] = {"policy": policy, "per_query": traces, **retention_summary(rows, traces, blocks)}
    return {"steps": [{key: state[key] for key in ("day", "added", "bank_size")} for state in steps], "policies": reports}


def summarize(rows, measures):
    summary = {"queries":len(rows),"routing_activations":sum(bool(row["actual"]) for row in rows),
               "exact_route_matches":sum(set(row["actual"])==set(row["expected"]) for row in rows),
               "matched_capture_pairs":sum(len(row["matched_capture_pairs"]) for row in rows),"metrics":{}}
    for name in ("memory","full_grid_memory","strongest_control","strongest_text","one_shot","wrong_memory"):
        per_query = measures[name]
        eligible = [per_query[r["id"]] for r in rows if per_query[r["id"]] is not None]
        same_capture = [p["matched_capture_accuracy"] for p in eligible if "matched_capture_accuracy" in p]
        summary["metrics"][name] = {"scored_queries":len(eligible),
            "matched_capture_accuracy":float(np.mean(same_capture)) if same_capture else None,
            **{metric:float(np.mean([p[metric] for p in eligible])) if eligible else None
               for metric in METRICS}}
    return summary


def audit_development_selection(scores, blocks):
    identities = sorted(set().union(*blocks))
    require(bool(identities) and all(blocks) and sorted(key for block in blocks for key in block) == identities,
            "Development capture blocks must cover every identity once")
    policies = {policy for candidates in SELECTION_AUDIT_POOLS.values() for policy in candidates}
    require(all(policy in scores and set(scores[policy]) == set(identities) for policy in policies),
            "Development selection audit requires the same identities for every audited policy")

    def choose(candidates, training):
        return max(candidates, key=lambda policy: fsum(scores[policy][key] for key in training) / len(training))

    selected = {name: choose(pool, identities) for name, pool in SELECTION_AUDIT_POOLS.items()}
    folds = []
    for withheld in blocks if len(blocks) > 1 else ():
        training = sorted(set(identities) - set(withheld))
        choices = {name: choose(pool, training) for name, pool in SELECTION_AUDIT_POOLS.items()}
        applied = {name: {key: scores[policy][key] for key in withheld} for name, policy in choices.items()}
        folds.append({"withheld_identities": withheld, "tuning_identities": training,
                      "selected": choices, "withheld_ap": applied})
    result = {}
    for name, policy in selected.items():
        fitted = fsum(scores[policy].values()) / len(identities)
        heldout = (fsum(score for fold in folds for score in fold["withheld_ap"][name].values()) / len(identities)) if folds else None
        result[name] = {"policies": len(SELECTION_AUDIT_POOLS[name]), "all_development_choice": policy,
                        "fitted_macro_ap": fitted, "withheld_macro_ap": heldout,
                        "fitted_minus_withheld_ap": fitted - heldout if heldout is not None else None,
                        "distinct_choices": len({fold["selected"][name] for fold in folds})}
    return {"identities": len(identities), "capture_blocks": blocks, "selectors": result, "folds": folds}


def evaluate_partitions(manifest, bank, images, language, score_confirmation):
    dev = cases(manifest,"development",bank,images,language)
    development_scores = {policy: identity_means(dev,score_cases(dev,policy),"ap") for policy in GRID}
    require(bool(development_scores[TEXT_BASELINES[0]]),"Development requires a judged real-name identity query")
    validation = {policy: float(np.mean(list(scores.values()))) for policy, scores in development_scores.items()}
    select = lambda candidates: max(candidates,key=validation.__getitem__)
    chosen = {"memory":select(PRIMARY_MEMORY),"full_grid_memory":select(MEMORY),
              "strongest_text":select(TEXT_BASELINES),"strongest_control":select((*TEXT_BASELINES,*CONTROLS)),
              "centroid":CONTROLS[1],"residual":CONTROLS[0],
              "requested_text":TEXT_BASELINES[0]}
    result = {"selected":chosen,"development":[{"policy":p,"macro_ap":s} for p,s in validation.items()],
              "development_selection_audit": audit_development_selection(development_scores, primary_capture_blocks(manifest, "development")),
              "evaluation":{}}
    splits = ["test"]
    if score_confirmation:
        splits.append("confirmation")
    for split in splits:
        rows = cases(manifest,split,bank,images,language)
        require(bool(rows),f"Scoring requested for partition {split} without locked queries")
        measures = {name:score_cases(rows,policy) for name,policy in chosen.items()}
        measures["wrong_memory"] = score_cases(rows,chosen["memory"],control="wrong")
        measures["one_shot"] = score_cases(rows,chosen["memory"],control="one_shot")
        blocks = primary_capture_blocks(manifest,split)
        primary_one_shot, shot_curve = sample_efficiency(rows, chosen["memory"], measures, blocks)
        measures["one_shot"].update(primary_one_shot)
        groups = {name:identity_means(rows,data,"ap") for name,data in measures.items()}
        details = [{key:row[key] for key in ("id","kind","families","expected","actual","pool")} |
                   {"matched_capture_pairs":len(row["matched_capture_pairs"]),
                    "scores":{name:data[row["id"]] for name,data in measures.items()}} for row in rows]
        no_target = [row for row in rows if not row["expected"]]
        by_kind = defaultdict(list)
        by_family = defaultdict(list)
        for row in rows:
            by_kind[row["kind"]].append(row)
            for family in row["families"]:
                by_family[family].append(row)
        result["evaluation"][split] = {
            "per_query":details,"macro_ap":{name:float(np.mean(list(scores.values()))) if scores else None for name,scores in groups.items()},
            "macro_ap_identities":{name:len(scores) for name,scores in groups.items()},
            "by_query_type":{kind:summarize(group,measures) for kind,group in by_kind.items()},
            "by_family":{family:summarize(group,measures) for family,group in by_family.items()},
            "primary_capture_blocks":blocks,
            "sample_efficiency":shot_curve,
            "reference_license_sensitivity":reference_license_sensitivity(manifest, rows, bank, images, chosen["memory"],
                                                                           measures["memory"]),
            "enrollment_retention":evaluate_retention(manifest, split, rows, bank, chosen["memory"], blocks),
            "paired_memory_minus_strongest_control":paired_interval(groups["memory"],groups["strongest_control"],blocks=blocks),
            "paired_full_grid_memory_minus_primary":paired_interval(groups["full_grid_memory"],groups["memory"],blocks=blocks),
            "paired_five_minus_one":paired_interval(groups["memory"],groups["one_shot"],blocks=blocks),
            "paired_memory_minus_text":paired_interval(groups["memory"],groups["strongest_text"],blocks=blocks),
            "paired_memory_minus_centroid":paired_interval(groups["memory"],groups["centroid"],blocks=blocks),
            "paired_memory_minus_residual":paired_interval(groups["memory"],groups["residual"],blocks=blocks),
            "false_activation_count":sum(bool(row["actual"]) for row in no_target),"no_target_queries":len(no_target),
        }
    return result


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    require(manifest["schema"]==2,"The prospective experiment requires independent raw judgments")
    require(manifest.get("study_stage", "prospective")=="prospective","A single review wave cannot supply the publication study")
    validate(manifest)
    test = [row for row in manifest["concepts"] if row["partition"]=="test"]
    require(len(test)>=MIN_TEST_IDENTITIES and len({row["family"] for row in test})>=2,
            "The registered held-out endpoint requires at least 30 test identities from multiple families")
    manifest_hash = digest(manifest)
    require(manifest_hash==EXPECTED_MANIFEST_SHA256,"Set the locked review manifest SHA-256 before running prospective retrieval")
    provenance = json.loads(CHECKPOINT_PROVENANCE.read_bytes())
    require(provenance["schema"] == 1 and provenance["models"].keys() == CHECKPOINTS.keys(),
            "The trained weights need one public-release provenance record per backbone")
    allowed = {"development","test","confirmation"} if SCORE_CONFIRMATION else {"development","test"}
    model_manifest = {**manifest,**{key:[row for row in manifest[key] if row["partition"] in allowed]
                                  for key in ("support","gallery","concepts","queries")}}
    output = {"manifest_sha256":manifest_hash,"router_version":ROUTER_VERSION,
              "checkpoint_provenance_sha256":digest(provenance),
              "primary":"real-name single-entity macro AP: requested text blended with the support centroid against the dev-selected strongest eligible control",
              "confirmation_scored":SCORE_CONFIRMATION,"shots":SHOTS,"models":{}}
    for name in CHECKPOINTS:
        model,processor,_ = load_model_and_processor(name)
        space = embedding_space(name)
        checkpoint = provenance["models"][name]
        verify_checkpoint_provenance(name, space["weights_revision"], manifest["checkpoint_cutoff"], checkpoint)
        images = asset_features(model_manifest,MEDIA_ROOT,model,processor)
        bank = support_bank(model_manifest,images)
        prompts = sorted({value for row in model_manifest["queries"] for value in row["model_text"].values()})
        language = dict(zip(prompts,encode_texts(model,processor,prompts).cpu().numpy()))
        output["models"][name] = {"space":space,"weight_provenance":checkpoint,
                                  "scores":evaluate_partitions(model_manifest,bank,images,language,SCORE_CONFIRMATION)}
        del model
    OUTPUT.write_text(json.dumps(output,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
