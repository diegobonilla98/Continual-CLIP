import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from research.emerging_concepts.cache import PROMPTS, ROOT
from research.emerging_concepts.score import apply_rule, folds, profile, rule
from research.partition_rules.boards import digest, save_json
from retrieval import Concept, alias_index, route_query, unit


def top(scores, valid):
    indices = np.flatnonzero(valid)
    return indices[np.argsort(-scores[indices], kind="stable")]


def average_precision(order, positives):
    positions = np.flatnonzero(np.isin(order, positives)) + 1
    return float((np.arange(1, len(positions) + 1) / positions).sum() / len(positives))


def replay(manifest, cache, legacy):
    ids = {key: i for i, key in enumerate(manifest["assets"])}
    cases = sorted(manifest["cases"], key=lambda c: (c["concept"]["first_available"], c["concept"]["id"]))
    pool = cache["pooled"][:, 0]
    prompts = dict(zip(cache["prompts"], cache["text"]))
    text = np.array([prompts[p] for p in PROMPTS])
    directions = unit(text[::2] - text[1::2])
    active = []
    chosen = []
    used = set()
    group_members = {}
    internal_gallery = np.zeros(len(ids), dtype=bool)
    for case in cases:
        for r in case["support"] + case["gallery"]:
            group_members.setdefault(r["group"], set()).add(ids[r["id"]])
        for r in case["gallery"]:
            internal_gallery[ids[r["id"]]] = True
        enrolled = next(folds(case, ids), None)
        if enrolled is None:
            continue
        chosen.append((case, enrolled))
        used.update(r["group"] for r in case["support"] if ids[r["id"]] in enrolled[0])
        used.add(enrolled[-1])
    protected = internal_gallery.copy()
    for group in used:
        protected[list(group_members[group])] = False
    known_rules = []
    positives = []
    centroids = []
    removals = []
    for i, (case, enrolled) in enumerate(chosen):
        support, rival, _, _, _, group = enrolled
        case_groups = {r["group"] for r in case["support"] if ids[r["id"]] in support} | {group}
        key = case["concept"]["id"]
        alias = f"concept {i + 700}"
        active.append(Concept(case["concept"]["name"], (case["concept"]["name"], alias), "", pool[support],
                              frozenset(str(item) for item in support), frozenset(case_groups)))
        y = [ids[r["id"]] for r in case["gallery"] if key in r["concepts"]]
        positives.append(np.array(y))
        property_profiles = profile(pool @ directions.T)
        learned = rule(property_profiles, support, rival)
        known_rules.append(learned)
        center = unit(pool[support].mean(axis=0))
        centroids.append(center)
        removals.append(set.union(*(group_members[g] for g in case_groups)))
    scores = np.stack([apply_rule(profile(pool @ directions.T), learned)[0] for learned in known_rules])
    distances = pool @ np.stack(centroids).T
    legacy_images = unit(legacy["images"])
    legacy_text = unit(legacy["species_text"])
    old_scores = legacy_images @ legacy_text.T
    legacy_profiles = profile(legacy_images @ directions.T)
    legacy_new_scores = np.stack([apply_rule(legacy_profiles, learned)[0] for learned in known_rules], axis=1)
    legacy_new_cosine = legacy_images @ np.stack(centroids).T
    rng = np.random.default_rng(81529)
    orders = [np.arange(len(active)), *[rng.permutation(len(active)) for _ in range(9)]]
    stream = []
    for ordering in orders:
        available = internal_gallery.copy()
        routes = []
        prior_ranks = {}
        prior_dynamic = {}
        fixed_changes = lost_routes = rank_losses = regressions = 0
        displaced = lost_competition = competed = 0
        for step, i in enumerate(ordering):
            routes.append(active[i])
            available[list(removals[i])] = False
            router = alias_index(routes)
            for old in ordering[:step + 1]:
                concept = active[old]
                probe = f"a photo of {concept.aliases[1]}"
                found, _ = route_query(probe, routes, router)
                resolved = len(found) == 1 and found[0] is concept
                chosen_score = scores[old] if resolved else np.zeros(len(ids))
                lost_routes += int(not resolved)
                now = top(chosen_score, protected)
                dynamic = top(chosen_score, available)
                ap = average_precision(dynamic, positives[old])
                if old in prior_ranks:
                    fixed_changes += int(not np.array_equal(now, prior_ranks[old]))
                    previous = prior_dynamic[old]
                    rank_losses += int(ap < previous[0] - 1.e-10)
                    regressions += int(previous[1] > np.isin(positives[old], dynamic).sum())
                    surviving = positives[old][protected[positives[old]]]
                    if len(surviving):
                        before = distances[surviving][:, ordering[:step]]
                        after = distances[surviving][:, ordering[:step + 1]]
                        prior_winner = ordering[:step][before.argmax(axis=1)]
                        after_winner = ordering[:step + 1][after.argmax(axis=1)]
                        displaced += int((prior_winner != after_winner).sum())
                        lost_competition += int(((prior_winner == old) & (after_winner != old)).sum())
                        competed += len(surviving)
                prior_ranks[old] = now
                prior_dynamic[old] = (ap, np.isin(positives[old], dynamic).sum())
        stream.append({"fixed_rank_changes": fixed_changes, "dynamic_ap_losses": rank_losses,
                       "relevance_withdrawal_events": regressions, "invented_alias_failures": lost_routes,
                       "competitive_winner_changes": displaced, "previously_correct_identity_lost": lost_competition,
                       "competitive_old_positive_decisions": competed})
    route_index = alias_index(active)
    real = [any(member is c for member in route_query(c.aliases[0], active, route_index)[0]) for c in active]
    ordinary = [route_query(q, active, route_index)[0] for q in
                ("a photo of a bird", "a person outdoors", "a city bus", "a handheld console", "a smartphone on a table")]
    neutral_before = np.argsort(-old_scores.T, axis=1, kind="stable")
    neutral_after = np.argsort(-(legacy_images @ legacy_text.T).T, axis=1, kind="stable")
    stacked = np.concatenate((old_scores, legacy_new_cosine), axis=1)
    forced = (stacked.argmax(axis=1) >= old_scores.shape[1]).mean()
    arrival = [i for i in range(len(active)) if len(positives[i])]
    old_initial = float(np.mean([average_precision(top(scores[i], internal_gallery), positives[i]) for i in arrival]))
    final_eligible = internal_gallery.copy()
    final_eligible[list(set.union(*removals))] = False
    return {"registrations": len(active), "orders": stream, "canonical_names_resolved": sum(real),
            "ordinary_probe_false_routes": sum(bool(r) for r in ordinary), "ordinary_probes": len(ordinary),
            "protected_catalog_size": int(protected.sum()), "full_catalog_size": int(internal_gallery.sum()),
            "true_relevant_withdrawn": sum(int((~final_eligible[positives[i]]).sum()) for i in arrival),
            "true_relevant_total": sum(len(positives[i]) for i in arrival),
            "full_catalog_pre_withdrawal_map": old_initial,
            "full_catalog_after_all_withdrawals_map": float(np.mean([average_precision(top(scores[i], final_eligible), positives[i]) for i in arrival])),
            "legacy_species_unchanged_rankings": int(np.all(neutral_before == neutral_after, axis=1).sum()),
            "legacy_species_query_count": len(legacy_text), "legacy_images": len(legacy_images),
            "legacy_image_false_accept_any_unscoped_rule": float((legacy_new_scores.max(axis=1) > 0).mean()),
            "legacy_image_promoted_to_product_by_unscoped_raw_cosine": float(forced),
            "per_rule_budget": {"selected_directions": 3, "folds_one_chronological_registration_each": True},
            "timing": timing(pool, directions, known_rules)}


def timing(pool, directions, rules):
    gallery = np.tile(pool, (int(np.ceil(100000 / len(pool))), 1))[:100000]
    rng = np.random.default_rng(49501)
    trials = {"baseline": [], "property": []}
    for i in range(43):
        learned = rules[i % len(rules)]
        indices = np.array(learned[0], dtype=int)
        anchors = directions[indices % len(directions)] * np.where(indices < len(directions), 1., -1.)[:, None]
        anchors = np.ascontiguousarray(anchors.T, dtype=np.float32)
        for variant in rng.permutation(list(trials)):
            began = time.perf_counter()
            score = gallery @ (pool[i] if variant == "baseline" else anchors)
            if variant == "property":
                score = np.clip((score - learned[1]) / np.maximum(learned[2], .015) - .5, -4., 4.).mean(axis=1)
            assert len(score) == len(gallery)
            if i >= 3:
                trials[variant].append((time.perf_counter() - began) * 1000)
    return {"gallery_rows_tiled": len(gallery), "single_cpu_thread": True,
            **{k: np.quantile(v, [.5, .95]).tolist() for k, v in trials.items()},
            "paired_added_ms_p50_p95": np.quantile(np.array(trials["property"]) - trials["baseline"], [.5, .95]).tolist()}


def main():
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    report = {"manifest": digest(manifest_path), "source": digest(ROOT / "retention.py"), "models": {}}
    for tag in ("clip", "siglip"):
        previous = Path(f"audit/features_{tag}.npz")
        with np.load(ROOT / f"{tag}_features.npz", allow_pickle=False) as cache, np.load(previous, allow_pickle=False) as legacy:
            report["models"][tag] = replay(manifest, dict(cache), dict(legacy))
        report["models"][tag]["legacy_feature_sha256"] = digest(previous)
        print(tag, {k: v for k, v in report["models"][tag].items() if k != "orders"}, flush=True)
    save_json(ROOT / "retention_results.json", report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
