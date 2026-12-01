import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from research.emerging_concepts.cache import ROOT as STAGED
from research.emerging_concepts.score import folds, groups, outcomes
from research.latent_interactions.encode import ROOT
from research.partition_rules.boards import digest, save_json
from retrieval import Concept, alias_index, route_query, unit


INPUT = Path(".artifacts/product_features")
DIMENSION = 32
HORIZONTAL = (np.array([0, 1, 3, 4, 6, 7]), np.array([1, 2, 4, 5, 7, 8]))
VERTICAL = (np.array([0, 1, 2, 3, 4, 5]), np.array([3, 4, 5, 6, 7, 8]))


def norm(vectors):
    flat = vectors.reshape(*vectors.shape[:2], -1)
    return flat / np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), 1.e-8)


def interactions(slots):
    centered = slots - slots.mean(axis=-2, keepdims=True)
    mats = [np.einsum("...nd,...ne->...de", centered[..., a, :], centered[..., b, :], optimize=True)
            for a, b in (HORIZONTAL, VERTICAL)]
    return np.stack(mats, axis=2)


def spaces(local, rng):
    basis = np.linalg.qr(rng.standard_normal((local.shape[-1], DIMENSION)), mode="reduced")[0].astype(np.float32)
    slots = local @ basis
    permutation = np.stack([rng.permutation(slots.shape[2]) for _ in slots])
    scrambled = np.take_along_axis(slots, permutation[:, None, :, None], axis=2)
    full = interactions(slots)
    unordered = slots - slots.mean(axis=-2, keepdims=True)
    unordered = np.einsum("...nd,...ne->...de", unordered, unordered)
    diag = np.diagonal(full, axis1=-1, axis2=-2)
    return {
        "operator": norm(full),
        "wrong_layout": norm(interactions(scrambled)),
        "diagonal_only": norm(diag),
        "unordered_moment": norm(unordered),
        "additive": norm(slots),
    }


def score_episodes(cases, index, pooled, local):
    rows = []
    for case in cases:
        clean5 = np.array([index[r["id"]] for r in case["support"]])
        past = []
        for selected, rival, gallery, y, same, group in folds(case, index):
            channels = {"global": pooled, **local}
            episode = {}
            for k, all_features in channels.items():
                positive = unit(all_features[selected, 0].mean(axis=0))
                contrast = unit(positive - all_features[rival, 0])
                for v, name in enumerate(("full", "gray", "occluded")):
                    values = all_features[gallery, v]
                    episode[f"{k}_{name}_centroid"] = outcomes(values @ positive, y, same)
                    episode[f"{k}_{name}_contrast"] = outcomes(values @ contrast, y, same)
            episode["global_centroid5"] = outcomes(pooled[gallery, 0] @ unit(pooled[clean5, 0].mean(axis=0)), y, same)
            past.append({"scores": episode, "support": selected.tolist(), "rival": int(rival), "rival_group": group,
                         "gallery": gallery.tolist(), "matched": int(same.sum())})
        rows.append({"concept": case["concept"]["id"], "wave": case["wave"], "folds": past})
    return rows


def summary(rows, cluster, position):
    rng = np.random.default_rng(591130)
    if not rows:
        return {}
    names = next(row["folds"][0]["scores"] for row in rows if row["folds"])
    report = {}
    for name in names:
        metrics = {}
        for base in (None, "global_centroid5", "wrong_layout_full_contrast", "additive_full_contrast"):
            if name == base:
                continue
            blocks = {}
            identities = 0
            for row in rows:
                valid = [f["scores"][name][position] - (f["scores"][base][position] if base else 0.)
                         for f in row["folds"] if f["scores"][name][position] is not None]
                if valid:
                    identities += 1
                    blocks.setdefault(cluster[row["wave"]], []).append(np.mean(valid))
            if not identities:
                continue
            stats = np.array([[sum(val), len(val)] for val in blocks.values()])
            draws = rng.integers(len(stats), size=(10000, len(stats)))
            simulated = stats[draws].sum(axis=1)
            metrics[base or "point"] = {"estimate": float(stats[:, 0].sum() / stats[:, 1].sum()),
                                       "interval": np.quantile(simulated[:, 0] / simulated[:, 1], [.025, .975]).tolist(),
                                       "identities": identities, "blocks": len(stats)}
        report[name] = metrics
    return report


def interference(cases, rows, index, ops):
    aliases = []
    classifiers = []
    relevant = []
    all_test = set()
    withheld = set()
    detail = {}
    by_id = {r["concept"]: r for r in rows}
    for case in sorted(cases, key=lambda c: c["concept"]["public_disclosure"]):
        identifier = case["concept"]["id"]
        row = by_id[identifier]["folds"][0]
        support = row["support"]
        rival = row["rival"]
        normal = unit(unit(ops[support].mean(axis=0)) - ops[rival])
        classifiers.append(normal)
        name = f"registered latent concept {len(aliases) + 1}"
        aset = set(row["gallery"])
        relevant.append([index[x["id"]] for x in case["gallery"] if identifier in x["concepts"] and index[x["id"]] in aset])
        aliases.append(Concept(name, (name,), "", ops[support], frozenset(), frozenset()))
        all_test.update(index[r["id"]] for r in case["gallery"])
        withheld.update(support)
        withheld.add(rival)
        for r in case["support"] + case["gallery"]:
            detail.setdefault(index[r["id"]], set()).add(r["group"])
    excluded = set().union(*(detail[k] for k in withheld))
    protected = np.array(sorted(k for k in all_test if not detail[k] & excluded))
    scores = ops @ np.stack(classifiers).T
    rng = np.random.default_rng(591131)
    checks = []
    for order in [np.arange(len(aliases)), *(rng.permutation(len(aliases)) for _ in range(9))]:
        registered = []
        old = {}
        differences = checks_count = misses = competed = displaced = 0
        for ordinal, index_of_rule in enumerate(order):
            registered.append(aliases[index_of_rule])
            routes = alias_index(registered)
            for prior in order[:ordinal + 1]:
                observed, _ = route_query(aliases[prior].name, registered, routes)
                ok = len(observed) == 1 and observed[0] is aliases[prior]
                most_recent = scores[protected, prior] if ok else np.zeros(len(protected))
                rank = np.argsort(-most_recent, kind="stable")
                misses += int(not ok)
                if prior in old:
                    checks_count += 1
                    differences += int(not np.array_equal(old[prior], rank))
                    target = np.intersect1d(relevant[prior], protected)
                    latest = order[:ordinal + 1]
                    before = latest[:-1][scores[target][:, latest[:-1]].argmax(axis=1)]
                    after = latest[scores[target][:, latest].argmax(axis=1)]
                    competed += int((before == prior).sum())
                    displaced += int(((before == prior) & (after != prior)).sum())
                old[prior] = rank
        checks.append({"protected_changes": differences, "old_checks": checks_count, "route_failures": misses,
                       "competitive_old_correct": competed, "competitive_displaced": displaced})
    return {"protected_size": len(protected), "registered": len(aliases), "orders": checks,
            "gate": "exact alias, fixed protected gallery; raw cross-rule comparison is an uncalibrated stress test"}


def profile_time(features, prototype):
    rng = np.random.default_rng(591132)
    stats = {"whole_vector": [], "operator": []}
    baseline = np.ascontiguousarray(prototype[np.arange(100000) % len(prototype), 0])
    matrix = np.ascontiguousarray(features[np.arange(100000) % len(features), 0])
    for step in range(27):
        for name in rng.permutation(list(stats)):
            dataset = baseline if name == "whole_vector" else matrix
            start = time.perf_counter()
            scores = dataset @ dataset[step].copy()
            assert len(scores) == len(dataset)
            elapsed = (time.perf_counter() - start) * 1000.
            if step >= 3:
                stats[name].append(elapsed)
    return {"100000_rows_single_thread_tiled_ms_p50_p95": {k: np.quantile(v, [.5, .95]).tolist() for k, v in stats.items()},
            "operator_dimensions": features.shape[-1], "extra_bytes_per_catalog_item": features[0, 0].nbytes}


def main():
    path = STAGED / "manifest.json"
    manifest = json.loads(path.read_bytes())
    asset_lookup = {key: i for i, key in enumerate(manifest["assets"])}
    cases = [c for c in manifest["cases"] if c["wave"] != "prospective_development"]
    cluster = groups(manifest["cases"])
    report = {"source": digest(ROOT / "products.py"), "protocol": digest(ROOT / "PROTOCOL.md"),
              "manifest": digest(path), "models": {}}
    for tag in ("clip", "siglip"):
        binary = INPUT / f"{tag}_features.npz"
        receipt = json.loads((STAGED / f"{tag}_receipt.json").read_bytes())
        if digest(binary) != receipt["features"]:
            raise ValueError(f"{tag} descriptor bytes differ from the recorded run")
        with np.load(binary, allow_pickle=False) as archive:
            p, l = archive["pooled"], archive["patches"]
        descriptors = spaces(l, np.random.default_rng(591133))
        rows = score_episodes(cases, asset_lookup, p, descriptors)
        report["models"][tag] = {"primary": summary(rows, cluster, 0), "matched_session": summary(rows, cluster, 1),
                                 "cost": profile_time(descriptors["operator"], p),
                                 "interference": interference(cases, rows, asset_lookup, descriptors["operator"][:, 0]),
                                 "per_identity": [{"concept": r["concept"], "folds": len(r["folds"]), "methods": {
                                     k: float(np.mean([f["scores"][k][0] for f in r["folds"]])) for k in r["folds"][0]["scores"]}}
                                     for r in rows]}
        print(tag, {k: round(v["point"]["estimate"], 3) for k, v in report["models"][tag]["primary"].items()
                    if "full" in k or k == "global_centroid5"}, flush=True)
    save_json(ROOT / "product_results.json", report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
