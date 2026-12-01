import json
from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from research.emerging_concepts.cache import PROMPTS, ROOT
from research.emerging_concepts.vocabulary import PAIRS
from research.partition_rules.boards import digest, save_json
from retrieval import unit


def folds(case, index):
    concept = case["concept"]
    key = concept["id"]
    matched = set(concept["matched_control_ids"])
    gallery = case["gallery"]
    support = case["support"]
    if len(support) != 5 or len({r["group"] for r in support}) != 5:
        raise ValueError(f"{key} lacks five distinct support groups")
    rivals = [r for r in gallery if key not in r["concepts"] and r["control_id"] in matched]
    original_groups = {r["group"] for r in support}
    original_hashes = {r["original_sha256"] for r in support}
    for group in sorted({r["group"] for r in rivals} - original_groups):
        rival = min((r for r in rivals if r["group"] == group), key=lambda r: r["id"])
        if rival["original_sha256"] in original_hashes:
            continue
        excluded = original_hashes | {r["original_sha256"] for r in gallery if r["group"] == group}
        candidates = [r for r in gallery if r["group"] not in original_groups | {group}
                      and r["original_sha256"] not in excluded
                      and (key in r["concepts"] or r["control_id"] in matched)]
        labels = np.array([key in r["concepts"] for r in candidates])
        if not labels.any() or labels.all():
            continue
        groups = [r["group"] for r in candidates]
        pairs = np.equal.outer(np.array(groups)[labels], np.array(groups)[~labels])
        for selected in combinations(support, 4):
            yield (np.array([index[r["id"]] for r in selected]), index[rival["id"]],
                   np.array([index[r["id"]] for r in candidates]), labels, pairs, group)


def profile(projected, localized=False):
    signed = np.concatenate((projected, -projected), axis=-1)
    if localized:
        return np.sort(signed, axis=1)[:, -2:].mean(axis=1)
    return signed


def rule(profiles, support, rival):
    baseline = profiles[rival]
    margin = profiles[support] - baseline
    sign_consistency = (margin > 1.e-6).sum(axis=0)
    median = np.median(margin, axis=0)
    strength = np.where(sign_consistency >= 3, median, -np.inf)
    order = np.argsort(-strength, kind="stable")
    selected = []
    for column in order:
        if np.isfinite(strength[column]) and column % len(PAIRS) not in {i % len(PAIRS) for i in selected}:
            selected.append(int(column))
        if len(selected) == 3:
            break
    return selected, baseline[selected], median[selected]


def apply_rule(observed, learned):
    cols, baseline, gap = learned
    if not cols:
        return np.zeros(len(observed)), np.zeros(len(observed))
    margin = np.clip((observed[:, cols] - baseline) / np.maximum(gap, .015) - .5, -4., 4.)
    return margin.mean(axis=1), margin.min(axis=1)


def matched_regions(patches, support, rival, rng):
    seeds = patches[support]
    flat = seeds.reshape(-1, seeds.shape[-1])
    similarity = (flat @ flat.T).reshape(len(flat), len(seeds), -1).max(axis=-1)
    origin = np.repeat(np.arange(len(seeds)), seeds.shape[1])
    similarity[np.arange(len(flat)), origin] = np.nan
    consensus = np.nanmedian(similarity, axis=1) - (flat @ patches[rival].T).max(axis=1)
    supported = []
    for i in np.argsort(-consensus, kind="stable"):
        if origin[i] not in {origin[j] for j in supported}:
            supported.append(int(i))
        if len(supported) == 3:
            break
    sham = rng.choice(len(seeds), 3, replace=False) * seeds.shape[1] + rng.integers(seeds.shape[1], size=3)
    return flat[supported], flat[sham], flat, supported


def patch_score(candidate, anchors, rival):
    vote = (candidate @ anchors.T).max(axis=1).mean(axis=-1)
    control = (candidate @ rival.T).max(axis=1).mean(axis=-1)
    return vote - control


def outcomes(score, positive, same):
    order = score[positive, None] - score[None, ~positive]
    wins = (1 + np.where(np.abs(order) <= 1.e-7, 0, np.sign(order))) / 2
    return [float(wins.mean()), float(wins[same].mean()) if same.any() else None]


def blank_controls(directions, rng):
    u, s, _ = np.linalg.svd(directions, full_matrices=False)
    for _ in range(16):
        axes, _ = np.linalg.qr(rng.standard_normal((directions.shape[1], len(s))))
        yield np.asarray((u * s) @ axes.T, dtype=np.float32)


def evaluate_case(case, index, matrices, pooled_axes, local_axes, rotated, prompts, rng):
    pooled, patches, rgb = (matrices[k] for k in ("pooled", "patches", "rgb"))
    episode_results = []
    properties = []
    support5 = np.array([index[r["id"]] for r in case["support"]])
    for support, rival, gallery, y, same, group in folds(case, index):
        x = pooled[gallery]
        observed = x[:, 0]
        references = pooled[support, 0]
        centroid = unit(references.mean(axis=0))
        difference = unit(centroid - pooled[rival, 0])
        reference_affinity = observed @ references.T
        direction_rule = rule(pooled_axes[:, 0], support, rival)
        patch_rule = rule(local_axes[:, 0], support, rival)
        language, conjunction = apply_rule(pooled_axes[gallery, 0], direction_rule)
        local_language, local_conjunction = apply_rule(local_axes[gallery, 0], patch_rule)
        correct, random, all_regions, indices = matched_regions(patches[:, 0], support, rival, rng)
        rival_regions = patches[rival, 0]
        local_image = patches[gallery, 0]
        scores = {"centroid4": observed @ centroid, "centroid5": observed @ unit(pooled[support5, 0].mean(axis=0)),
                  "nearest4": reference_affinity.max(axis=1), "kernel4": np.exp(5.5 * (reference_affinity - 1)).mean(axis=1),
                  "signed_pooled": observed @ difference,
                  "rgb_pixels": rgb[gallery, 0] @ (rgb[support, 0].mean(axis=0) - rgb[rival, 0]),
                  "vocabulary": language, "conjunction": conjunction,
                  "patch_vocabulary": local_language, "patch_conjunction": local_conjunction,
                  "recurring_parts": patch_score(local_image, correct, rival_regions),
                  "random_parts": patch_score(local_image, random, rival_regions),
                  "all_parts": patch_score(local_image, all_regions, rival_regions)}
        for name, prompt in case["prompts"].items():
            scores[f"text_{name}"] = observed @ prompts[prompt]
        measured = {k: outcomes(v, y, same) for k, v in scores.items()}
        rv = np.array([outcomes(apply_rule(arr[gallery], rule(arr, support, rival))[0], y, same)[0]
                       for arr in rotated])
        measured["rotated_mean"] = [float(rv.mean()), None]
        for i, view in enumerate(("gray", "occluded", "corners"), 1):
            gallery_patch = patches[gallery, i]
            measurements = {"centroid4": x[:, i] @ centroid, "signed_pooled": x[:, i] @ difference,
                            "vocabulary": apply_rule(pooled_axes[gallery, i], direction_rule)[0],
                            "patch_vocabulary": apply_rule(local_axes[gallery, i], patch_rule)[0],
                            "recurring_parts": patch_score(gallery_patch, correct, rival_regions)}
            measured.update({f"{k}_{view}": outcomes(v, y, same) for k, v in measurements.items()})
        episode_results.append({"rival": group, "rival_id": rival, "support": support.tolist(), "gallery": gallery.tolist(),
                                "same_session_pairs": int(same.sum()), "matched_pairs": int(y.sum() * (~y).sum()),
                                "scores": measured})
        properties.append({"vocabulary": direction_rule[0], "patch_vocabulary": patch_rule[0], "patch_examples": indices})
    return {"id": case["concept"]["id"], "wave": case["wave"], "folds": episode_results, "discovered": properties}


def groups(cases):
    components = [{c["wave"]} for c in cases]
    signatures = {c["wave"]: set() for c in cases}
    for c in cases:
        signatures[c["wave"]].update((k, row[k]) for k in ("group", "original_sha256")
                                     for row in c["support"] + c["gallery"] if row[k])
    for wave, keys in signatures.items():
        related = {other for other in signatures if signatures[other] & keys} | {wave}
        touching = [group for group in components if group & related]
        components = [group for group in components if not group & related] + [set.union(*touching)]
    return {wave: "|".join(sorted(block)) for block in components for wave in block}


def aggregate(rows, cluster, session, rng):
    maps = {}
    for row in rows:
        if not row["folds"]:
            continue
        for method in row["folds"][0]["scores"]:
            values = [f["scores"][method][session] for f in row["folds"] if f["scores"][method][session] is not None]
            if values:
                maps.setdefault(method, {})[row["id"]] = float(np.mean(values))
    out = {}
    for method, observed in maps.items():
        measures = {}
        for baseline in (None, "signed_pooled", "centroid5", "rotated_mean", "random_parts", "all_parts"):
            ref = maps.get(baseline, {})
            selected = [r for r in rows if r["id"] in observed and (baseline is None or r["id"] in ref)]
            if not selected or method == baseline:
                continue
            blocks = {}
            for r in selected:
                key = r["id"]
                blocks.setdefault(cluster[r["wave"]], []).append(observed[key] - ref.get(key, 0.))
            samples = np.array([[sum(vals), len(vals)] for vals in blocks.values()])
            estimate = samples[:, 0].sum() / samples[:, 1].sum()
            bounds = [None, None]
            if len(samples) > 1:
                ids = rng.integers(len(samples), size=(10000, len(samples)))
                totals = samples[ids].sum(axis=1)
                bounds = np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist()
            measures[baseline or "estimate"] = {"point": float(estimate), "ci": bounds, "identities": len(selected),
                                                 "blocks": len(samples)}
        out[method] = measures
    return out


def main():
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    asset_lookup = {key: i for i, key in enumerate(manifest["assets"])}
    clusters = groups(manifest["cases"])
    result = {"manifest": digest(manifest_path), "source": digest(ROOT / "score.py"), "models": {}, "wave_blocks": clusters}
    for tag in ("clip", "siglip"):
        path = ROOT / f"{tag}_features.npz"
        receipt = json.loads((ROOT / f"{tag}_receipt.json").read_bytes())
        assert receipt["features"] == digest(path) and receipt["manifest"] == result["manifest"]
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        text = dict(zip(data["prompts"], data["text"]))
        vectors = np.array([text[p] for p in PROMPTS])
        directions = unit(vectors[::2] - vectors[1::2])
        pooled = profile(data["pooled"] @ directions.T)
        patch_shape = data["patches"].shape
        patch = profile(data["patches"].reshape(-1, *patch_shape[-2:]) @ directions.T, localized=True)
        patch = patch.reshape(*patch_shape[:2], -1)
        rng = np.random.default_rng(1404)
        rotations = [profile(data["pooled"][:, 0] @ q.T) for q in blank_controls(directions, rng)]
        rows = [evaluate_case(c, asset_lookup, data, pooled, patch, rotations, text, rng) for c in manifest["cases"]]
        primary = [r for r in rows if r["wave"] != "prospective_development"]
        report = {"folds": rows, "primary": aggregate(primary, clusters, 0, rng),
                  "same_session": aggregate(primary, clusters, 1, rng),
                  "development": aggregate([r for r in rows if r not in primary], clusters, 0, rng)}
        result["models"][tag] = report
        print(tag, {method: round(values["estimate"]["point"], 3) for method, values in report["primary"].items()}, flush=True)
    save_json(ROOT / "results.json", result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
