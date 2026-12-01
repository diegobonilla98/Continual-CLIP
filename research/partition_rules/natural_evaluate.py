import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.partition_rules.boards import ROOT, digest, save_json
from research.partition_rules.evaluate import lookup


TABLES = np.array(list(product(range(2), repeat=4)))[1:-1]
EQUAL = np.where((TABLES == [1, 0, 0, 1]).all(axis=1))[0].item()


def evaluate_draw(data, perceived, actual, draw, test):
    support = np.array(draw)
    test_vectors = data["pooled"][test]
    scores = {}
    for truth in TABLES:
        labels = truth[actual[support]]
        target = truth[actual[test]]
        centers = np.stack([data["pooled"][support][labels == label].mean(axis=0) for label in (0, 1)])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        margin = test_vectors @ (centers[1] - centers[0])
        methods = {"centroid": .5 + margin}
        for key, state in perceived.items():
            methods[key] = lookup(state[support], labels, state[test])
            methods[f"known_{key}"] = truth[state[test]]
            methods[f"correct_gallery_{key}"] = lookup(state[support], labels, actual[test])
            methods[f"correct_support_{key}"] = lookup(actual[support], labels, state[test])
        for name, predicted in methods.items():
            scores.setdefault(name, []).append((1 + (2 * target - 1) * np.sign(predicted - .5)) / 2)
    return {key: np.stack(v) for key, v in scores.items()}


def bootstrap_weights(species, state):
    distinct, groups = np.unique(species, return_inverse=True)
    rng = np.random.default_rng(81527)
    multiplicity = rng.multinomial(len(distinct), np.ones(len(distinct)) / len(distinct), size=10000)
    counts = np.stack([np.bincount(groups, weights=(state == s), minlength=len(distinct)) for s in range(4)])
    denominators = multiplicity @ counts.T
    valid = (denominators > 0).all(axis=1)
    weights = np.zeros((int(valid.sum()), len(species)))
    for s in range(4):
        rows = state == s
        weights[:, rows] = multiplicity[valid][:, groups[rows]] / denominators[valid, s, None] / 4
    return weights, int((~valid).sum())


def analyze(data, manifest):
    rows = manifest["photos"]
    actual = np.array([r["state"] for r in rows])
    species = np.array([r["species"] for r in rows])
    test = np.where([not r["support"] for r in rows])[0]
    st = actual[test]
    sp = species[test]
    draws = manifest["draws"]
    if set(sp) & {species[i] for d in draws for i in d}:
        raise ValueError("Gallery species appeared at enrollment")
    percepts = {k: (data[k] > 0) @ np.array([2, 1]) for k in ("localized", "whole_parts", "luma")}
    percepts.update(phrase=data["phrase"].argmax(axis=1), oracle=actual)
    runs = [evaluate_draw(data, percepts, actual, d, test) for d in draws]
    weights, omitted = bootstrap_weights(sp, st)
    report = {}
    primary = {}
    for name in runs[0]:
        correct = np.array([run[name] for run in runs])
        means = correct.mean(axis=0)
        cell_rule = np.stack([means[:, st == s].mean(axis=1) for s in range(4)])
        by_draw = np.stack([correct[:, EQUAL, st == s].mean(axis=1) for s in range(4)]).mean(axis=0)
        p = means[EQUAL]
        primary[name] = p
        per_species = [np.mean([p[(st == s) & (sp == g)].mean() for g in np.unique(sp[st == s])])
                       for s in range(4)]
        report[name] = {"primary": float(cell_rule[:, EQUAL].mean()),
                        "interval": np.quantile(weights @ p, [.025, .975]).tolist(),
                        "species_equal_within_cell": float(np.mean(per_species)),
                        "primary_by_cell": cell_rule[:, EQUAL].tolist(),
                        "support_draw_quantiles": np.quantile(by_draw, [0, .1, .5, .9, 1]).tolist(),
                        "all_nonconstant_tables_macro": float(cell_rule.mean())}
    if report["oracle"]["primary"] != 1. or not all(np.isfinite(v).all() for v in primary.values()):
        raise ValueError("Invalid percept or reference calculation")
    contrasts = {}
    for name in ("localized", "whole_parts", "phrase", "luma"):
        for baseline in ("centroid", "luma", "known_phrase"):
            delta = primary[name] - primary[baseline]
            contrasts[f"{name}_minus_{baseline}"] = [float(np.mean([delta[st == s].mean() for s in range(4)])),
                                                      *np.quantile(weights @ delta, [.025, .975]).tolist()]
    recognition = {key: np.stack([(v[test] // 2 == st // 2), (v[test] % 2 == st % 2),
                                  (v[test] == st)]).astype(float) for key, v in percepts.items()}
    return {"support_distinct_photos_used": len({i for draw in draws for i in draw}), "support_draws": len(draws),
            "gallery_photos_by_cell": np.bincount(st).tolist(),
            "gallery_species_by_cell": [len(np.unique(sp[st == s])) for s in range(4)],
            "gallery_species": len(np.unique(sp)), "empty_cell_resamples_omitted": omitted,
            "cell_balanced_primitive_crown_breast_joint": {k: np.mean([v[:, st == s].mean(axis=1) for s in range(4)], axis=0).tolist()
                                                           for k, v in recognition.items()},
            "methods": report, "paired_differences": contrasts}


def main():
    path = ROOT / "natural_manifest.json"
    manifest = json.loads(path.read_text())
    report = {"manifest": digest(path), "scorer": digest(ROOT / "natural_evaluate.py"), "models": {}}
    for tag in ("clip", "siglip"):
        features = ROOT / f"natural_{tag}.npz"
        receipt = json.loads((ROOT / f"natural_{tag}_receipt.json").read_text())
        assert receipt["features"] == digest(features) and receipt["manifest"] == report["manifest"]
        with np.load(features, allow_pickle=False) as cache:
            results = analyze(dict(cache), manifest)
        report["models"][tag] = results
        print(tag, {k: round(v["primary"], 3) for k, v in results["methods"].items()
                    if k in ("luma", "localized", "centroid", "whole_parts", "phrase", "known_phrase", "oracle")})
    save_json(ROOT / "natural_results.json", report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
