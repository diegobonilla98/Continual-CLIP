import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.partition_rules.boards import BITS, ROOT, digest, save_json


PARAMS = np.array(list(product(range(2), repeat=4)))
RULES = (PARAMS[:, :3] @ BITS.T + PARAMS[:, 3:]) % 2
PRIMARY = np.where((PARAMS[:, 0] == 1) & (PARAMS[:, 1:3].sum(axis=1) > 0))[0]
ACTIVE = np.where(PARAMS[:, :3].sum(axis=1) > 0)[0]
NAMES = ["".join(map(str, row)) for row in PARAMS]
METRICS = ("balanced", "accuracy", "both_category_endpoints")


def decode(arrays, mode, ids, actual):
    if mode == "oracle":
        return actual.copy()
    category = np.zeros(len(ids)) if mode == "erased" else arrays[mode][ids]
    return (4 * (category > 0) + 2 * (arrays["hue"][ids] > 0) + (arrays["pattern"][ids] > 0)).astype(int)


def program_votes(support, labels, gallery):
    error = (RULES[:, support] != labels).sum(axis=1)
    tied = error == error.min()
    return RULES[tied][:, gallery].mean(axis=0), tied


def lookup(support, labels, gallery):
    match = support[:, None] == gallery
    counts = match.sum(axis=0)
    positives = (labels[:, None] * match).sum(axis=0)
    return np.where(counts == 0, .5, np.where(2 * positives == counts, .5, 2 * positives > counts))


def nearest(affinity, labels):
    matches = np.isclose(affinity, affinity.max(axis=0), rtol=0, atol=1.e-7)
    return (matches * labels[:, None]).sum(axis=0) / matches.sum(axis=0)


def metrics(scores, truth, unseen):
    prediction = np.sign(scores - .5)
    correct = (1 + prediction * (2 * truth - 1)) / 2
    balanced = np.mean([correct[unseen][truth[unseen] == label].mean() for label in (0, 1)])
    pair = [s for s in unseen if (s ^ 4) in unseen]
    if len(pair) != 2:
        raise ValueError("Expected one matched category intervention")
    return [balanced, correct[unseen].mean(), float((correct[pair] == 1).all())]


def score_block(arrays, teaching, start):
    unseen = np.setdiff1d(np.arange(8), teaching)
    ids = np.r_[np.arange(4), np.arange(start, start + 8)]
    actual = np.r_[teaching, np.arange(8)]
    features = arrays["pooled"][ids]
    affinity = features[:4] @ features[4:].T
    states = {k: decode(arrays, k, ids, actual) for k in ("oracle", "crop", "patch", "rgb", "erased")}
    scores = {}
    recovered = {}
    for r in ACTIVE:
        truth = RULES[r]
        labels = truth[teaching]
        if np.unique(labels).size != 2:
            raise ValueError("Teaching set must identify every nonconstant affine function")
        centers = np.stack([features[:4][labels == label].mean(axis=0) for label in (0, 1)])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        margin = features[4:] @ (centers[1] - centers[0])
        methods = {"pooled_centroid": .5 + margin, "pooled_nearest": nearest(affinity, labels)}
        for key, s in states.items():
            votes, tied = program_votes(s[:4], labels, s[4:])
            methods[key] = votes
            recovered.setdefault(key, []).append(float(tied[r] / tied.sum()))
        s = states["crop"]
        methods["known_rule_crop"] = truth[s[4:]]
        methods["lookup_crop"] = lookup(s[:4], labels, s[4:])
        hamming = (BITS[s[:4], None] == BITS[s[None, 4:]]).sum(axis=-1)
        methods["nearest_bits_crop"] = nearest(hamming, labels)
        methods["wrong_polarity"] = program_votes(s[:4], 1 - labels, s[4:])[0]
        opposite = truth.copy()
        opposite[unseen] = 1 - truth[unseen]
        for key, values in methods.items():
            scores.setdefault(key, []).append(metrics(values, truth, unseen))
        scores.setdefault("incompatible_world_crop", []).append(metrics(methods["crop"], opposite, unseen))
    primitive = {key: (BITS[s] == BITS[actual]).reshape(-1, 3).tolist() for key, s in states.items()}
    return scores, recovered, primitive


def interval(values, resamples):
    return [float(values.mean()), *np.quantile(values[resamples].mean(axis=1), [.025, .975]).tolist()]


def analyze(data, blocks, start, resamples):
    runs = [score_block({key: value[i] for key, value in data.items()}, np.array(b["states"]), start)
            for i, b in enumerate(blocks)]
    primary = np.isin(ACTIVE, PRIMARY)
    all_scores = {key: np.array([s[key] for s, _, _ in runs]) for key in runs[0][0]}
    series = {key: scores[:, primary].mean(axis=1) for key, scores in all_scores.items()}
    if not np.all(series["oracle"] == 1):
        raise ValueError("Oracle failed systematic completion")
    if not np.allclose(series["crop"][:, :2] + series["incompatible_world_crop"][:, :2], 1.):
        raise ValueError("Indistinguishable enrollment worlds must give complementary held-out accuracy")
    metrics_by_method = {key: {metric: interval(values[:, j], resamples) for j, metric in enumerate(METRICS)}
                         for key, values in series.items()}
    contrasts = {f"{rep}_minus_{other}": interval(series[rep][:, 0] - series[other][:, 0], resamples)
                 for rep in ("crop", "patch") for other in ("pooled_centroid", "pooled_nearest", "rgb", "lookup_crop", "erased")}
    primitives = {}
    for k in runs[0][2]:
        correct = np.array([parts[k] for _, _, parts in runs]).astype(int)
        primitives[k] = {"support": correct[:, :4].mean(axis=(0, 1)).tolist(),
                         "gallery": correct[:, 4:].mean(axis=(0, 1)).tolist()}
    recovery = {key: np.array([rec[key] for _, rec, _ in runs])[:, primary].mean()
                for key in runs[0][1]}
    by_rule = {key: dict(zip([NAMES[r] for r in ACTIVE], values[:, :, 0].mean(axis=0).tolist()))
               for key, values in all_scores.items()}
    return {"primary": metrics_by_method, "paired_differences": contrasts, "primitive_accuracy": primitives,
            "rule_recovery_uniform_ties": recovery, "balanced_by_rule": by_rule,
            "block_primary_balanced": {k: v[:, 0].tolist() for k, v in series.items()}}


def main():
    blocks = json.loads((ROOT / "manifest.json").read_text())
    resamples = np.random.default_rng(81527).integers(len(blocks), size=(10000, len(blocks)))
    result = {"format": "point, percentile 95% block-bootstrap limits", "episodes": len(blocks),
              "primary_rules": [NAMES[r] for r in PRIMARY], "manifest": digest(ROOT / "manifest.json"),
              "protocol": digest(ROOT / "protocol.md"), "scorer": digest(ROOT / "evaluate.py"), "models": {}}
    for name in ("clip", "siglip"):
        path = ROOT / f"features_{name}.npz"
        receipt = json.loads((ROOT / f"encoding_{name}.json").read_text())
        if receipt["arrays"] != digest(path) or receipt["manifest"] != result["manifest"]:
            raise ValueError("Feature receipt mismatch")
        with np.load(path, allow_pickle=False) as cache:
            data = dict(cache)
        result["models"][name] = {domain: analyze(data, blocks, start, resamples)
                                  for domain, start in (("objects", 4), ("birds", 12))}
        for domain, report in result["models"][name].items():
            print(name, domain, {key: round(row["balanced"][0], 4) for key, row in report["primary"].items()})
    save_json(ROOT / "results.json", result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
