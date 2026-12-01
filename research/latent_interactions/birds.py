import json

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from research.latent_interactions.encode import BIRD, CACHE, ROOT
from research.partition_rules.boards import digest, save_json


def binary_outcome(scores):
    return .5 + .5 * np.where(np.abs(scores) < 1.e-9, 0, np.sign(scores))


def signed_axis(a, b, y):
    q, coordinates = np.linalg.qr(np.concatenate((a, b)).T, mode="reduced")
    left, right = np.split(coordinates, 2, axis=1)
    estimated = (left * y) @ right.T
    spectrum, vectors = np.linalg.eigh((estimated + estimated.T) * .5)
    selected = np.argmax(np.abs(spectrum))
    return q @ vectors[:, selected], float(np.sign(spectrum[selected]))


def scorer(features, train, label, rows, pairs, rotation=None):
    selected = features[train]
    center = selected.mean(axis=0)
    x, y = (selected - center).transpose(1, 0, 2)
    direction = np.average(selected, axis=0, weights=label == 1) - np.average(selected, axis=0, weights=label == -1)
    gx, gy = (features[rows] - center).transpose(1, 0, 2)
    ii, jj = pairs.transpose((2, 0, 1))
    u = features[ii, 0] - center[0]
    v = features[jj, 1] - center[1]
    contrast = np.array([1., -1., -1., 1.])
    outputs = {}
    crossings = {}
    results = {
        "additive": (gx @ direction[0] + gy @ direction[1], u @ direction[0] + v @ direction[1]),
        "bilinear": (((gx @ x.T) * (gy @ y.T)) @ label, ((u @ x.T) * (v @ y.T)) @ label),
    }
    axis, polarity = signed_axis(x, y, label)
    results["shared_axis"] = (polarity * (gx @ axis) * (gy @ axis), polarity * (u @ axis) * (v @ axis))
    if rotation is not None:
        permute, signs = rotation
        axis, polarity = signed_axis(x, y[:, permute] * signs, label)
        results["shared_rotated"] = (polarity * (gx @ axis) * ((gy[:, permute] * signs) @ axis),
                                     polarity * (u @ axis) * ((v[..., permute] * signs) @ axis))
    results["inner_product"] = (np.einsum("nd,nd->n", gx, gy), np.einsum("nrd,nrd->nr", u, v))
    for key, (scores, edited) in results.items():
        outputs[key] = scores
        crossings[key] = [float(binary_outcome(edited @ contrast).mean()),
                          float((np.min(edited[:, [0, 3]], axis=1) > np.max(edited[:, [1, 2]], axis=1)).mean())]
    return outputs, crossings


def counterfactuals(states, gallery):
    rng = np.random.default_rng(591121)
    available = gallery.copy()
    rng.shuffle(available)
    used = set()
    cohorts = []
    for _ in range(96):
        chosen = []
        for side in (states // 2, states % 2):
            for value in (0, 1):
                pick = next(i for i in available if i not in used and side[i] == value)
                chosen.append(pick)
                used.add(pick)
        a, b, c, d = chosen
        cohorts.append([[a, c], [a, d], [b, c], [b, d]])
    return np.array(cohorts)


def positive_scores(y, state, score):
    cells = [score[state == s] for s in (0, 1, 2, 3)]
    contrasts = [binary_outcome(cells[a][:, None] - cells[b]).mean() for a in (0, 3) for b in (1, 2)]
    hard = binary_outcome(score * (2 * y - 1))
    return float(np.mean(contrasts)), float(roc_auc_score(y, score)), float(np.mean([hard[state == s].mean() for s in range(4)]))


def within_species(y, sp, score):
    return {int(g): float(roc_auc_score(y[sp == g], score[sp == g])) for g in np.unique(sp)
            if np.unique(y[sp == g]).size == 2}


def intervals(values):
    rng = np.random.default_rng(591122)
    bootstrap = rng.integers(len(values), size=(10000, len(values)))
    return [float(values.mean()), *np.quantile(values[bootstrap].mean(axis=-1), [.025, .975]).tolist()]


def evaluate(cached, records, draws, gallery):
    state = np.array([r["state"] for r in records])
    species = np.array([r["species"] for r in records])
    positive = np.isin(state, (0, 3)).astype(int)
    rng = np.random.default_rng(591123)
    frozen, pixels = (cached[key].astype(np.float64) for key in ("frozen", "pixels"))
    pairs = counterfactuals(state, gallery)
    rotations = [(rng.permutation(frozen.shape[-1]), rng.choice([-1., 1.], frozen.shape[-1])) for _ in range(16)]
    metric, nested, crossover = {}, {}, {}
    for train in np.array(draws):
        if set(species[train]) & set(species[gallery]):
            raise ValueError("Gallery species occurs in enrollment")
        y = 2 * positive[train] - 1
        scores, edited = scorer(frozen[:, 1:], train, y, gallery, pairs, rotations[0])
        null = [scorer(frozen[:, 1:], train, y, gallery, pairs, change) for change in rotations[1:]]
        result = [positive_scores(positive[gallery], state[gallery], d[0]["shared_rotated"]) for d in null]
        result.append(positive_scores(positive[gallery], state[gallery], scores["shared_rotated"]))
        metric.setdefault("shared_random_rotation_mean", []).append(np.mean(result, axis=0))
        low_level, low_cross = scorer(pixels, train, y, gallery, pairs)
        scores["rgb_bilinear"] = low_level["bilinear"]
        edited["rgb_bilinear"] = low_cross["bilinear"]
        ref = frozen[train, 0]
        signed = ref[y > 0].mean(axis=0) - ref[y < 0].mean(axis=0)
        scores["full_signed"] = (frozen[gallery, 0] - ref.mean(axis=0)) @ signed
        raw_brightness = np.median(pixels, axis=-1)
        centered = raw_brightness - raw_brightness[train].mean(axis=0)
        scores["brightness_relation"] = centered[gallery].prod(axis=1)
        u, v = pairs.transpose(2, 0, 1)
        contrast = (centered[u, 0] * centered[v, 1]) @ np.array([1., -1., -1., 1.])
        edited["brightness_relation"] = [float(binary_outcome(contrast).mean()),
                                         float(((centered[u, 0] * centered[v, 1])[:, [0, 3]].min(axis=1) >
                                                (centered[u, 0] * centered[v, 1])[:, [1, 2]].max(axis=1)).mean())]
        for name, strength in scores.items():
            metric.setdefault(name, []).append(positive_scores(positive[gallery], state[gallery], strength))
            channel = within_species(positive[gallery], species[gallery], strength)
            nested.setdefault(name, []).append(list(channel.values()))
        for name, values in edited.items():
            crossover.setdefault(name, []).append(values)
    report = {k: intervals(np.mean(v, axis=0)) for k, v in nested.items()}
    paired = {f"{kind}_minus_{reference}": intervals(np.mean(nested[kind], axis=0) - np.mean(nested[reference], axis=0))
              for kind in ("bilinear", "shared_axis") for reference in ("additive", "full_signed", "shared_rotated", "brightness_relation")}
    return {"photos": len(gallery), "cell_counts": np.bincount(state[gallery]).tolist(),
            "species_with_both_labels": len(next(iter(nested.values()))[0]),
            "natural_metrics_order": ["equal_cell_AUROC", "AUROC", "zero_threshold_equal_cell_accuracy"],
            "natural": {k: np.mean(v, axis=0).tolist() for k, v in metric.items()},
            "within_species": report, "paired_within_species": paired,
            "recombination_metrics_order": ["double_contrast", "strict_all_four"],
            "recombination": {k: np.mean(v, axis=0).tolist() for k, v in crossover.items()},
            "quartet_asset_ids": [[[records[a]["id"], records[b]["id"]] for a, b in row] for row in pairs]}


def main():
    original, fresh = [json.loads((BIRD / f"{key}.json").read_bytes()) for key in ("natural_manifest", "assignment_manifest")]
    a = original["photos"]
    b = [row for row in fresh["photos"] if not row["support"]]
    datasets = {"original": np.where([not row["support"] for row in a])[0],
                "fresh": np.arange(len(a), len(a) + len(b))}
    report = {"source": digest(ROOT / "birds.py"), "protocol": digest(ROOT / "PROTOCOL.md"),
              "draws": len(original["draws"]), "models": {}}
    for tag in ("clip", "siglip"):
        path = CACHE / f"bird_{tag}.npz"
        receipt = json.loads((CACHE / f"bird_{tag}_encoding.json").read_bytes())
        if receipt["feature_sha256"] != digest(path):
            raise ValueError("Feature receipt mismatch")
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        report["models"][tag] = {key: evaluate(data, [*a, *b], original["draws"], rows) for key, rows in datasets.items()}
        for group, result in report["models"][tag].items():
            print(tag, group, {k: round(v[0], 3) for k, v in result["natural"].items()}, result["recombination"],
                  flush=True)
    save_json(ROOT / "bird_results.json", report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
