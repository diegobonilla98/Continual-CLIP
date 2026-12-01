import json
from itertools import permutations

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP
from research.partition_rules.boards import ROOT, digest, save_json
from research.partition_rules.evaluate import lookup
from research.partition_rules.natural_evaluate import bootstrap_weights
from research.partition_rules.natural_photos import CUB, encode_source, table


PERM = np.array(list(permutations(range(4))))
EQUALITY = np.array([1, 0, 0, 1])


def draws(rows, rng):
    states = np.array([r["state"] for r in rows])
    supports = np.array([r["support"] for r in rows])
    pools = [np.where((states == s) & supports)[0] for s in range(4)]
    if any(len({rows[i]["species"] for i in pool}) < 2 for pool in pools):
        raise ValueError("Repeated-cell condition needs two source species per cell")
    output = {"balanced": [], "repeated": []}
    replacements = list(permutations(range(4), 2))
    for j in range(64):
        for key in output:
            target = np.arange(4)
            if key == "repeated":
                missing, doubled = replacements[j % len(replacements)]
                target[missing] = doubled
            while True:
                indices = [int(rng.choice(pools[s])) for s in target]
                if len({rows[i]["species"] for i in indices}) == 4:
                    output[key].append(rng.permutation(indices).tolist())
                    break
    return output


def fresh_cohort():
    old = json.loads((ROOT / "natural_manifest.json").read_text())
    excluded = {r["sha256"] for r in old["photos"]}
    boards = json.loads((ROOT / "manifest.json").read_text())
    excluded.update(h for b in boards for _, h in b["birds"]["sources"])
    files = table("images.txt", ["id", "path"]).set_index("id").path
    classes = table("image_class_labels.txt", ["id", "species"]).set_index("id").species
    train = table("train_test_split.txt", ["id", "train"]).set_index("id").train
    boxes = table("bounding_boxes.txt", ["id", "x", "y", "w", "h"]).set_index("id")
    loc = table("parts/part_locs.txt", ["id", "part", "x", "y", "visible"])
    loc = loc[loc.part.isin([4, 5])].pivot(index="id", columns="part")
    attr = table("attributes/image_attribute_labels.txt", ["id", "attribute", "yes", "cert"])
    attr = attr[attr.attribute.isin([305, 306, 117, 118])].pivot(index="id", columns="attribute")
    valid = (attr.cert >= 3).all(axis=1) & loc.visible.all(axis=1)
    valid &= (attr.yes[305] + attr.yes[306] == 1) & (attr.yes[117] + attr.yes[118] == 1)
    valid &= (classes % 3 == 0) != train.astype(bool)
    rows = []
    for index in valid[valid].index:
        path = files[index]
        checksum = digest(CUB / "images" / path)
        if checksum in excluded:
            continue
        excluded.add(checksum)
        centers = [[float(loc.x[p][index]), float(loc.y[p][index])] for p in (5, 4)]
        rows.append({"id": index, "path": path, "sha256": checksum,
                     "state": int(2 * attr.yes[306][index] + attr.yes[118][index]),
                     "species": int(classes[index]), "support": bool(classes[index] % 3 == 0),
                     "size": max(3, round(.18 * max(boxes.w[index], boxes.h[index]))), "centers": centers})
    return {"photos": rows, "draws": draws(rows, np.random.default_rng(59178)), "protocol": digest(ROOT / "followup_protocol.md")}


def correctness(prediction, truth):
    return (1 + np.sign(prediction - .5) * (2 * truth - 1)) / 2


def assess(features, records, samples):
    state = np.array([r["state"] for r in records])
    test = np.where([not r["support"] for r in records])[0]
    target = state[test]
    species = np.array([records[i]["species"] for i in test])
    weights, omitted = bootstrap_weights(species, target)
    scores = features["phrase"]
    perceived = scores.argmax(axis=1)
    vectors = features["pooled"]
    output = {}
    for name, selections in samples.items():
        decisions = {}
        decoded = []
        for row in selections:
            ids = np.array(row)
            labels = EQUALITY[state[ids]]
            ranks = scores[ids][np.arange(4)[None, :], PERM].sum(axis=1)
            best = PERM[ranks == ranks.max()]
            decoded.append((best == state[ids]).mean())
            assigned = np.argsort(best, axis=1)
            membership = labels[assigned].mean(axis=0)
            prediction = {"independent": lookup(perceived[ids], labels, perceived[test]),
                          "assignment": membership[perceived[test]], "known": EQUALITY[perceived[test]],
                          "no_pixels": np.full(len(test), labels.mean())}
            if len(set(labels)) == 1:
                prediction["centroid"] = np.full(len(test), labels[0])
            else:
                centers = np.stack([vectors[ids][labels == v].mean(axis=0) for v in (0, 1)])
                centers /= np.linalg.norm(centers, axis=1, keepdims=True)
                prediction["centroid"] = .5 + vectors[test] @ (centers[1] - centers[0])
            for key, values in prediction.items():
                decisions.setdefault(key, []).append(correctness(values, EQUALITY[target]))
        means = {k: np.mean(v, axis=0) for k, v in decisions.items()}
        for other in ("independent", "centroid"):
            means[f"assignment_minus_{other}"] = means["assignment"] - means[other]
        readout = {}
        for key, values in means.items():
            cells = [values[target == cell].mean() for cell in range(4)]
            readout[key] = {"estimate": float(np.mean(cells)), "interval": np.quantile(weights @ values, [.025, .975]).tolist(),
                            "cells": cells}
        paired = np.array(decisions["assignment"]) - decisions["independent"]
        draw_effects = np.mean([paired[:, target == cell].mean(axis=1) for cell in range(4)], axis=0)
        output[name] = {"results": readout, "support_assigned_cell_accuracy": float(np.mean(decoded)),
                        "draw_delta_quantiles": np.quantile(draw_effects, [0, .1, .5, .9, 1]).tolist()}
    return {"gallery_cells": np.bincount(target).tolist(), "gallery_species": len(np.unique(species)),
            "omitted_resamples": omitted, "conditions": output}


def main():
    path = ROOT / "assignment_manifest.json"
    if not path.exists():
        save_json(path, fresh_cohort())
    fresh = json.loads(path.read_text())
    old = json.loads((ROOT / "natural_manifest.json").read_text())
    report = {"manifest": digest(path), "source": digest(ROOT / "assignment.py"), "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        features_path = ROOT / f"assignment_{tag}.npz"
        if not features_path.exists():
            features = encode_source(name, fresh["photos"])
            np.savez_compressed(features_path, **{k: features[k] for k in ("phrase", "pooled")})
        with np.load(features_path, allow_pickle=False) as data:
            heldout = assess(dict(data), fresh["photos"], fresh["draws"])
        with np.load(ROOT / f"natural_{tag}.npz", allow_pickle=False) as data:
            original = assess(dict(data), old["photos"], {"balanced": old["draws"]})
        report["models"][tag] = {"fresh": heldout, "original": original, "features_sha256": digest(features_path)}
        print(tag, {key: {k: round(v["estimate"], 3) for k, v in item["results"].items()}
                    for key, item in heldout["conditions"].items()}, flush=True)
    save_json(ROOT / "assignment_results.json", report)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
