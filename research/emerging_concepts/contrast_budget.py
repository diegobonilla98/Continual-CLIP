import json
from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from research.emerging_concepts.cache import PROMPTS, ROOT
from research.emerging_concepts.score import aggregate, apply_rule, groups, outcomes, profile
from research.emerging_concepts.vocabulary import PAIRS
from research.partition_rules.boards import digest, save_json
from retrieval import unit


def choose(profile_rows, targets, controls):
    baseline = profile_rows[controls].max(axis=0)
    evidence = profile_rows[targets] - baseline
    median = np.median(evidence, axis=0)
    eligible = (evidence > 1.e-6).sum(axis=0) >= len(targets) - 1
    selected = []
    for column in np.argsort(-median, kind="stable"):
        if eligible[column] and column % len(PAIRS) not in {i % len(PAIRS) for i in selected}:
            selected.append(int(column))
        if len(selected) == 3:
            break
    return selected, baseline[selected], median[selected]


def episodes(case, lookup, pooled, profiles):
    key = case["concept"]["id"]
    allowed = set(case["concept"]["matched_control_ids"])
    pos_support = case["support"]
    removed_groups = {r["group"] for r in pos_support}
    removed_hashes = {r["original_sha256"] for r in pos_support}
    gallery = [r for r in case["gallery"] if r["group"] not in removed_groups and r["original_sha256"] not in removed_hashes
               and (key in r["concepts"] or r["control_id"] in allowed)]
    negative = {}
    for r in sorted(gallery, key=lambda a: a["id"]):
        if key not in r["concepts"]:
            negative.setdefault(r["group"], r)
    output = []
    s = np.array([lookup[r["id"]] for r in pos_support])
    for groups_used in combinations(sorted(negative), 2):
        if negative[groups_used[0]]["original_sha256"] == negative[groups_used[1]]["original_sha256"]:
            continue
        excluded = {r["original_sha256"] for r in gallery if r["group"] in groups_used}
        heldout = [r for r in gallery if r["group"] not in groups_used and r["original_sha256"] not in excluded]
        y = np.array([key in r["concepts"] for r in heldout], dtype=bool)
        if not y.any() or y.all():
            continue
        test = np.array([lookup[r["id"]] for r in heldout])
        gallery_groups = np.array([r["group"] for r in heldout])
        same = np.equal.outer(gallery_groups[y], gallery_groups[~y])
        rivals = np.array([lookup[negative[g]["id"]] for g in groups_used])
        for targets in combinations(s, 4):
            targets = np.array(targets)
            for rival in rivals:
                for three in combinations(targets, 3):
                    three = np.array(three)
                    v = pooled[test]
                    aligned = profiles[test]
                    rules = {"four_one": choose(profiles, targets, [rival]),
                             "three_two": choose(profiles, three, rivals)}
                    metrics = {}
                    for label, lesson in rules.items():
                        mean, minimum = apply_rule(aligned, lesson)
                        metrics[label + "_mean"] = outcomes(mean, y, same)
                        metrics[label + "_conjunction"] = outcomes(minimum, y, same)
                    metrics["centroid5"] = outcomes(v @ unit(pooled[s].mean(axis=0)), y, same)
                    metrics["four_one_signed"] = outcomes(v @ unit(unit(pooled[targets].mean(axis=0)) - pooled[rival]), y, same)
                    metrics["three_two_signed"] = outcomes(v @ unit(unit(pooled[three].mean(axis=0)) -
                                                                   unit(pooled[rivals].mean(axis=0))), y, same)
                    output.append({"scores": metrics})
    return {"id": key, "wave": case["wave"], "folds": output}


def main():
    path = ROOT / "manifest.json"
    manifest = json.loads(path.read_bytes())
    indices = {key: i for i, key in enumerate(manifest["assets"])}
    info = {"manifest": digest(path), "source": digest(ROOT / "contrast_budget.py"),
            "status": "follow-up with fixed total label budget and a shared test set for each paired fold", "models": {}}
    cluster = groups(manifest["cases"])
    for tag in ("clip", "siglip"):
        with np.load(ROOT / f"{tag}_features.npz", allow_pickle=False) as data:
            prompts = dict(zip(data["prompts"], data["text"]))
            text = np.array([prompts[p] for p in PROMPTS])
            pooled = data["pooled"][:, 0]
            axes = profile(pooled @ unit(text[::2] - text[1::2]).T)
        rows = [episodes(c, indices, pooled, axes) for c in manifest["cases"] if c["wave"] != "prospective_development"]
        report = aggregate(rows, cluster, 0, np.random.default_rng(59184))
        by_block = {}
        for r in rows:
            if not r["folds"]:
                continue
            delta = [f["scores"]["three_two_conjunction"][0] - f["scores"]["four_one_conjunction"][0] for f in r["folds"]]
            by_block.setdefault(cluster[r["wave"]], []).append(float(np.mean(delta)))
        blocks = np.array([[sum(vals), len(vals)] for vals in by_block.values()])
        rng = np.random.default_rng(59185)
        totals = blocks[rng.integers(len(blocks), size=(10000, len(blocks)))].sum(axis=1)
        paired = [float(blocks[:, 0].sum() / blocks[:, 1].sum()),
                  *np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist()]
        info["models"][tag] = {"primary": report, "paired_three_two_minus_four_one": paired,
                               "fold_counts": {r["id"]: len(r["folds"]) for r in rows}}
        print(tag, {k: round(v["estimate"]["point"], 3) for k, v in report.items()}, paired, flush=True)
    save_json(ROOT / "contrast_budget_results.json", info)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
