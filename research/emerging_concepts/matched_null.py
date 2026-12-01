import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.emerging_concepts.cache import PROMPTS, ROOT
from research.emerging_concepts.score import apply_rule, blank_controls, folds, groups, outcomes, profile, rule
from research.partition_rules.boards import digest, save_json
from retrieval import unit


def study(cases, index, matrix, directions, rng):
    null = [profile(matrix @ t.T) for t in (directions, *blank_controls(directions, rng))]
    results = []
    for case in cases:
        rows = []
        for support, rival, gallery, y, same, _ in folds(case, index):
            scores = []
            for values in null:
                assessment = values[gallery]
                chosen = rule(values, support, rival)
                mean, weakest = apply_rule(assessment, chosen)
                compare = assessment[y, None] - assessment[None, ~y]
                best = (.5 + .5 * np.where(np.abs(compare) < 1.e-7, 0., np.sign(compare))).mean(axis=(0, 1)).max()
                scores.append([outcomes(mean, y, same)[0], outcomes(weakest, y, same)[0], best])
            rows.append(scores)
        if rows:
            results.append((case["wave"], np.mean(rows, axis=0)))
    scores = np.stack([r[1] for r in results])
    diff = scores[:, 0] - scores[:, 1:].mean(axis=1)
    wave_blocks = groups(cases)
    group = [wave_blocks[r[0]] for r in results]
    blocks = [diff[np.array(group) == b] for b in sorted(set(group))]
    numerator = np.stack([b.sum(axis=0) for b in blocks])
    denominator = np.array([len(b) for b in blocks])
    ids = rng.integers(len(blocks), size=(10000, len(blocks)))
    intervals = np.quantile(numerator[ids].sum(axis=1) / denominator[ids].sum(axis=1, keepdims=True), [.025, .975], axis=0)
    return {"columns": ["mean_rule", "weakest_property", "best_atom_oracle"], "real": scores[:, 0].mean(axis=0).tolist(),
            "rotations": scores[:, 1:].mean(axis=0).tolist(), "paired_delta": diff.mean(axis=0).tolist(),
            "paired_block_interval": intervals.T.tolist()}


def main():
    path = ROOT / "manifest.json"
    manifest = json.loads(path.read_bytes())
    index = {k: i for i, k in enumerate(manifest["assets"])}
    cases = [c for c in manifest["cases"] if c["wave"] != "prospective_development"]
    report = {"manifest": digest(path), "scorer": digest(ROOT / "matched_null.py"), "models": {}}
    for tag in ("clip", "siglip"):
        with np.load(ROOT / f"{tag}_features.npz", allow_pickle=False) as data:
            lookup = dict(zip(data["prompts"], data["text"]))
            embeddings = np.array([lookup[p] for p in PROMPTS])
            results = study(cases, index, data["pooled"][:, 0],
                            unit(embeddings[::2] - embeddings[1::2]), np.random.default_rng(1404))
        report["models"][tag] = results
        print(tag, results["real"], np.mean(results["rotations"], axis=0).tolist(), results["paired_block_interval"], flush=True)
    save_json(ROOT / "matched_null_results.json", report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
