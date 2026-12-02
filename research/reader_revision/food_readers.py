import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.banks import NAMES, bank, fit, fitted
from research.reader_diagnosis.cube import TABLES
from research.reader_diagnosis.food_features import CACHE, ROOT as ARCHIVE
from research.reader_diagnosis.food_study import accuracy, episode, pool_indices, read_arrays, write_json
from research.reader_revision.structure import ROOT


ENCODERS = ("siglip", "clip", "hand")


def score_readers(stack, target, cells, omitted, fixed):
    kernels, linear = bank(stack)
    labels = target[cells]
    weights, readers = fitted(kernels, labels)
    count = len(labels)
    interaction = .4*linear + .35*linear**2 + .25*linear**3
    combined = kernels.mean(axis=0)
    predictions = {
        "adaptive": weights @ readers,
        "uniform": readers.mean(axis=0),
        "fixed": fixed @ readers,
        "interaction": interaction[count:, :count] @ fit(interaction[:count, :count], labels, .03),
        "combined": combined[count:, :count] @ fit(combined[:count, :count], labels),
        **dict(zip(NAMES, readers)),
    }
    scores = {name: float(accuracy(margin, target)[omitted].mean()) for name, margin in predictions.items()}
    scores["best_reader"] = max(scores[name] for name in NAMES)
    return scores


def main():
    food = json.loads((ARCHIVE / "food_test.json").read_bytes())
    manifest = json.loads((ARCHIVE / "food_manifest.json").read_bytes())
    arrays = read_arrays(CACHE / "food_features.npz", manifest["feature_sha256"])
    pools = pool_indices(manifest, arrays)
    fixed = np.asarray(food["lock"]["prior"]["weights"])
    receipts = []
    for r in food["table_grid"]:
        levels = manifest["blocks"][r["block"]]
        rng = np.random.default_rng(r["seed"])
        if rng.integers(2):
            levels = levels[::-1]
        support, query, cells, omitted = episode(rng, [pools[n] for n in levels], r["code"])
        np.testing.assert_array_equal(cells, r["cells"])
        np.testing.assert_array_equal(omitted, r["omitted"])
        target = 2*TABLES[r["code"]]-1
        idx = np.concatenate((support, query))
        scores = {encoder: score_readers(arrays[encoder][idx], target, cells, omitted, fixed)
                  for encoder in ENCODERS}
        for name in ("adaptive", "interaction"):
            assert scores["siglip"][name] == r[name]
        receipts.append(dict(block=r["block"], code=r["code"], scores=scores))
        if len(receipts) % 238 == 0:
            print("Replayed category block", r["block"], flush=True)
    write_json(ROOT / "food_readers.json", dict(episodes=receipts,
                                              fixed="SigLIP weights fitted on original development pairs"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
