import json
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATASETS = ("cifar100", "dtd")
FEATURES = ("clip", "siglip", "hand", "random")


def dataset_summary(dataset):
    report = json.loads((ROOT / f"{dataset}_trials.json").read_bytes())
    rows = report["records"]
    methods = tuple(rows[0]["results"]["clip"])
    readers = list(product(FEATURES, methods))
    labels = sorted({row["block"] for row in rows})
    groups = sorted({row["family"] for row in rows})
    shots = sorted({row["shots"] for row in rows})
    values = np.empty((len(labels), len(groups), len(shots), len(readers)))
    for i, block in enumerate(labels):
        for j, family in enumerate(groups):
            for k, n in enumerate(shots):
                trials = [r for r in rows if (r["block"], r["family"], r["shots"]) == (block, family, n)]
                assert len(trials) == 4
                values[i, j, k] = [np.mean([r["results"][feature][reader] for r in trials])
                                  for feature, reader in readers]
    estimates = dict(zip([f"{a}.{b}" for a, b in readers], values.mean(axis=(0, 1)).T.tolist()))
    comparisons = {}
    conditions = {"select_clip": (("clip", "weighted"), ("clip", "uniform")),
                  "select_siglip": (("siglip", "weighted"), ("siglip", "uniform")),
                  "crossed_clip": (("clip", "selector_clip"), ("clip", "selector_hand")),
                  "crossed_siglip": (("siglip", "selector_siglip"), ("siglip", "selector_hand")),
                  "clip_vs_hand": (("clip", "uniform"), ("hand", "uniform")),
                  "siglip_vs_hand": (("siglip", "uniform"), ("hand", "uniform")),
                  "clip_vs_random": (("clip", "uniform"), ("random", "uniform")),
                  "siglip_vs_random": (("siglip", "uniform"), ("random", "uniform")),
                  "clip_vs_exemplar": (("clip", "weighted"), ("clip", "exemplar")),
                  "siglip_vs_exemplar": (("siglip", "weighted"), ("siglip", "exemplar"))}
    sample = np.random.default_rng(20261201).integers(len(labels), size=(10000, len(labels)))
    for name, (a, b) in conditions.items():
        differences = values[..., readers.index(a)] - values[..., readers.index(b)]
        block = differences.mean(axis=1)
        intervals = np.quantile(block[sample].mean(axis=1), [.025, .975], axis=0).T.tolist()
        comparisons[name] = dict(mean=block.mean(axis=0).tolist(), intervals=intervals,
                                 by_family=dict(zip(groups, differences.mean(axis=0).tolist())))
    top = {}
    for family in groups:
        episodes = [row for row in rows if row["shots"] == 4 and row["family"] == family]
        top[family] = {m: np.mean([r["weights"][m] for r in episodes], axis=0).tolist() for m in FEATURES}
    return dict(blocks=len(labels), episodes=len(rows), shots=shots, means=estimates, contrasts=comparisons,
                families={group: dict(zip([f"{a}.{b}" for a,b in readers], values[:, i].mean(axis=0).T.tolist()))
                          for i, group in enumerate(groups)}, top_weights=top, cached_enrollment_us=report["timing_microseconds"],
                persisted_programs=report["persisted_programs"], bytes_four_programs=report["persistent_state_bytes"])


def main():
    report = {dataset: dataset_summary(dataset) for dataset in DATASETS}
    support = np.array([1, 2])
    version_space = np.array([[0, 1, 0, 1], [1, 1, 0, 0]])
    assert np.array_equal(version_space[0, support], version_space[1, support])
    disagreement = np.flatnonzero(version_space[0] != version_space[1])
    report["identifiability"] = dict(teaching_cells=support.tolist(), disagreements=disagreement.tolist(),
                                    before=0.5, informative_bridge=1.0, repeated_off_diagonal=0.5)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for d in DATASETS:
        print(d, {k: [round(v["mean"][2], 4), [round(x,4) for x in v["intervals"][2]]] for k,v in report[d]["contrasts"].items()})


if __name__ == "__main__":
    main()
