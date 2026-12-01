import json

import numpy as np

from research.partition_rules.boards import ROOT, digest, save_json
from research.partition_rules.evaluate import ACTIVE, PRIMARY, RULES, decode, interval


def main():
    blocks = json.loads((ROOT / "manifest.json").read_text())
    teaching = np.array([b["states"] for b in blocks]).flatten()
    rng = np.random.default_rng(59179)
    samples = {}
    for r in PRIMARY:
        positives = np.where(RULES[r, teaching] == 1)[0]
        for i in range(len(blocks)):
            samples[r, i] = {"designed": np.arange(i * 4, i * 4 + 4),
                             "passive": rng.choice(len(teaching), 4, replace=False),
                             "positive": rng.choice(positives, 4, replace=False)}
    out = {}
    resamples = rng.integers(len(blocks), size=(10000, len(blocks)))
    for tag in ("clip", "siglip"):
        with np.load(ROOT / f"features_{tag}.npz", allow_pickle=False) as cache:
            data = dict(cache)
        states = np.array([decode({key: v[i] for key, v in data.items()}, "crop", np.arange(20), None)
                           for i in range(len(blocks))])
        supports = states[:, :4].flatten()
        domains = {}
        for domain, start in (("objects", 4), ("birds", 12)):
            results = {}
            for i, row in enumerate(states):
                gallery = row[start:start + 8]
                for r in PRIMARY:
                    truth = RULES[r]
                    for method, ids in samples[r, i].items():
                        for shots in (1, 2, 4):
                            shot = ids[:shots]
                            error = (RULES[:, supports[shot]] != truth[teaching[shot]]).sum(axis=1)
                            for prior, eligible in (("all", np.arange(16)), ("nonconstant", ACTIVE)):
                                tied = eligible[error[eligible] == error[eligible].min()]
                                votes = RULES[tied][:, gallery].mean(axis=0)
                                score = ((1 + np.sign(votes - .5) * (2 * truth - 1)) / 2).mean()
                                key = f"{method}_{shots}_{prior}"
                                results.setdefault(key, []).append(score)
            series = {k: np.array(v).reshape(len(blocks), len(PRIMARY)).mean(axis=1) for k, v in results.items()}
            domains[domain] = {k: interval(v, resamples) for k, v in series.items()}
            domains[domain]["designed_minus_positive4"] = interval(series["designed_4_all"] - series["positive_4_all"], resamples)
        out[tag] = domains
    save_json(ROOT / "teaching_results.json", {"models": out, "scorer": digest(ROOT / "teaching.py"),
              "scope": "Eight gallery states per episode, intervals conditional on the shared 256-photo-quartet teaching pool."})


if __name__ == "__main__":
    main()
