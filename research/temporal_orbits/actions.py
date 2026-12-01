import json
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from research.temporal_orbits.data import CACHE, PAIRS, ROOT
from research.temporal_orbits.readout import area, centroid, correct, enroll


def load():
    rows = [r for r in json.loads((ROOT / "manifest.json").read_bytes()) if r["domain"] == "rgb"]
    fields = defaultdict(list)
    projection = np.random.default_rng(20261201).normal(size=(512, 16)).astype(np.float32)
    for row in rows:
        with np.load(CACHE / "features" / (row["sha256"] + ".npz")) as f:
            pooled = f["pooled"]
            fields["pooled"].append(pooled[0].mean(axis=0))
            fields["ordered_template"].append(pooled[0].reshape(-1))
            fields["pooled_end"].append(pooled[0, -1] - pooled[0, 0])
            for name in ("pixel", "clip", "semantic"):
                path = pooled @ projection if name == "semantic" else f[name]
                fields[name + "_area"].append(area(path))
                fields[name + "_end"].append(path[:, -1] - path[:, 0])
    return rows, {k: np.stack(v) for k, v in fields.items()}


def evaluate():
    rows, fields = load()
    labels = np.array([r["label"] for r in rows])
    summary = {}
    detail = {}
    for teach, evaluate_on in [*((k, k) for k in PAIRS), ("push", "pull"), ("pull", "push")]:
        train = np.concatenate([np.flatnonzero(labels == c)[:3] for c in PAIRS[teach]])
        test = np.flatnonzero(np.isin(labels, PAIRS[evaluate_on]) & ~np.isin(np.arange(len(rows)), train))
        train_y = np.where(labels[train] == PAIRS[teach][0], 1, -1)
        test_y = np.where(labels[test] == PAIRS[evaluate_on][0], 1, -1)
        assert not set(train) & set(test)
        key = f"{teach}_to_{evaluate_on}"
        scores, parities = {}, {}
        for name, value in fields.items():
            if value.ndim == 2:
                scores[name] = centroid(value[train], train_y, value[test])
            else:
                prog = enroll(value[train], train_y)
                scores[name] = prog.score(value[test])
                parities[name] = prog.parity
                scores[name + "_ordinary"] = centroid(value[train, 0], train_y, value[test, 0])
        summary[key] = {k: float(np.mean([correct(v, test_y)[test_y == s].mean() for s in (-1, 1)]))
                        for k, v in scores.items()}
        detail[key] = dict(train=[rows[i]["sha256"] for i in train], test=[rows[i]["sha256"] for i in test],
                           signs=test_y.tolist(), parity=parities, decisions={k: np.sign(v).astype(int).tolist()
                                                                            for k, v in scores.items()})
    for key, data in (("rgb_results", summary), ("rgb_trials", detail)):
        (ROOT / f"{key}.json").write_text(json.dumps(data, indent=2 if key == "rgb_results" else None) + "\n", encoding="utf-8", newline="\n")
    for k, v in summary.items():
        print(k, {name: round(v[name], 3) for name in ("pooled", "pooled_end", "pixel_end", "clip_end", "clip_area")})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
