import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.final_study.experiment import FEATURES
from research.final_study.features import ARCHIVES, CACHE, ROOT, unit


def hypothesis_scores(embedding, slots, teaching):
    directions = unit(embedding[teaching[[0, 1], [1, 0]]].mean(axis=0)) - unit(
        embedding[teaching[[0, 1], [0, 1]]].mean(axis=0))
    left, right = (embedding[slots] @ directions).T
    return np.column_stack((right, -left))


def evaluate(dataset):
    trials = json.loads((ROOT / f"{dataset}_trials.json").read_bytes())
    rng = np.random.default_rng(9701)
    rows = []
    n = trials["n_query_cell"]
    with np.load(CACHE / f"{dataset}.npz") as cache:
        feature = {m: cache[m] for m in FEATURES}
    for episode in trials["assignments"]:
        teaching = np.asarray(episode["teaching"]).reshape(4, 16, 2)
        query_data = np.asarray(episode["query"]).reshape(4, n, 2)
        support = teaching[[1, 2], 0]
        diagonal = query_data[[0, 3]].reshape(-1, 2)
        pool = teaching[:, 8:16].reshape(-1, 2)
        available = ~np.isin(pool, support).any(axis=1)
        candidate_cells = np.flatnonzero(available) // 8
        pool = pool[available]
        assert not np.intersect1d(pool, support).size
        assert not np.intersect1d(pool, diagonal).size
        selectors = {"uniform": int(rng.integers(len(pool))),
                     "oracle": int(np.flatnonzero(np.isin(candidate_cells, [0, 3]))[0])}
        for name, vector in feature.items():
            score = hypothesis_scores(vector, pool, support)
            selectors[name] = int(np.argmax(abs(np.tanh(5 * score[:, 0]) - np.tanh(5 * score[:, 1]))))
        evaluation_scores = hypothesis_scores(feature["siglip"], diagonal, support)
        pool_scores = hypothesis_scores(feature["siglip"], pool, support)
        choices = np.array(list(product(range(2), repeat=2)))[candidate_cells]
        answers = np.column_stack((choices[:, 1], 1 - choices[:, 0]))
        y = 2*np.concatenate((np.repeat([[0, 1]], n, axis=0), np.repeat([[1, 0]], n, axis=0)))-1
        for selector, ix in selectors.items():
            for intended in (0, 1):
                evidence = (2 * answers[ix, intended] - 1) * pool_scores[ix]
                selected = np.flatnonzero(np.isclose(evidence, evidence.max(), atol=1e-10, rtol=0))
                decisions = np.sign(evaluation_scores[:, selected])
                accuracy = ((1 + decisions * y[:, intended, None])/2).mean()
                rows.append(dict(block=episode["block"], repeat=episode["repeat"], selector=selector,
                                 intended=intended, cell=int(candidate_cells[ix]),
                                 informative=bool(candidate_cells[ix] in (0, 3)),
                                 select_accuracy=float(np.mean(selected == intended)),
                                 query_accuracy=float(accuracy)))
    results = {}
    for selector in ("uniform", "oracle", *FEATURES):
        match = [row for row in rows if row["selector"] == selector]
        results[selector] = {k: float(np.mean([r[k] for r in match]))
                             for k in ("informative", "select_accuracy", "query_accuracy")}
    blocks = sorted({row["block"] for row in rows})
    sample = np.random.default_rng(20261201).integers(len(blocks), size=(10000, len(blocks)))
    contrasts = {}
    for selector in ("clip", "siglip", "hand", "random", "oracle"):
        values = []
        for block in blocks:
            score = [np.mean([row["query_accuracy"] for row in rows
                              if row["block"] == block and row["selector"] == method])
                     for method in (selector, "uniform")]
            values.append(score[0] - score[1])
        values = np.asarray(values)
        contrasts[selector] = dict(mean=float(values.mean()), intervals=np.quantile(values[sample].mean(axis=1), [.025, .975]).tolist())
    return dict(results=results, contrasts_vs_uniform=contrasts, trials=rows)


def main():
    report = {name: evaluate(name) for name in ARCHIVES}
    (ROOT / "bridge_results.json").write_text(json.dumps(report, separators=(",", ":"))+"\n",
                                              encoding="utf-8", newline="\n")
    for d, value in report.items():
        print(d, value["results"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
