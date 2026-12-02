import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.banks import BASE_LAMBDA, bank, fit
from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import BITS, ELIGIBLE, FAMILY_CODES, IDS, SIGNS, TOLERANCE, draws, states
from research.reader_diagnosis.teaching import ROOT


def grouped_predictions(counts):
    observed = counts > 0
    gram = bank(np.eye(2)[CELLS])[0]
    output = np.empty((len(counts), 2, 8, 256))
    for row, pattern in enumerate(counts):
        support = IDS[observed[row]]
        multiplicity = pattern[support]
        labels = SIGNS[:, support].T
        cov = gram[:, support[:, None], support[None, :]]
        inv = np.linalg.inv(cov + BASE_LAMBDA * np.diag(1 / multiplicity))
        coefficient = inv @ labels
        loo = labels - coefficient / np.diagonal(inv, axis1=-2, axis2=-1)[..., None]
        loss = np.logaddexp(0., -4 * labels * loo)
        margins = gram[:, :, support] @ coefficient
        for i, factors in enumerate((multiplicity, np.full(len(support), 8/len(support)))):
            evidence = -np.einsum("kcs,c->ks", loss, factors)
            weights = np.exp(evidence - evidence.max(axis=0))
            output[row, i] = np.einsum("kqs,ks->qs", margins, weights / weights.sum(axis=0))
        if row % 211 == 0:
            expanded = np.repeat(support, multiplicity)
            truth = 150
            for i, cell in enumerate(support):
                subset = expanded[expanded != cell]
                explicit = np.array([mat[cell, subset] @ fit(mat[subset[:, None], subset], SIGNS[truth, subset])
                                     for mat in gram])
                np.testing.assert_allclose(loo[:, i, truth], explicit, atol=TOLERANCE)
    return output


def main():
    counts, _, _ = states()
    predictions = grouped_predictions(counts)
    powers = 9 ** IDS
    lookup = {int(key): i for i, key in enumerate(counts @ powers)}
    by_code = {}
    for code in ELIGIBLE:
        labels = SIGNS[code]
        positive = IDS[labels == 1]
        negative = IDS[labels == -1]
        averages = []
        for p, n in product(positive, negative):
            pos, _, wp = draws(tuple(x for x in positive if x != p), 4)
            neg, _, wn = draws(tuple(x for x in negative if x != n), 4)
            counts = (pos[:, None] + neg).reshape(-1, 8)
            weights = np.outer(wp, wn).ravel()
            rows = np.fromiter((lookup[key] for key in counts @ powers), dtype=int, count=len(counts))
            signed = predictions[rows, :, :, code][:, :, [p, n]] * [1, -1]
            acc = ((signed > TOLERANCE) + .5*(abs(signed) <= TOLERANCE)).mean(axis=-1)
            averages.append(weights @ acc)
        by_code[int(code)] = np.mean(averages, axis=0).tolist()
    by_family = {name: np.mean([by_code[code] for code in codes], axis=0).tolist()
                 for name, codes in FAMILY_CODES.items()}
    results = dict(methods=["drop_cell_keep_instance_weight", "drop_cell_use_equal_cell_weight"],
                   families=by_family, tables=by_code)
    (ROOT / "grouped_cube.json").write_text(json.dumps(results, separators=(",", ":"), allow_nan=False) + "\n",
                                            encoding="utf-8", newline="\n")
    print(by_family)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
