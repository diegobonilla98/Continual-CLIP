import json
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.banks import BASE_LAMBDA, NAMES, bank, fitted
from research.confirmation.tasks import CELLS, ORIENTATIONS, RULES
from research.reader_diagnosis.teaching import ROOT, table_code


IDS = np.arange(8)
TABLES = ((np.arange(256)[:, None] >> IDS) & 1).astype(int)
ELIGIBLE = np.flatnonzero((TABLES.sum(axis=1) >= 2) & (TABLES.sum(axis=1) <= 6))
FAMILY_CODES = {name: [table_code(rule[CELLS[:, order] @ np.array([4, 2, 1])])
                       for order in ORIENTATIONS] for name, rule in RULES.items() if name != "single"}
FAMILY_COUNTS = Counter(code for values in FAMILY_CODES.values() for code in values)
POLICIES = ("balanced", "passive", "coverage", "informative")
METRICS = ("adaptive", "interaction", "uniform", "best_reader", "observed_cells", "validation_loss",
           *NAMES)
TOLERANCE = 1e-10
BITS = 1 << IDS
SIGNS = TABLES * 2 - 1
WALSH = (-1.) ** (CELLS @ CELLS.T)
PAIR_IDS = np.asarray(list(combinations(range(8), 2)))
PRIOR = np.zeros(256)
PRIOR[ELIGIBLE] = .5 / len(ELIGIBLE)
for code, count in FAMILY_COUNTS.items():
    PRIOR[code] += .5 * count / FAMILY_COUNTS.total()


def multinomial(shots, counts):
    return factorial(shots) / np.prod([factorial(n) for n in counts])


@lru_cache(maxsize=None)
def compositions(shots, size):
    if size == 1:
        return [(shots,)]
    return [(n, *rest) for n in range(shots + 1) for rest in compositions(shots - n, size - 1)]


@lru_cache(maxsize=None)
def draws(cells, shots):
    counts = np.asarray(compositions(shots, len(cells)))
    masks = (counts > 0) @ BITS[list(cells)]
    distribution = np.asarray([multinomial(shots, row) for row in counts]) / len(cells) ** shots
    expanded = np.zeros((len(counts), 8), dtype=int)
    expanded[:, cells] = counts
    return expanded, masks, distribution


def states():
    counts = np.asarray(compositions(8, 8))
    indices = np.stack([np.repeat(IDS, row) for row in counts])
    occupied = (counts > 0) @ BITS
    return counts, indices, occupied


def predictions(indices):
    kernels, linear = bank(np.eye(2)[CELLS])
    covariances = kernels[:, indices[:, :, None], indices[:, None, :]].transpose(1, 0, 2, 3)
    inverse = np.linalg.inv(covariances + BASE_LAMBDA * np.eye(8))
    labels = SIGNS[:, indices].transpose(1, 2, 0)
    coefficients = inverse @ labels[:, None, :, :]
    loo = labels[:, None] - coefficients / np.diagonal(inverse, axis1=-2, axis2=-1)[..., None]
    loss = np.logaddexp(0., -4 * labels[:, None] * loo).sum(axis=2)
    logits = -loss
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    cov_query = kernels[:, :, indices].transpose(2, 0, 1, 3)
    margins = cov_query @ coefficients
    adaptive = (margins * weights[:, :, None, :]).sum(axis=1)
    uniform = margins.mean(axis=1)
    interaction = .4 * linear + .35 * linear**2 + .25 * linear**3
    inverse_interaction = np.linalg.inv(interaction[indices[:, :, None], indices[:, None, :]] + .03 * np.eye(8))
    interaction_margins = interaction[:, indices].transpose(1, 0, 2) @ (inverse_interaction @ labels)
    for row in (0, len(indices) // 2, len(indices) - 1):
        support = indices[row]
        joined = np.r_[support, IDS]
        explicit_kernels = kernels[:, joined[:, None], joined[None, :]]
        for target in (17, 91, 150):
            w, p = fitted(explicit_kernels, SIGNS[target, support])
            np.testing.assert_allclose(p, margins[row, :, :, target], atol=TOLERANCE)
            np.testing.assert_allclose(w @ p, adaptive[row, :, target], atol=TOLERANCE)
    spectral = np.einsum("ab,kbc,cd->kad", WALSH, kernels, WALSH) / 8
    return (np.concatenate((adaptive[:, None], interaction_margins[:, None],
                            uniform[:, None], margins), axis=1),
            (loss * weights).sum(axis=1), spectral)


@lru_cache(maxsize=None)
def preferences(seen, positive):
    consistent = ((np.arange(256) & seen) == positive)
    weights = PRIOR * consistent
    probability = weights @ TABLES / weights.sum()
    return np.minimum(probability, 1 - probability)


@lru_cache(maxsize=None)
def informative_orders(available, truth):
    frontier = {0: 1.0}
    for _ in range(4):
        next_states = Counter()
        for seen, mass in frontier.items():
            choices = IDS[((available & ~seen) & BITS) != 0]
            scores = preferences(seen, truth & seen)[choices]
            ties = choices[np.isclose(scores, scores.max(), rtol=0, atol=TOLERANCE)]
            for cell in ties:
                next_states[seen | int(BITS[cell])] += mass / len(ties)
        frontier = next_states
    np.testing.assert_allclose(sum(frontier.values()), 1)
    return frontier


@lru_cache(maxsize=None)
def informative_counts(available, truth):
    cells = tuple(IDS[(available & BITS) != 0])
    counts, _, weights = draws(cells, 4)
    frontier = informative_orders(available, truth)
    all_counts = np.concatenate([counts + ((seen & BITS) != 0) for seen in frontier])
    all_weights = (np.array(list(frontier.values()))[:, None] * weights).ravel()
    unique, inverse = np.unique(all_counts, axis=0, return_inverse=True)
    probabilities = np.bincount(inverse, weights=all_weights)
    return unique, ((unique > 0) @ BITS) & truth, probabilities


def distributions(code, available):
    cells = tuple(IDS[(available & BITS) != 0])
    positive = tuple(cell for cell in cells if code & BITS[cell])
    negative = tuple(cell for cell in cells if not code & BITS[cell])
    p, pm, pw = draws(positive, 4)
    n, _, nw = draws(negative, 4)
    counts = (p[:, None] + n).reshape(-1, 8)
    weights = np.outer(pw, nw).ravel()
    balanced = (counts, np.repeat(pm, len(n)), weights)
    counts, mask, weights = draws(cells, 8)
    passive = (counts, mask & code, weights)
    counts, _, weights = draws(cells, 2)
    coverage = (counts + ((available & BITS) != 0), np.full(len(counts), available & code), weights)
    return balanced, passive, coverage, informative_counts(available, code & available)


def exact(counts, occupied, margins, losses):
    powers = 9 ** IDS
    lookup = {int(key): i for i, key in enumerate(counts @ powers)}
    passive_mass = np.zeros((4, len(counts) * 256, 8, 2))
    structured_mass = np.zeros_like(passive_mass)
    results = {}
    for code in ELIGIBLE:
        goal = TABLES[code]
        positive = IDS[goal == 1]
        negative = IDS[goal == 0]
        pairs = list(product(positive, negative))
        averages = np.zeros((4, len(METRICS)))
        for p, n in pairs:
            available = 255 ^ int(BITS[p] | BITS[n])
            for policy, (support, positives, prob) in enumerate(distributions(code, available)):
                rows = np.fromiter((lookup[key] for key in support @ powers), dtype=int, count=len(support))
                signed = margins[rows, :, :, code][:, :, [p, n]] * [1, -1]
                hit = (signed > TOLERANCE) + .5 * (abs(signed) <= TOLERANCE)
                acc = hit.mean(axis=2)
                weights = prob / len(pairs)
                outputs = np.column_stack((acc[:, :3], acc[:, 3:].max(axis=1),
                                           (support > 0).sum(axis=1), losses[rows, code], acc[:, 3:]))
                averages[policy] += weights @ outputs
                states = rows * 256 + positives
                np.testing.assert_array_equal(occupied[rows] & code, positives)
                common = weights / 2
                for target, mass in ((passive_mass, common / len(ELIGIBLE)),
                                     (structured_mass, common * FAMILY_COUNTS[code] / FAMILY_COUNTS.total())):
                    target[policy, states, p, 1] += mass
                    target[policy, states, n, 0] += mass
        results[int(code)] = {policy: dict(zip(METRICS, values.tolist()))
                              for policy, values in zip(POLICIES, averages)}
    for mass in (passive_mass, structured_mass):
        np.testing.assert_allclose(mass.sum(axis=(1, 2, 3)), 1, atol=TOLERANCE)
    ceilings = {key: dict(zip(POLICIES, mass.max(axis=-1).sum(axis=(1, 2)).tolist()))
                for key, mass in (("uniform_eligible", passive_mass), ("flowers_family", structured_mass))}
    return results, ceilings


def structure(spectra, margins, indices):
    permutation_masks = [CELLS[:, order] @ np.array([4, 2, 1]) for order in permutations(range(3))]
    degrees = CELLS.sum(axis=1)
    full = int(np.flatnonzero((indices == IDS).all(axis=1))[0])
    output = {}
    for code, labels in enumerate(TABLES):
        spectrum = WALSH @ SIGNS[code] / 8
        degree = int(max(degrees[spectrum != 0]))
        orbit = set()
        for order in permutation_masks:
            for shift in IDS:
                transformed = table_code(labels[order ^ shift])
                orbit.update((transformed, transformed ^ 255))
        scores = margins[full, :, :, code] * SIGNS[code]
        output[code] = dict(degree=degree, walsh_energy=[float(np.sum(spectrum[degrees == k]**2)) for k in range(4)],
                            orbit=min(orbit), orbit_size=len(orbit),
                            full_accuracy=((scores > TOLERANCE) + .5*(abs(scores) <= TOLERANCE)).mean(axis=1).tolist())
    return output, {name: dict(diagonal=np.diag(matrix).tolist(),
                               off_diagonal_norm=float(np.linalg.norm(matrix - np.diag(np.diag(matrix)))))
                    for name, matrix in zip(NAMES, spectra)}


def main():
    counts, indices, occupied = states()
    margins, losses, spectra = predictions(indices)
    trials, ceilings = exact(counts, occupied, margins, losses)
    geom, spectral = structure(spectra, margins, indices)
    from_balanced = ceilings["flowers_family"]["balanced"]
    np.testing.assert_allclose(from_balanced, .894688957816208, atol=TOLERANCE)
    np.testing.assert_allclose(ceilings["uniform_eligible"]["balanced"], .5, atol=TOLERANCE)
    families = {name: {policy: {key: float(np.mean([trials[code][policy][key] for code in codes]))
                                for key in METRICS} for policy in POLICIES}
                for name, codes in FAMILY_CODES.items()}
    result = dict(ceilings=ceilings, families=families, tables=trials, structure=geom, kernel_spectrum=spectral)
    (ROOT / "cube.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
                                    encoding="utf-8", newline="\n")
    print(ceilings)
    print({name: round(values["balanced"]["adaptive"] - values["balanced"]["interaction"], 6)
           for name, values in families.items()})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
