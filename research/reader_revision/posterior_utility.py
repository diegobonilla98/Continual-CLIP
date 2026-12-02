import json
from functools import lru_cache
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.reader_diagnosis.cube import BITS, ELIGIBLE, FAMILY_COUNTS, IDS, TABLES, TOLERANCE
from research.reader_diagnosis.cube import draws, predictions, states
from research.reader_diagnosis.food_study import write_json
from research.reader_revision.datasets import ROOT


NONE = "uniform_tables"
POLICIES = ("uniform_tables", "uniform_orbits", "short_dependence")
OUTCOMES = ("existing_adaptive", "existing_uniform", "interaction", "posterior_reader", "posterior_bayes",
            "posterior_certainty", "conditional_adaptive_gain", "marginal_adaptive_gain")


def build_priors(orbits):
    eligible = np.zeros(256)
    eligible[ELIGIBLE] = 1
    _, identities, count = np.unique(orbits, return_inverse=True, return_counts=True)
    toggled = IDS[:, None] ^ np.array([4, 2, 1])
    essential = (TABLES[ELIGIBLE, :, None] != TABLES[ELIGIBLE][:, toggled]).any(axis=1).sum(axis=1)
    complexity = eligible.copy()
    complexity[ELIGIBLE] = .5**essential
    family = np.array([FAMILY_COUNTS[code] for code in range(256)], dtype=float)
    orbit_equal = eligible.copy()
    orbit_equal[ELIGIBLE] /= count[identities]
    return {name: v/v.sum() for name, v in zip((*POLICIES, "historical_families"),
                                               (eligible, orbit_equal, complexity, family))}


def posterior_masses(seen, signed_positive, prior):
    tables = TABLES[ELIGIBLE]
    n_pos = tables.sum(axis=1)
    n_neg = 8-n_pos
    matches = (ELIGIBLE & seen) == signed_positive
    available = (BITS & seen) == 0
    pos_seen = int(signed_positive).bit_count()
    neg_seen = int(seen).bit_count() - pos_seen
    likelihood = prior[ELIGIBLE]*matches / (n_pos*n_neg*(n_pos-1.)**4*(n_neg-1.)**4)
    positive = (likelihood*(n_neg-neg_seen)) @ tables
    negative = (likelihood*(n_pos-pos_seen)) @ (1-tables)
    total = (positive+negative)[available].sum()
    posterior = (positive-negative)*available/total
    rule_probability = likelihood*(n_pos-pos_seen)*(n_neg-neg_seen)
    rule_probability /= rule_probability.sum()
    return posterior, rule_probability


def weighted_prediction(margins, posterior):
    sign = np.where(abs(margins) <= TOLERANCE, 0., np.sign(margins))
    expected = .5 + .5*(sign @ posterior)
    reader = int(np.argmax(expected[3:]))
    if expected[reader+3]-expected[2] <= TOLERANCE:
        selected = sign[2]
    else:
        selected = sign[reader+3]
    return selected, sign, float(expected[0]-expected[2])


def main():
    structure = json.loads((ROOT / "structure.json").read_bytes())
    orbits = np.asarray(structure["npn"])
    marginal = np.asarray(structure["contrasts"]["weighting"]["predictions"]["full"])
    priors = build_priors(orbits)
    counts, indices, occupied = states()
    margins, _, _ = predictions(indices)
    powers = 9**IDS
    row_index = {int(code): i for i, code in enumerate(counts @ powers)}

    @lru_cache(maxsize=None)
    def episode_state(row, pos_mask):
        seen = occupied[row]
        result = []
        for name in POLICIES:
            posterior, weights = posterior_for_pattern(seen, pos_mask, name)
            choice, signs, conditional = weighted_prediction(margins[row, :, :, pos_mask], posterior)
            result.append((signs[0], signs[2], signs[1], choice, np.sign(posterior),
                           np.linalg.norm(posterior, 1), conditional, float(weights @ marginal)))
        return result

    @lru_cache(maxsize=None)
    def posterior_for_pattern(seen, pos_mask, name):
        posterior, weights = posterior_masses(seen, pos_mask, priors[name])
        if name == NONE:
            np.testing.assert_allclose(posterior, 0, atol=TOLERANCE, rtol=0)
        posterior[abs(posterior) <= TOLERANCE] = 0.
        return posterior, weights

    by_rule = []
    for code in ELIGIBLE:
        positive = IDS[TABLES[code] == 1]
        negative = IDS[TABLES[code] == 0]
        totals = np.zeros((len(POLICIES), len(OUTCOMES)))
        for p, n in product(positive, negative):
            pos, pos_masks, wp = draws(tuple(positive[positive != p]), 4)
            neg, _, wn = draws(tuple(negative[negative != n]), 4)
            for i, j in product(range(len(pos)), range(len(neg))):
                row = row_index[int((pos[i]+neg[j]) @ powers)]
                evidence = episode_state(row, int(pos_masks[i]))
                mass = wp[i]*wn[j]/(len(positive)*len(negative))
                for position, state in enumerate(evidence):
                    signs = np.stack(state[:5])
                    outcome = .5+.25*(signs[:, p] - signs[:, n])
                    totals[position] += mass * np.r_[outcome, state[5:]]
        by_rule.append(totals)
    by_rule = np.stack(by_rule)
    all_results = {}
    for evaluation, prior in priors.items():
        expected = np.einsum("i,ijk->jk", prior[ELIGIBLE], by_rule)
        all_results[evaluation] = {learner: dict(zip(OUTCOMES, row.tolist()))
                                   for learner, row in zip(POLICIES, expected)}
    for stats in all_results[NONE].values():
        np.testing.assert_allclose([stats[name] for name in OUTCOMES[:5]], .5, atol=TOLERANCE, rtol=0)
    for generator in all_results:
        print(generator, {model: {key: round(value, 6) for key, value in stats.items()
                                  if key in ("posterior_reader", "posterior_bayes", "existing_adaptive")}
                          for model, stats in all_results[generator].items()}, flush=True)
    write_json(ROOT / "posterior_utility.json", dict(
        assumes_true_bits=True, model_priors={k: v.tolist() for k, v in priors.items()},
        summary=all_results, codes=ELIGIBLE.tolist(), methods=POLICIES, endpoints=OUTCOMES,
        by_rule=by_rule.tolist()))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
