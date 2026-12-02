import json
from functools import lru_cache
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import BITS, ELIGIBLE, IDS, TABLES
from research.reader_diagnosis.food_study import write_json
from research.reader_diagnosis.teaching import coverage
from research.reader_revision.datasets import ROOT
from research.reader_revision.posterior_utility import build_priors, posterior_masses


VARIANTS = ("labels_only", "teaching_only", "query_only", "joint_teaching_and_query")
TOL = 1e-10


def complexity(include_xor):
    variables = CELLS.T @ BITS
    table_codes = np.arange(256)
    cost = np.full(256, 1000)
    cost[variables] = 1
    operators = [np.bitwise_and, np.bitwise_or]
    if include_xor:
        operators.append(np.bitwise_xor)
    for _ in range(5):
        length = 1+cost[:,None]+cost[None,:]
        improved = np.minimum(cost, 1+cost[255 ^ table_codes])
        for op in operators:
            np.minimum.at(improved, op.outer(table_codes, table_codes).ravel(), length.ravel())
        cost = improved
    assert (cost[ELIGIBLE] < 1000).all()
    return cost


def formula_priors(orbits):
    options = {}
    for allow_xor in (False, True):
        costs = complexity(allow_xor)
        label = "and_or_not_xor" if allow_xor else "and_or_not"
        for penalty in (.5, 1., 2.):
            candidate = np.zeros(256)
            weight = np.exp(-penalty*costs[ELIGIBLE])
            for orbit in np.unique(orbits):
                group = orbits == orbit
                weight[group] = np.mean(weight[group])
            candidate[ELIGIBLE] = weight/weight.sum()
            options[f"{label}_{penalty}"] = candidate
    return options


def prediction(prior, seen, direct):
    h = TABLES[ELIGIBLE]
    compatible = prior[ELIGIBLE]*((ELIGIBLE & seen) == direct)
    counts = h.sum(axis=1)
    n_neg = 8-counts
    obs_pos = int(direct).bit_count()
    obs_neg = int(seen).bit_count()-obs_pos
    likelihood_teach = (counts-obs_pos)*(n_neg-obs_neg)/(counts*n_neg*(counts-1.)**4*(n_neg-1.)**4)
    query_prior = (compatible/counts) @ h - (compatible/n_neg) @ (1-h)
    query_prior /= np.maximum((compatible/counts) @ h + (compatible/n_neg) @ (1-h), 1e-100)
    label_margin = compatible @ (2*h-1) / compatible.sum()
    teach_mass = compatible*likelihood_teach
    teach_margin = teach_mass @ (2*h-1) / teach_mass.sum()
    joint_margin, _ = posterior_masses(seen, direct, prior)
    scores = np.stack((label_margin, teach_margin, query_prior, joint_margin))
    return np.where(abs(scores) <= TOL, 0., np.sign(scores))


def main():
    structure = json.loads((ROOT / "structure.json").read_bytes())
    orbits = np.asarray(structure["npn"])
    generating = build_priors(orbits)
    options = {k: v for k,v in generating.items() if k != "historical_families"}
    options.update(formula_priors(orbits))

    @lru_cache(maxsize=None)
    def fit(seen, pos):
        return np.stack([prediction(prior, seen, pos) for prior in options.values()])

    outcomes = []
    for code in ELIGIBLE:
        eligible_pos = IDS[TABLES[code] == 1]
        eligible_neg = IDS[TABLES[code] == 0]
        scores = np.zeros((len(options), len(VARIANTS)))
        for p,n in product(eligible_pos, eligible_neg):
            positive, wp = coverage(int(code ^ BITS[p]), 4)
            negative, wn = coverage(int((255 ^ code) ^ BITS[n]), 4)
            for i,j in product(range(len(wp)), range(len(wn))):
                fitted = fit(int(positive[i] | negative[j]), int(positive[i]))
                acc = .5+.25*(fitted[:,:,p]-fitted[:,:,n])
                scores += wp[i]*wn[j]*acc/(len(eligible_pos)*len(eligible_neg))
        outcomes.append(scores)
    evidence = np.stack(outcomes)
    summaries = {}
    for name, prior in generating.items():
        aggregates = np.einsum("i,ijk->jk", prior[ELIGIBLE], evidence)
        summaries[name] = {key: dict(zip(VARIANTS, values.tolist())) for key, values in zip(options, aggregates)}
    for spec in summaries["uniform_tables"].values():
        np.testing.assert_allclose(list(spec.values()), .5, rtol=0, atol=TOL)
    print(summaries["uniform_orbits"], flush=True)
    write_json(ROOT / "prior_ablation.json", dict(variants=VARIANTS, codes=ELIGIBLE.tolist(),
                                                 prior_names=list(options), summaries=summaries, by_table=evidence.tolist()))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
