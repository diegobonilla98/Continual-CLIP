import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.grammar import assignments
from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import BITS, ELIGIBLE, FAMILY_COUNTS, TABLES
from research.reader_diagnosis.food_features import CACHE, ROOT
from research.reader_diagnosis.food_study import FIXED_PROBABILITY, grammars, paired_interval, read_arrays, score, write_json


def posterior_score(membership, labels, codes, prior):
    predictions = membership @ TABLES[codes].T
    sign_likelihood = np.where(labels[:, None] == 1, predictions[:len(labels)], 1-predictions[:len(labels)])
    masses = np.prod(FIXED_PROBABILITY + (1 - 2*FIXED_PROBABILITY)*sign_likelihood, axis=0)*prior
    return 2*predictions[len(labels):] @ (masses/masses.sum()) - 1


def oracle(cells, labels, codes, prior, aware):
    rules = TABLES[codes]
    consistent = (rules[:, cells] == (labels == 1)).all(axis=1)
    if not aware:
        weights = prior * consistent
        return 2*(weights @ rules)/weights.sum()-1
    n_pos = rules.sum(axis=1)
    n_neg = 8-n_pos
    home_pos = len(np.unique(cells[labels == 1]))
    home_neg = len(np.unique(cells[labels == -1]))
    remaining = np.ones(8, dtype=bool)
    remaining[cells] = False
    odds = prior * consistent / (n_pos*n_neg*(n_pos-1.)**4*(n_neg-1.)**4)
    positive = (odds*(n_neg-home_neg)) @ rules[:, remaining]
    negative = (odds*(n_pos-home_pos)) @ (1-rules[:, remaining])
    margins = np.zeros(8)
    margins[remaining] = np.divide(positive-negative, positive+negative, out=np.zeros_like(positive),
                                   where=positive+negative > 0)
    return margins


def soft_partition_accuracy(membership, bit_cells):
    marginals = membership @ CELLS
    signs = np.where(CELLS[bit_cells], 1, -1)
    direction = np.sign(np.sum((marginals[:8]-.5)*signs[:8]))
    return float((.5 + .5*np.sign((marginals[8:]-.5)*signs[8:])*direction).mean())


def equalize_roles(codes, prior):
    weight = np.zeros(256)
    weight[codes] = prior
    reversed_codes = TABLES[:, ::-1] @ BITS
    average = (weight + weight[reversed_codes]) / 2
    nonzero = np.flatnonzero(average)
    return nonzero, average[nonzero]


def summarize(trials):
    keys = [name for name in trials[0] if name not in ("block", "family", "code")]
    output = {}
    for family in ("all", *sorted({r["family"] for r in trials})):
        episodes = [r for r in trials if family in ("all", r["family"])]
        blocks = sorted({r["block"] for r in episodes})
        stats = {name: [np.mean([r[name] for r in episodes if r["block"] == block]) for block in blocks]
                 for name in keys}
        output[family] = dict(scores={name: paired_interval(values)["mean"] for name, values in stats.items()},
                              exact_improvement={prior: paired_interval(np.array(stats[f"perfect_{prior}"]) -
                                                                        stats[f"visual_{prior}"])
                                                 for prior in ("matched", "generic")})
    return output


def main():
    test = json.loads((ROOT / "food_test.json").read_bytes())
    manifest = json.loads((ROOT / "food_manifest.json").read_bytes())
    arrays = read_arrays(CACHE / "food_features.npz", manifest["feature_sha256"])
    row_index = {index: i for i, index in enumerate(arrays["indices"])}
    catalog = grammars()
    generic = test["lock"]["generic"]
    catalog["generic_role_average"] = equalize_roles(*catalog[generic])
    catalog["full_depth_role_average"] = equalize_roles(*catalog["grammar_5_2.0"])
    generating_codes = np.array(sorted(FAMILY_COUNTS))
    family_prior = np.asarray([FAMILY_COUNTS[k] for k in generating_codes])
    trials = []
    for row in test["episodes"]:
        cells, omitted = np.asarray(row["cells"]), np.asarray(row["omitted"])
        bit_cells = np.r_[cells, np.tile(np.arange(8), 6)]
        labels = 2*TABLES[row["code"]]-1
        target = labels[cells]
        index = np.array([[row_index[i] for i in board] for board in row["support"]+row["query"]])
        predictions = {}
        memberships = {model: assignments(arrays[model][index], len(target)) for model in ("siglip", "hand", "clip")}
        for model, p in memberships.items():
            predictions[f"partition_{model}"] = soft_partition_accuracy(p, bit_cells)
        exact = np.eye(8)[bit_cells]
        for name, grammar in (("matched", "matched"), ("generic", generic), ("broad", "broad"),
                              ("generic_role_average", "generic_role_average"),
                              ("full_depth_role_average", "full_depth_role_average")):
            codes, prior = catalog[grammar]
            for mode, membership in (("visual", memberships["siglip"]), ("perfect", exact)):
                p = posterior_score(membership, target, codes, prior)
                acc = score(p, labels, cells, omitted)[0]
                if mode == "visual" and grammar in row["accuracy"]:
                    np.testing.assert_allclose(acc, row["accuracy"][grammar][0])
                predictions[f"{mode}_{name}"] = acc
            predictions[f"representable_{name}"] = int(row["code"] in codes)
        for name, codes, prior in (("generator", generating_codes, family_prior),
                                   ("uniform", ELIGIBLE, np.ones(len(ELIGIBLE)))):
            for mode, aware in (("sign_policy", True), ("labels_only", False)):
                p = np.tile(oracle(cells, target, codes, prior, aware), 6)
                predictions[f"{name}_{mode}"] = score(p, labels, cells, omitted)[0]
        trials.append(dict(block=row["block"], family=row["family"], code=row["code"], **predictions))
    findings = summarize(trials)
    write_json(ROOT / "food_mechanism.json", dict(summary=findings, episodes=trials))
    print(findings["all"]["scores"])
    for family in findings:
        print(family, {k: round(v, 3) for k, v in findings[family]["scores"].items()
                       if k in ("visual_generic", "perfect_generic", "representable_generic", "perfect_matched")})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
