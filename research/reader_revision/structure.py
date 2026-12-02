import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from research.confirmation.banks import bank
from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import BITS, ELIGIBLE, FAMILY_COUNTS, SIGNS, TABLES, WALSH
from research.reader_diagnosis.food_study import ROOT as ARCHIVE, paired_interval, write_json


ROOT = Path(__file__).resolve().parent
QUANTIZATION = 1e-10
EIGEN_GROUPS = (slice(0, 1), slice(1, 4), slice(4, 7), slice(7, 10), slice(10, 13), slice(13, 14))
SPECTRAL_PENALTY = .05
CONTRASTS = {"interaction": ("adaptive", "interaction"), "weighting": ("adaptive", "uniform")}


def cube_symmetries(kernels):
    vertex_ids = CELLS @ np.array([4, 2, 1])
    basis = [CELLS[:, p] @ np.array([4, 2, 1]) for p in permutations(range(3))]
    assert len({tuple(order) for order in basis}) == 6
    expected = [order ^ flip for order in basis for flip in vertex_ids]
    np.testing.assert_array_equal(np.unique(expected, axis=0).shape, (48, 8))
    joint = kernels[0]
    assert all(not np.allclose(np.sort(joint.ravel()), np.sort(other.ravel()), rtol=0, atol=QUANTIZATION)
               for other in kernels[1:])
    exact_isometries = [p for p in permutations(vertex_ids) if
                        np.allclose(joint[np.ix_(p, p)], joint, rtol=0, atol=QUANTIZATION)]
    assert set(exact_isometries) == {tuple(p) for p in expected}
    preserved = []
    for candidate in expected:
        mapped = kernels[:, candidate[:, None], candidate[None, :]]
        distance = np.max(abs(mapped[:, None] - kernels[None]), axis=(2, 3))
        matches = distance <= QUANTIZATION
        if np.all(matches.any(axis=1)) and np.all(matches.any(axis=0)):
            assert (matches.sum(axis=1) == 1).all()
            preserved.append(candidate)
    identities = {tuple(p) for p in preserved}
    assert all(tuple(first[second]) in identities for first in preserved for second in preserved)
    return expected, preserved


def orbit_labels(symmetries):
    transformed = np.array([TABLES[:, p] @ BITS for p in symmetries])
    return np.minimum(transformed, transformed ^ 255).min(axis=0)


def spectral_descriptors(kernels, codes):
    degrees = CELLS.sum(axis=1)
    walsh_variance = (SIGNS[codes] @ WALSH / 8)**2
    energy = np.stack([walsh_variance[:, degrees == i].sum(axis=1) for i in range(4)], axis=1)
    degree = (energy > QUANTIZATION) @ (1 << np.arange(4))
    max_degree = np.floor(np.log2(degree)).astype(int)
    energy_keys = np.rint(64 * energy).astype(int)
    kernel_alignment = np.einsum("ni,kij,nj->nk", SIGNS[codes], kernels, SIGNS[codes])
    kernel_alignment /= 8 * np.trace(kernels, axis1=1, axis2=2)
    alignment = np.column_stack([function(kernel_alignment[:, group], axis=1)
                                 for group in EIGEN_GROUPS for function in (np.mean, np.max)])
    return max_degree, energy_keys, np.column_stack((energy, alignment))


def grouped_prediction(keys, values):
    keys = np.asarray(keys)
    _, group_index = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(group_index)
    average = np.bincount(group_index, weights=values) / counts
    return average[group_index], len(counts)


def alignment_prediction(features, outcomes, groups):
    out = np.empty(len(features))
    for group in np.unique(groups):
        test = groups == group
        train = features[~test]
        center = train.mean(axis=0)
        scale = np.maximum(train.std(axis=0), QUANTIZATION)
        x = (train-center)/scale
        y = outcomes[~test]
        fit = np.linalg.solve(x.T @ x / len(x) + SPECTRAL_PENALTY*np.eye(x.shape[1]),
                              x.T @ (y-y.mean()) / len(x))
        out[test] = y.mean() + ((features[test]-center)/scale) @ fit
    return out


def comparisons(target, predictions, masks, pair_blocks):
    output = {}
    for name, mask in masks.items():
        truth = target[mask]
        output[name] = results = {}
        for predictor, prediction in predictions.items():
            estimate = prediction[mask]
            residual = truth-estimate
            decisive = (abs(estimate) >= .02) & (abs(truth) >= .02)
            slope = pearson = spearman = None
            if estimate.std() > QUANTIZATION and truth.std() > QUANTIZATION:
                slope = float(np.cov(estimate, truth, ddof=0)[0, 1] / estimate.var())
                pearson = float(np.corrcoef(estimate, truth)[0, 1])
                spearman = float(np.corrcoef(rankdata(estimate), rankdata(truth))[0, 1])
            row = dict(n_tables=int(mask.sum()), mae=float(np.mean(abs(residual))),
                       mse=float(np.mean(residual**2)), bias=float(-residual.mean()), pearson=pearson,
                       spearman=spearman, calibration_slope=slope,
                       decisive_tables=int(decisive.sum()),
                       sign_accuracy=float(np.mean(np.sign(estimate[decisive]) == np.sign(truth[decisive])))
                           if decisive.any() else None)
            if pair_blocks is not None:
                residual_base = pair_blocks[:, mask]-estimate
                residual_full = pair_blocks[:, mask]-predictions["full"][mask]
                row["full_squared_error_gain"] = paired_interval((residual_base**2-residual_full**2).mean(axis=1))
            results[predictor] = row
    return output


def main():
    cube = json.loads((ARCHIVE / "cube.json").read_bytes())
    food = json.loads((ARCHIVE / "food_test.json").read_bytes())
    extra = json.loads((ROOT / "food_readers.json").read_bytes())
    codes = ELIGIBLE
    kernels, _ = bank(np.eye(2)[CELLS])
    np.testing.assert_allclose(np.linalg.eigvalsh(kernels).min(), 0, atol=QUANTIZATION)
    symmetries, actual = cube_symmetries(kernels)
    npn = orbit_labels(symmetries)
    actual_classes = orbit_labels(actual)
    np.testing.assert_array_equal(npn, [cube["structure"][str(i)]["orbit"] for i in range(256)])
    np.testing.assert_equal(len(np.unique(npn[codes])), 12)
    degrees, walsh_energy, alignment = spectral_descriptors(kernels, codes)
    np.testing.assert_array_equal((walsh_energy[:, None] == walsh_energy[None]).all(axis=-1),
                                  npn[codes, None] == npn[None, codes])
    masks = {"all": np.ones(len(codes), dtype=bool),
             "outside_original_orbits": ~np.isin(npn[codes], npn[list(FAMILY_COUNTS)]),
             "without_pair_parity_orbit": npn[codes] != npn[int(np.array([0, 0, 1, 1, 1, 1, 0, 0]) @ BITS)]}
    blocks = sorted({row["block"] for row in food["table_grid"]})
    for row in extra["episodes"]:
        assert row["block"] in blocks and row["code"] in codes
    methods = tuple(extra["episodes"][0]["scores"]["siglip"])
    arrays = {encoder: {method: np.array([r["scores"][encoder][method] for r in extra["episodes"]])
                        .reshape(len(blocks), len(codes)) for method in methods}
              for encoder in extra["episodes"][0]["scores"]}
    summaries = {}
    for name, (m1, m2) in CONTRASTS.items():
        exact = np.array([cube["tables"][str(c)]["balanced"][m1]-cube["tables"][str(c)]["balanced"][m2]
                          for c in codes])
        predictors = {"full": exact, "zero": np.zeros_like(exact)}
        groups = {}
        for kind, keys in (("degree", degrees), ("walsh_energy", walsh_energy),
                           ("npn", npn[codes]), ("bank_orbit", actual_classes[codes])):
            predictors[kind], groups[kind] = grouped_prediction(keys, exact)
        predictors["spectral_alignment"] = alignment_prediction(alignment, exact, npn[codes])
        np.testing.assert_allclose(exact, predictors["bank_orbit"], atol=QUANTIZATION, rtol=0)
        comparisons_by_target = {"exact": comparisons(exact, predictors, masks, None)}
        for encoder, scores in arrays.items():
            delta = scores[m1] - scores[m2]
            comparisons_by_target[encoder] = comparisons(delta.mean(axis=0), predictors, masks, delta)
        summaries[name] = dict(groups=groups, predictions={name: v.tolist() for name, v in predictors.items()},
                               scores=comparisons_by_target)
        print(name, "groups", groups, "NPN explained",
              1 - summaries[name]["scores"]["exact"]["all"]["npn"]["mse"]/exact.var(), flush=True)
        for encoder in arrays:
            print(encoder, {key: round(100*v["mae"], 3)
                            for key,v in comparisons_by_target[encoder]["all"].items()}, flush=True)
    finite = {k: np.mean([cube["tables"][str(c)]["balanced"][k] for c in codes])
              for k in ("adaptive", "interaction", "uniform")}
    np.testing.assert_allclose(list(finite.values()), .5, atol=QUANTIZATION, rtol=0)
    aggregate = {encoder: {method: paired_interval(values.mean(axis=1)) for method, values in scores.items()}
                 for encoder, scores in arrays.items()}
    output = dict(status="retrospective Food-101; predictors from exact cube only",
                  full_automorphisms=len(symmetries), bank_automorphisms=len(actual),
                  codes=codes.tolist(), npn=npn[codes].tolist(), bank_orbits=actual_classes[codes].tolist(),
                  exact_aggregate=finite, visual_aggregate=aggregate, contrasts=summaries)
    write_json(ROOT / "structure.json", output)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
