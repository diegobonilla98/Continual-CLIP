import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.banks import bank, fit, fitted
from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import ELIGIBLE, TABLES
from research.reader_diagnosis.food_study import accuracy, write_json
from research.reader_revision.datasets import FEATURE_CACHE, ROOT, sha256


SEED = 615109
ENCODERS = ("siglip", "clip", "dino", "hand")
GEOMETRIES = tuple(product((0., .6, .9, .98), (0., .15, .4)))
SYNTHETIC_BLOCKS = 4
EXEMPLARS_PER_ROLE = 38
SOURCE = ROOT / "inat_sources.json"
METHODS = ("adaptive", "uniform", "interaction")
ENDPOINTS = ("interaction", "weighting")


def sources_and_cells(seed, pools, code):
    rng = np.random.default_rng(seed)
    options = [np.flatnonzero(TABLES[code] == label) for label in (0, 1)]
    omitted = np.array([rng.choice(cells) for cells in options])
    cells = np.concatenate([rng.choice(possible[possible != hold], 4)
                            for possible, hold in zip(options, omitted)])
    draw = [iter(rng.permutation(pool[0])) for pool in pools]
    support = np.array([[next(draw[value]) for value in bits] for bits in CELLS[cells]])
    gallery = np.stack([rng.choice(pool[1], 12, replace=False).reshape(4, 3) for pool in pools], axis=1)
    queries = gallery[:, CELLS, np.arange(3)].reshape(-1, 3)
    assert len(np.unique(support)) == 24 and len(np.unique(queries)) == 24
    assert np.intersect1d(support, queries).size == 0
    expected = np.concatenate((CELLS[cells], np.tile(CELLS, (4, 1))))
    return np.concatenate((support, queries)), cells, omitted, expected


def paired_predictors(stack, target):
    grams, linear = bank(stack)
    weights, readers = fitted(grams, target)
    n = len(target)
    cross = .4*linear + .35*linear**2 + .25*linear**3
    interaction = cross[n:, :n] @ fit(cross[:n, :n], target, .03)
    return np.stack((weights @ readers, readers.mean(axis=0), interaction))


def withheld(predictions, target, omitted):
    return np.array([accuracy(p, target)[omitted].mean() for p in predictions])


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def calibrated_geometry(photos):
    means = np.stack([group.mean(axis=0) for group in photos])
    sigma = [float((len(group)*np.dot(mean, mean)-1)/(len(group)-1)) for group, mean in zip(photos, means)]
    norm_squared = np.clip(sigma, 0., 1.)
    similarity = float(means[0] @ means[1])
    max_cross = float(np.sqrt(np.prod(norm_squared)))
    cross = np.clip(similarity, -max_cross, max_cross)
    moment = np.diag(norm_squared)
    moment[0, 1] = moment[1, 0] = cross
    values, eigvectors = np.linalg.eigh(moment)
    centers = eigvectors * np.sqrt(np.maximum(values, 0.))
    prototypes = unit(means)
    spread = []
    for group, mean in zip(photos, means):
        singular = np.linalg.svd(group-mean, compute_uv=False)**2
        spread.append(float(singular.sum()**2 / max(np.sum(singular**2), 1e-12)))
    return centers, prototypes, dict(mean_cross_raw=similarity, centroid_cosine=float(prototypes[0] @ prototypes[1]),
                                     estimated_within=norm_squared.tolist(), effective_dim=spread,
                                     cross_clipped=bool(abs(similarity) > max_cross))


def orthogonal_residual(sample_ids, bits, centers):
    positions = np.unique(sample_ids, return_inverse=True)[1].reshape(sample_ids.shape)
    basis = np.eye(positions.max()+1)[positions]
    moment = centers[bits]
    scale = np.sqrt(np.maximum(1.-np.sum(moment**2, axis=-1), 0.))
    return np.concatenate((moment, basis * scale[..., None]), axis=-1)


def category_diagnostics(vectors, roles, pools, prototypes):
    row_ids = np.concatenate([group[1] for group in pools])
    score = np.argmax(vectors[row_ids] @ prototypes.T, axis=1)
    nearest = np.concatenate([group[2] for group in pools])
    close = np.argmax(vectors[row_ids] @ vectors[nearest].T, axis=1)
    rates = [float(np.mean(score[roles[row_ids] == i] == i)) for i in (0, 1)]
    overlap = [float(np.mean(roles[nearest][close[roles[row_ids] == i]] != i)) for i in (0, 1)]
    return dict(centroid_balanced_accuracy=float(np.mean(rates)), neighborhood_overlap=float(np.mean(overlap)))


def summarize(trial_blocks, exact):
    truth = np.asarray([block["observed"] for block in trial_blocks])
    estimates = np.asarray([block["moment_prediction"] for block in trial_blocks])
    ideal = np.asarray([block["ideal_same_schedule"] for block in trial_blocks])
    indices = ((0, 2), (0, 1))
    result = {}
    for (first, second), name in zip(indices, ENDPOINTS):
        visual, approx, conditional = [data[:, :, first]-data[:, :, second] for data in (truth, estimates, ideal)]
        unconditional = exact[name]
        mean = visual.mean(axis=0)
        result[name] = dict(visual_mean=visual.mean(axis=0).tolist(),
                            mae_ideal_profile=float(np.mean(abs(mean-unconditional))),
                            mae_conditional_profile=float(np.mean(abs(mean-conditional.mean(axis=0)))),
                            mae_moment_profile=float(np.mean(abs(mean-approx.mean(axis=0)))),
                            block_mse_moment=((visual-approx)**2).mean(axis=1).tolist(),
                            block_mse_ideal=((visual-unconditional)**2).mean(axis=1).tolist(),
                            block_mse_conditional=((visual-conditional)**2).mean(axis=1).tolist(),
                            block_mae_moment=((abs(visual-approx)).mean(axis=1)).tolist())
    return result


def evaluate_block(pools, fields, block_id):
    roles = np.empty(sum(len(group) for pair in pools for group in pair), dtype=int)
    for role, groups in enumerate(pools):
        for rows in groups:
            roles[rows] = role
    geometry = {}
    receipts = {name: dict(observed=[], ideal_same_schedule=[], moment_prediction=[]) for name in fields}
    for name, vectors in fields.items():
        centers, prototypes, details = calibrated_geometry([vectors[group[2]] for group in pools])
        details.update(category_diagnostics(vectors, roles, pools, prototypes))
        geometry[name] = centers
        receipts[name]["geometry"] = details
    for code in ELIGIBLE:
        seed = SEED + 100000 * block_id + int(code)
        idx, cells, omitted, bits = sources_and_cells(seed, pools, code)
        np.testing.assert_array_equal(bits, roles[idx])
        labels = 2*TABLES[code]-1
        ideal = withheld(paired_predictors(np.eye(2)[bits], labels[cells]), labels, omitted)
        for name, vectors in fields.items():
            observed = withheld(paired_predictors(vectors[idx], labels[cells]), labels, omitted)
            stylized = orthogonal_residual(idx, bits, geometry[name])
            counterfactual = withheld(paired_predictors(stylized, labels[cells]), labels, omitted)
            receipts[name]["observed"].append(observed.tolist())
            receipts[name]["ideal_same_schedule"].append(ideal.tolist())
            receipts[name]["moment_prediction"].append(counterfactual.tolist())
    return receipts


def inat_geometry(reference, phase):
    cache = FEATURE_CACHE / f"inat_{phase}.npz"
    receipt = json.loads((ROOT / f"inat_{phase}_cache.json").read_bytes())
    assert sha256(cache) == receipt["vectors_sha256"] and sha256(SOURCE) == receipt["source_sha256"]
    source = json.loads(SOURCE.read_bytes())
    blocks = [b for b in source["blocks"] if b["phase"] == phase]
    with np.load(cache) as data:
        features = {key: data[key].astype(np.float64) for key in ENCODERS}
    output = {name: [] for name in ENCODERS}
    start = 0
    for block in blocks:
        rows = block["rows"]
        pools = tuple(tuple(np.array([i for i, row in enumerate(rows)
                                     if row["role"] == role and row["pool"] == part])
                            for part in range(3)) for role in (0, 1))
        stop = start + len(rows)
        fields = {name: field[start:stop] for name, field in features.items()}
        replies = evaluate_block(pools, fields, block["index"])
        for encoder, values in replies.items():
            output[encoder].append(dict(block=block["index"], tier=block["tier"], **values))
        start = stop
        print("iNaturalist", phase, "block", block["index"], block["tier"], flush=True)
    assert start == receipt["count"]
    return dict(status=phase, summaries={key: summarize(records, reference) for key, records in output.items()}, blocks=output)


def synthetic(reference):
    identifiers = np.arange(2*EXEMPLARS_PER_ROLE).reshape(2, EXEMPLARS_PER_ROLE)
    pools = tuple((rows[:24], rows[24:36], rows[36:]) for rows in identifiers)
    roles = np.repeat([0, 1], EXEMPLARS_PER_ROLE)
    records = {}
    for rho, noise in GEOMETRIES:
        cases = []
        centers = np.sqrt(1-noise)*np.array([[1., 0.], [rho, np.sqrt(1.-rho**2)]])
        for block in range(SYNTHETIC_BLOCKS):
            output = {name: dict(observed=[], moment_prediction=[], ideal_same_schedule=[])
                      for name in ("isotropic_64", "anisotropic_16")}
            rng = np.random.default_rng(SEED + 23*block)
            fields = {}
            for name, dimension in (("isotropic_64", 64), ("anisotropic_16", 16)):
                random = rng.normal(size=(len(roles), dimension))
                if name == "anisotropic_16":
                    random[:, :2] *= 4
                fields[name] = np.column_stack((centers[roles], np.sqrt(noise)*unit(random)))
            for code in ELIGIBLE:
                idx, cells, omitted, bits = sources_and_cells(SEED + 100000*block + int(code), pools, code)
                labels = 2*TABLES[code]-1
                ideal = withheld(paired_predictors(np.eye(2)[bits], labels[cells]), labels, omitted)
                moment = orthogonal_residual(idx, bits, centers)
                expected = withheld(paired_predictors(moment, labels[cells]), labels, omitted)
                for name, vectors in fields.items():
                    score = withheld(paired_predictors(vectors[idx], labels[cells]), labels, omitted)
                    for metric, value in (("observed",score), ("ideal_same_schedule",ideal),
                                          ("moment_prediction",expected)):
                        output[name][metric].append(value.tolist())
            cases.append(output)
        records[f"{rho}/{noise}"] = {name: summarize([data[name] for data in cases], reference) for name in cases[0]}
        print("Synthetic conditions", rho, noise, flush=True)
    write_json(ROOT / "synthetic_geometry.json", dict(conditions=records, visual_blocks=SYNTHETIC_BLOCKS))


def main():
    structure = json.loads((ROOT / "structure.json").read_bytes())
    reference = {key: np.asarray(structure["contrasts"][key]["predictions"]["full"]) for key in ENDPOINTS}
    synthetic(reference)
    if (ROOT / "inat_development_cache.json").is_file():
        write_json(ROOT / "inat_geometry_development.json", inat_geometry(reference, "development"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
