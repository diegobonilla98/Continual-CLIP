import json
import time
from pathlib import Path

import numpy as np
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from research.confirmation.banks import NAMES, bank, fit, fitted
from research.confirmation.grammar import assignments
from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import BITS, ELIGIBLE, FAMILY_CODES, FAMILY_COUNTS, TABLES
from research.reader_diagnosis.food_features import CACHE, DEVELOPMENT_BLOCKS, ROOT, digest


SEED = 260212
DRAWS = 10000
DEPTHS = (3, 4, 5)
PENALTIES = (.5, 1., 2.)
RIDGES = (.03, .15, 1.)
EPS = 1e-10
FIXED_PROBABILITY = .05
BASELINES = ("uniform", "fixed_prior", "fixed_reader", "centroid", "nearest", "svm",
             *[f"{method}_{ridge}" for method in ("combined", "prior_combined", "interaction") for ridge in RIDGES])


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def complexity():
    initial = np.full(256, 1000)
    for column in CELLS.T:
        initial[int(column @ BITS)] = 1
    codes = np.arange(256)
    result = [initial]
    conjunction = codes[:, None] & codes
    disjunction = codes[:, None] | codes
    for _ in range(max(DEPTHS)):
        previous = result[-1]
        lengths = np.minimum(previous, 1 + previous[codes ^ 255])
        binary = 1 + previous[:, None] + previous
        np.minimum.at(lengths, conjunction.ravel(), binary.ravel())
        np.minimum.at(lengths, disjunction.ravel(), binary.ravel())
        result.append(lengths)
    assert (result[-1][ELIGIBLE] < 1000).all()
    return result


def grammars():
    sizes = complexity()
    matched = set(FAMILY_COUNTS)
    matched |= {int(TABLES[code, ::-1] @ BITS) for code in matched}
    original = np.array(sorted(matched))
    others = sorted(set(ELIGIBLE) - matched, key=lambda i: (sizes[5][i], i))
    unique = np.array(sorted(matched.union(others[::3])))
    return {"matched": (original, np.ones(len(original))), "expanded": (unique, np.ones(len(unique))),
            "broad": (ELIGIBLE, np.ones(len(ELIGIBLE))),
            **{f"grammar_{depth}_{penalty}": (ELIGIBLE[sizes[depth][ELIGIBLE] < 1000],
                np.exp(-penalty * sizes[depth][ELIGIBLE[sizes[depth][ELIGIBLE] < 1000]]))
               for depth in DEPTHS for penalty in PENALTIES}}


def episode(rng, pools, code):
    rule = TABLES[code]
    allowed = [np.flatnonzero(rule == y) for y in (0, 1)]
    omitted = np.array([rng.choice(cells) for cells in allowed])
    cells = np.concatenate([rng.choice(c[c != h], 4) for c, h in zip(allowed, omitted)])
    support_draws = [iter(rng.permutation(pool[0])) for pool in pools]
    support = np.array([[next(support_draws[value]) for value in bits] for bits in CELLS[cells]])
    gallery = np.stack([rng.choice(pool[1], 18, replace=False).reshape(6, 3) for pool in pools], axis=1)
    query = gallery[:, CELLS, np.arange(3)].reshape(-1, 3)
    assert np.unique(support).size == support.size
    assert len(np.unique(query)) == 36 and not np.intersect1d(support, query).size
    return support, query, cells, omitted


def accuracy(margin, labels):
    signed = margin.reshape(-1, 8) * labels
    return ((signed > EPS) + .5 * (abs(signed) <= EPS)).mean(axis=0)


def score(margin, labels, cells, omitted):
    hit = accuracy(margin, labels)
    unique = np.unique(cells)
    observed_signs = labels[unique] == 1
    return [float(hit[omitted].mean()),
            float(.5 * (hit[unique[observed_signs]].mean() + hit[unique[~observed_signs]].mean()))]


def grammar_predictions(vectors, y, catalog):
    start = time.perf_counter()
    membership = assignments(vectors, len(y))
    predictions = membership @ TABLES.T
    y = (y == 1)[:, None]
    evidence = np.log(FIXED_PROBABILITY + (1 - 2*FIXED_PROBABILITY) *
                      np.where(y, predictions[:len(y)], 1-predictions[:len(y)])).sum(axis=0)
    likelihood = np.exp(evidence - evidence.max())
    output = {}
    for name, (codes, prior) in catalog.items():
        weight = likelihood[codes] * prior
        output[name] = 2 * predictions[len(y):, codes] @ (weight / weight.sum()) - 1
    return output, time.perf_counter() - start


def numerical(vectors, y, prior):
    start = time.perf_counter()
    n = len(y)
    kernels, linear = bank(vectors["siglip"])
    w, p = fitted(kernels, y)
    out = {"siglip": w @ p, "uniform": p.mean(axis=0),
           **{f"reader_{name}": value for name, value in zip(NAMES, p)}}
    positive = y == 1
    similarity = linear[n:, :n]
    out["centroid"] = similarity[:, positive].mean(axis=1)-similarity[:, ~positive].mean(axis=1)
    out["nearest"] = similarity[:, positive].max(axis=1)-similarity[:, ~positive].max(axis=1)
    out["svm"] = SVC(kernel="precomputed", C=1.).fit(linear[:n, :n], y).decision_function(similarity)
    covariances = {"combined": kernels.mean(axis=0), "interaction": .4*linear + .35*linear**2 + .25*linear**3}
    if prior is not None:
        weights = np.array(prior["weights"])
        out["fixed_prior"] = weights @ p
        out["fixed_reader"] = out[f"reader_{prior['reader']}"]
        covariances["prior_combined"] = np.tensordot(weights, kernels, axes=1)
    for method, matrix in covariances.items():
        for ridge in RIDGES:
            out[f"{method}_{ridge}"] = matrix[n:, :n] @ fit(matrix[:n, :n], y, ridge)
    for name in ("hand", "clip", "bits"):
        alternate, predictions = fitted(bank(vectors[name])[0], y)
        out[name + "_selector"] = alternate @ p
        if name == "bits":
            out["bits_fit"] = alternate @ predictions
    return out, w, time.perf_counter() - start


def run_episode(arrays, pools, code, seed, catalog, prior, full):
    rng = np.random.default_rng(seed)
    support, query, cells, omitted = episode(rng, pools, code)
    labels = TABLES[code]*2 - 1
    indices = np.concatenate((support, query))
    vectors = {name: arrays[name][indices] for name in ("siglip", "hand", "clip")}
    vectors["bits"] = np.eye(2)[np.concatenate((CELLS[cells], np.tile(CELLS, (6, 1))))]
    assert indices.shape == (56, 3)
    out, weights, numeric_time = numerical(vectors, labels[cells], prior)
    predictions, grammar_time = grammar_predictions(vectors["siglip"], labels[cells], catalog)
    out.update(predictions)
    if full:
        hand, _ = grammar_predictions(vectors["hand"], labels[cells], catalog)
        out.update({"hand_" + name: p for name, p in hand.items()})
    row = dict(code=code, seed=seed, cells=cells.tolist(), omitted=omitted.tolist(), weights=weights.tolist(),
               support=arrays["indices"][support].tolist(), query=arrays["indices"][query].tolist(),
               accuracy={name: score(margin, labels, cells, omitted) for name, margin in out.items()})
    return row, out, [numeric_time, grammar_time]


def pool_indices(manifest, arrays):
    row_indices = {index: i for i, index in enumerate(arrays["indices"])}
    by_label = {}
    for label in {manifest["rows"][i]["category"] for i in row_indices}:
        pair = [[i for i in row_indices if manifest["rows"][i]["category"] == label and
                 manifest["rows"][i]["pool"] == kind] for kind in ("support", "query")]
        by_label[label] = tuple(np.array([row_indices[i] for i in subset]) for subset in pair)
    return by_label


def sample_blocks(manifest, arrays, development, catalog, prior, full):
    by_label = pool_indices(manifest, arrays)
    blocks = range(DEVELOPMENT_BLOCKS) if development else range(DEVELOPMENT_BLOCKS, 50)
    rows, margins, durations = [], [], []
    for block in blocks:
        category = manifest["blocks"][block]
        block_prior = prior[block] if development and prior is not None else prior
        for i, (family, tables) in enumerate(FAMILY_CODES.items()):
            for repeat in range(4):
                seed = SEED + 10000 * block + 100 * i + repeat
                code = tables[np.random.default_rng(seed + 500003).integers(len(tables))]
                labels = category if repeat % 2 == 0 else category[::-1]
                result, out, timing = run_episode(arrays, [by_label[label] for label in labels], code,
                                                 seed, catalog, block_prior, full)
                rows.append(dict(block=block, family=family, repetition=repeat, **result))
                if full:
                    margins.append(list(out.values()))
                    durations.append(timing)
        print("family block", block, len(rows), flush=True)
    return rows, np.asarray(margins, dtype=np.float32), durations


def development_prior(rows):
    methods = [f"reader_{name}" for name in NAMES]
    return dict(weights=np.mean([r["weights"] for r in rows], axis=0).tolist(),
                reader=max(methods, key=lambda m: np.mean([r["accuracy"][m][0] for r in rows])).removeprefix("reader_"))


def read_arrays(path, expected):
    assert digest(path) == expected
    with np.load(path) as arrays:
        return {key: arrays[key] for key in arrays}


def lock(manifest):
    path = CACHE / "food_development_features.npz"
    arrays = read_arrays(path, manifest["development_feature_sha256"])
    assert all(manifest["rows"][i]["block"] < DEVELOPMENT_BLOCKS for i in arrays["indices"])
    catalog = grammars()
    initial, _, _ = sample_blocks(manifest, arrays, True, catalog, None, False)
    prior = development_prior(initial)
    heldout_priors = {block: development_prior([r for r in initial if r["block"] != block])
                      for block in range(DEVELOPMENT_BLOCKS)}
    records, _, _ = sample_blocks(manifest, arrays, True, catalog, heldout_priors, False)
    metrics = {m: float(np.mean([r["accuracy"][m][0] for r in records])) for m in (*BASELINES, *catalog)}
    numeric = max(BASELINES, key=metrics.__getitem__)
    generic = max((key for key in catalog if key.startswith("grammar_")), key=metrics.__getitem__)
    release = dict(numeric=numeric, generic=generic, prior=prior, accuracy=metrics, hashes=locked_inputs())
    write_json(ROOT / "food_development.json", dict(lock=release, episodes=records))
    print("locked", numeric, generic, flush=True)


def locked_inputs():
    names = ("CONFIRMATION_PROTOCOL.md", "cube.json", "food_study.py", "food_manifest.json", "food_features.py",
             "cube.py", "run_food_confirmation.py")
    return {name: digest(ROOT / name) for name in names}


def table_grid(manifest, arrays, catalog):
    by_label = pool_indices(manifest, arrays)
    rows = []
    for block in range(DEVELOPMENT_BLOCKS, 50):
        labels = manifest["blocks"][block]
        for code in ELIGIBLE:
            seed = SEED + 1000003 + 10000 * block + int(code)
            rng = np.random.default_rng(seed)
            role = labels if rng.integers(2) == 0 else labels[::-1]
            support, query, cells, omitted = episode(rng, [by_label[label] for label in role], code)
            y = TABLES[code]*2 - 1
            stack = arrays["siglip"][np.concatenate((support, query))]
            k, linear = bank(stack)
            weights, predictions = fitted(k, y[cells])
            interaction = .4*linear + .35*linear**2 + .25*linear**3
            alternate = interaction[8:, :8] @ fit(interaction[:8, :8], y[cells], .03)
            adaptive_hit = score(weights @ predictions, y, cells, omitted)[0]
            fixed_hit = score(alternate, y, cells, omitted)[0]
            grammar, _ = grammar_predictions(stack, y[cells], catalog)
            rows.append(dict(block=block, code=int(code), seed=seed, cells=cells.tolist(),
                             omitted=omitted.tolist(), adaptive=adaptive_hit, interaction=fixed_hit,
                             grammar={name: score(p, y, cells, omitted)[0] for name, p in grammar.items()}))
        print("cube prediction block", block, len(rows), flush=True)
    return rows


def paired_interval(values):
    values = np.asarray(values)
    draws = np.random.default_rng(SEED).integers(len(values), size=(DRAWS, len(values)))
    limits = np.array([.05/6, 1-.05/6])
    return dict(mean=float(values.mean()), simultaneous_interval=np.quantile(values[draws].mean(axis=1), limits).tolist(),
                nominal_interval=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist(),
                leave_one_out=[float(((values.sum()-values)/(len(values)-1)).min()),
                               float(((values.sum()-values)/(len(values)-1)).max())], blocks=values.tolist())


def aggregate(records, grid, locked):
    cube = json.loads((ROOT / "cube.json").read_bytes())
    fixed_prediction = {int(code): outcomes["balanced"]["adaptive"]-outcomes["balanced"]["interaction"]
                        for code, outcomes in cube["tables"].items()}
    degree = {int(code): info["degree"] for code, info in cube["structure"].items()}
    group = {d: np.mean([v for c, v in fixed_prediction.items() if degree[c] == d]) for d in (1, 2, 3)}
    values = [[], [], []]
    blocks = sorted({row["block"] for row in records})
    for block in blocks:
        first, second = [], []
        for row in records:
            if row["block"] == block:
                v = row["accuracy"]
                crossed = np.array(v["siglip"]) - v["hand_selector"]
                first.append(crossed[1] - crossed[0])
                second.append(v[locked["generic"]][0] - v[locked["numeric"]][0])
        third = []
        for row in grid:
            if row["block"] == block:
                c = row["code"]
                delta = row["adaptive"] - row["interaction"]
                third.append((delta-group[degree[c]])**2-(delta-fixed_prediction[c])**2)
        for output, samples in zip(values, (first, second, third)):
            output.append(float(np.mean(samples)))
    names = ("crossed_attenuation", "grammar_gain", "cube_prediction_gain")
    families = {family: {m: np.mean([r["accuracy"][m] for r in records
                                    if r["family"] == family], axis=0).tolist()
                         for m in records[0]["accuracy"]} for family in FAMILY_CODES}
    return dict(primary={name: paired_interval(output) for name, output in zip(names, values)}, families=families)


def confirm(manifest):
    development = json.loads((ROOT / "food_development.json").read_bytes())["lock"]
    assert development["hashes"] == locked_inputs()
    output = ROOT / "food_test.json"
    assert not output.exists(), f"Confirmation receipt already exists at {output}"
    arrays = read_arrays(CACHE / "food_features.npz", manifest["feature_sha256"])
    catalog = grammars()
    names = ("matched", "expanded", "broad", development["generic"])
    records, margins, timings = sample_blocks(manifest, arrays, False, {k: catalog[k] for k in names},
                                              development["prior"], True)
    grid = table_grid(manifest, arrays, {k: catalog[k] for k in names})
    assert len(records) == 1120 and len(grid) == 9520
    path = ROOT / "food_margins.npz"
    np.savez_compressed(path, methods=np.array(list(records[0]["accuracy"])), margins=margins)
    write_json(output, dict(lock=development, runtime_seconds=np.quantile(timings, [.5, .95], axis=0).tolist(),
                            margins_sha256=digest(path), results=aggregate(records, grid, development),
                            episodes=records, table_grid=grid))
    print(json.loads(output.read_bytes())["results"]["primary"], flush=True)


def main():
    manifest = json.loads((ROOT / "food_manifest.json").read_bytes())
    lock(manifest)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
