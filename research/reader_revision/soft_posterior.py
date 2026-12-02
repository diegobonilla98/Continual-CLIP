import json
import time
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.grammar import assignments
from research.reader_diagnosis.cube import BITS, ELIGIBLE, IDS, TABLES
from research.reader_diagnosis.food_study import accuracy, write_json
from research.reader_revision.datasets import FEATURE_CACHE, ROOT, sha256
from research.reader_revision.geometry import SOURCE, paired_predictors, sources_and_cells
from research.reader_revision.posterior_utility import POLICIES, build_priors, posterior_masses


SEED = 427711
ENCODERS = ("siglip", "dino")


def possible_teaching_events(prior):
    support_positive, support_negative, withheld, mass = [], [], [], []
    for code in ELIGIBLE:
        yes, no = IDS[TABLES[code] == 1], IDS[TABLES[code] == 0]
        for p, n in product(yes, no):
            cp = TABLES[code].astype(float)
            cn = 1-cp
            cp[p] = cn[n] = 0.
            support_positive.append(cp/(len(yes)-1))
            support_negative.append(cn/(len(no)-1))
            withheld.append((p, n))
            mass.append(prior[code]/(len(yes)*len(no)))
    withheld = np.asarray(withheld, dtype=int)
    return np.array(support_positive).T, np.array(support_negative).T, withheld, np.array(mass)


def query_probabilities(membership, event):
    support_positive, support_negative, tests, mass = event
    likelihood = (membership[:4] @ support_negative).prod(axis=0) * (membership[4:8] @ support_positive).prod(axis=0)
    weights = mass*likelihood
    prior_positive = np.bincount(tests[:, 0], weights=weights, minlength=8)
    prior_negative = np.bincount(tests[:, 1], weights=weights, minlength=8)
    query = membership[8:]
    q_weight = query @ (prior_positive+prior_negative)
    return np.divide(query @ prior_positive, q_weight, out=np.full(len(query), .5), where=q_weight > 0)


def empirical_label_likelihood(membership, prior):
    prediction = membership @ TABLES[ELIGIBLE].T
    consistent = np.concatenate((1-prediction[:4], prediction[4:8]))
    weights = prior[ELIGIBLE]*(.05 + .9*consistent).prod(axis=0)
    return prediction[8:] @ weights/weights.sum()


def check_event(prior, event):
    cells = np.array([0, 0, 1, 1, 3, 3, 5, 5])
    mask = int(np.sum(BITS[np.unique(cells)]))
    positive = int(np.sum(BITS[np.unique(cells[4:])]))
    posterior, _ = posterior_masses(mask, positive, prior)
    actual = query_probabilities(np.eye(8)[np.r_[cells, IDS]], event)
    expected = np.sign(posterior)
    selected = abs(posterior) > 1e-10
    np.testing.assert_array_equal(np.sign(actual[selected]-.5), expected[selected])
    np.testing.assert_allclose(actual[~selected], .5, rtol=0, atol=1e-10)


def process(vectors, pools, index, priors, hypotheses):
    scores = []
    times = []
    tie_fractions = []
    for code in ELIGIBLE:
        photos, cells, omitted, _ = sources_and_cells(SEED + 100000 * index + int(code), pools, code)
        labels = (2*TABLES[code]-1)
        stage = vectors[photos]
        start = time.perf_counter()
        memberships = assignments(stage, 8)
        actual = {}
        for name in POLICIES:
            p = query_probabilities(memberships, hypotheses[name])
            actual[f"aware_{name}"] = float(accuracy(2*p-1, labels)[omitted].mean())
            actual[f"labels_{name}"] = float(accuracy(2*empirical_label_likelihood(memberships, priors[name])-1,
                                                       labels)[omitted].mean())
            if name == "uniform_tables":
                np.testing.assert_allclose(p, .5, atol=1e-10, rtol=0)
            if name == "uniform_orbits":
                margins = (2*p-1).reshape(-1,8)[:, omitted]
                tie_fractions.append(float(np.mean(abs(margins) <= 1e-10)))
        times.append(time.perf_counter()-start)
        paths = paired_predictors(stage, labels[cells])
        for name, margins in zip(("adaptive", "uniform", "interaction"), paths):
            actual[name] = float(accuracy(margins, labels)[omitted].mean())
        scores.append(actual)
    return dict(block=index, outcomes=scores, enrollment_and_query_seconds=times, tie_fractions=tie_fractions)


def evaluate_phase(phase):
    structure = json.loads((ROOT / "structure.json").read_bytes())
    priors = build_priors(np.asarray(structure["npn"]))
    hypotheses = {name: possible_teaching_events(priors[name]) for name in POLICIES}
    for name in POLICIES:
        np.testing.assert_allclose(hypotheses[name][-1].sum(), 1.)
        check_event(priors[name], hypotheses[name])
    source = json.loads(SOURCE.read_bytes())
    cache = FEATURE_CACHE / f"inat_{phase}.npz"
    receipt = json.loads((ROOT / f"inat_{phase}_cache.json").read_bytes())
    assert sha256(cache) == receipt["vectors_sha256"] and sha256(SOURCE) == receipt["source_sha256"]
    with np.load(cache) as data:
        features = {key: data[key].astype(np.float64) for key in ENCODERS}
    output = {name: [] for name in ENCODERS}
    start = 0
    for block in (r for r in source["blocks"] if r["phase"] == phase):
        rows = block["rows"]
        end = start+len(rows)
        pools = tuple(tuple(np.array([i for i, row in enumerate(rows)
                                     if row["role"] == role and row["pool"] == part])
                            for part in range(3)) for role in (0, 1))
        for encoder, f in features.items():
            output[encoder].append(process(f[start:end], pools, block["index"], priors, hypotheses))
        start = end
        print("Posterior", phase, "block", block["index"], flush=True)
    summary = {}
    for encoder, blocks in output.items():
        methods = tuple(blocks[0]["outcomes"][0])
        scores = np.asarray([[[r[m] for m in methods] for r in block["outcomes"]] for block in blocks])
        summary[encoder] = {node: dict(zip(methods, ((scores*prior[ELIGIBLE, None]).sum(axis=1)).mean(axis=0).tolist()))
                            for node, prior in priors.items()}
        summary[encoder]["runtime_seconds"] = np.quantile(
            np.concatenate([r["enrollment_and_query_seconds"] for r in blocks]), [.5, .95]).tolist()
        print(encoder, summary[encoder], flush=True)
    return dict(status=phase, summaries=summary, table_codes=ELIGIBLE.tolist(), blocks=output)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        write_json(ROOT / "soft_posterior_development.json", evaluate_phase("development"))
