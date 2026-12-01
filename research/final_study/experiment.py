import json
import time
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.final_study.features import ARCHIVES, CACHE, ROOT


FEATURES = ("clip", "siglip", "hand", "random")
CELLS = np.array(list(product(range(2), repeat=2)))
TABLES = {
    "first": np.array([0, 0, 1, 1]),
    "second": np.array([0, 1, 0, 1]),
    "equal": np.array([1, 0, 0, 1]),
    "ordered": np.array([0, 0, 1, 0]),
}
DRAW_COUNTS = (1, 2, 4, 8)
RIDGE = 0.15
KERNELS = ("joint", "first", "second", "symmetric", "antisymmetric", "similarity")
ALL_TABLES = np.array(list(product(range(2), repeat=4))[1:-1])


def unit_kernel(k):
    scale = np.sqrt(np.maximum(k.diagonal(), 1e-8))
    return k / scale[:, None] / scale[None, :]


def make_kernels(v, pairs):
    a, b = v[pairs[:, 0]], v[pairs[:, 1]]
    aa, bb, ab = a @ a.T, b @ b.T, a @ b.T
    pair = (aa + bb) / 2
    sim = (a*b).sum(axis=1)
    rbf = lambda x: np.exp(5 * (x - 1))
    first, second = rbf(aa), rbf(bb)
    cross = rbf(ab) * rbf(ab.T)
    direct = first * second
    return np.stack((rbf(pair), first, second, unit_kernel((direct + cross) / 2),
                     unit_kernel((direct - cross) / 2), np.exp(-10*np.square(sim[:, None]-sim[None, :])))), pair


def softmax(x):
    weight = np.exp(x - np.max(x))
    return weight / weight.sum()


def solve(k, y):
    regular = k + np.eye(len(y)) * RIDGE
    inverse = np.linalg.solve(regular, np.eye(len(y)))
    alpha = inverse @ y
    loo = y - alpha / np.diag(inverse)
    return alpha, -np.logaddexp(0., -4 * y * loo).sum()


def candidates(bank, y, train):
    predict, evidence = [], []
    for k in bank:
        weights, score = solve(k[np.ix_(train, train)], y)
        predict.append(k[:, train] @ weights)
        evidence.append(score)
    return np.stack(predict), softmax(np.array(evidence))


def truth_tables(v, pairs, train, y):
    teaching = v[pairs[train].ravel()]
    centered = teaching - teaching.mean(axis=0)
    leading = np.linalg.eigh(centered @ centered.T)[1][:, -1]
    direction = centered.T @ leading
    direction /= max(np.linalg.norm(direction), 1e-8)
    projection = (v[pairs] - teaching.mean(axis=0)) @ direction
    spread = max(np.median(abs(projection[train])), 1e-5)
    prob = 1 / (1 + np.exp(-np.clip(3*projection/spread, -40, 40)))
    a, b = prob.T
    cells = np.stack(((1-a)*(1-b), (1-a)*b, a*(1-b), a*b), axis=1)
    predictions = cells @ ALL_TABLES.T
    support_prob = np.where(y[:, None] == 1, predictions[train], 1-predictions[train])
    posterior = softmax(np.log(.05 + .9 * support_prob).sum(axis=0))
    return 2 * predictions @ posterior - 1


def all_scores(v, pairs, train, y):
    bank, joint = make_kernels(v, pairs)
    pred, weights = candidates(bank, y, train)
    selected = bank[0][:, train]
    p, n = y == 1, y == -1
    cp, cn = selected[:, p].mean(axis=1), selected[:, n].mean(axis=1)
    centroid = joint[:, train][:, p].mean(axis=1) - joint[:, train][:, n].mean(axis=1)
    scores = dict(centroid=centroid, exemplar=cp-cn, nearest=selected[:, p].max(axis=1)-selected[:, n].max(axis=1),
                  joint=pred[0], uniform=pred.mean(axis=0), weighted=weights @ pred,
                  selected=pred[np.argmax(weights)], tables=truth_tables(v, pairs, train, y))
    scores.update(zip(KERNELS[1:], pred[1:]))
    return scores, pred, weights


def pools(dataset, labels, group, keep):
    output = []
    for class_id in group:
        candidates = np.flatnonzero((labels[:, 0] == class_id) & keep)
        child = labels[candidates, 1]
        teaching = np.isin(child, np.unique(labels[labels[:, 0] == class_id, 1])[:2]) if dataset == "cifar100" else child == 0
        output.append((candidates[teaching], candidates[~teaching]))
    return output


def draw_pairs(rng, classes, n, split):
    sets = []
    for a, b in CELLS:
        if a == b:
            first, second = rng.choice(classes[a][split], replace=False, size=2*n).reshape(2, n)
        else:
            first, second = (rng.choice(classes[c][split], replace=False, size=n) for c in (a, b))
        sets.append(np.column_stack((first, second)))
    return np.asarray(sets)


def pick(table, n, rng):
    chosen = []
    for sign in (0, 1):
        possible = rng.permutation(np.flatnonzero(table == sign))
        chosen.extend(16*possible[i % len(possible)] + i//len(possible) for i in range(n))
    return np.array(chosen)


def evaluate(scores, table):
    y = (2 * table - 1)[:, None]
    signs = np.sign(scores.reshape(4, -1))
    by_cell = ((1 + signs * y)/2).mean(axis=1)
    return np.mean([by_cell[table == s].mean() for s in (0, 1)])


def study(dataset):
    rng = np.random.default_rng(701)
    with np.load(CACHE / f"{dataset}.npz") as cache:
        labels = cache["labels"]
        vectors = {name: cache[name] for name in FEATURES}
    groups = rng.permutation(np.unique(labels[:, 0]))
    groups = groups[:len(groups)//2*2].reshape(-1, 2)
    keep = np.ones(len(labels), dtype=bool)
    query_count = 20
    if dataset == "dtd":
        query_count = 18
        ids = json.loads((ROOT / "encoding.json").read_bytes())["datasets"][dataset]["dtd_identifiers"]
        seen = set()
        for i in np.argsort(-labels[:, 1], kind="stable"):
            digest = ids[i][1]
            keep[i] = digest not in seen
            seen.add(digest)
    else:
        duplicates = json.loads((ROOT / "encoding.json").read_bytes())["datasets"][dataset]["exact_pixel_duplicates"]
        for pair in duplicates:
            def is_teaching(i):
                siblings = np.unique(labels[labels[:, 0] == labels[i, 0], 1])
                return labels[i, 1] in siblings[:2]
            for i in sorted(pair, key=lambda ix: (is_teaching(ix), ix))[1:]:
                keep[i] = False
    all_records, assignments, elapsed = [], [], []
    for block, group in enumerate(groups):
        for repeat in range(4):
            classes = pools(dataset, labels, group[::(-1 if repeat % 2 else 1)], keep)
            teaching = draw_pairs(rng, classes, 16, 0).reshape(-1, 2)
            query = draw_pairs(rng, classes, query_count, 1).reshape(-1, 2)
            assert not np.intersect1d(teaching, query).size
            pairs = np.concatenate((teaching, query))
            assignments.append(dict(block=block, repeat=repeat, group=group.tolist(),
                                    teaching=teaching.tolist(), query=query.tolist(), tasks={}))
            for name, table in TABLES.items():
                assignments[-1]["tasks"][name] = {}
                for n in DRAW_COUNTS:
                    train = pick(table, n, np.random.default_rng(5000 + 100*block + repeat))
                    y = 2*table[train//16]-1
                    assignments[-1]["tasks"][name][n] = train.tolist()
                    pred, weights, report = {}, {}, {}
                    for feature, v in vectors.items():
                        scores, pred[feature], weights[feature] = all_scores(v, pairs, train, y)
                        report[feature] = {method: evaluate(value[64:], table) for method, value in scores.items()}
                        report[feature]["hindsight"] = max(evaluate(k[64:], table) for k in pred[feature])
                    for scorer in FEATURES:
                        for chooser in FEATURES:
                            report[scorer][f"selector_{chooser}"] = evaluate(weights[chooser] @ pred[scorer][:, 64:], table)
                    all_records.append(dict(block=block, repeat=repeat, family=name, shots=n, results=report,
                                            weights={k: v.tolist() for k, v in weights.items()}))
        print(dataset, "block", block+1, "of", len(groups), flush=True)
    first = assignments[0]
    pairs = np.array(first["teaching"] + first["query"])
    bank, _ = make_kernels(vectors["siglip"], pairs)
    scope = first["tasks"]["equal"][4]
    y = 2 * TABLES["equal"][np.array(scope)//16] - 1
    state = {}
    for family, table in TABLES.items():
        subset = first["tasks"][family][4]
        label = 2*table[np.array(subset)//16] - 1
        weights, alpha = [], []
        for k in bank:
            a, score = solve(k[np.ix_(subset, subset)], label)
            alpha.append(a)
            weights.append(score)
        state[family] = dict(weights=softmax(np.asarray(weights)).tolist(), alpha=np.asarray(alpha).tolist(),
                             samples=subset)
    memory = CACHE / f"{dataset}_programs.json"
    memory.write_text(json.dumps(state), encoding="utf-8")
    restored = json.loads(memory.read_bytes())
    for name in state:
        def replay(program):
            return np.array(program["weights"]) @ np.einsum("mqs,ms->mq",
                         bank[:, 64:, program["samples"]], np.array(program["alpha"]))
        assert np.array_equal(replay(restored[name]), replay(state[name]))
    for _ in range(256):
        start = time.perf_counter_ns()
        candidates(bank, y, scope)
        elapsed.append((time.perf_counter_ns()-start)/1000)
    return dict(records=all_records, assignments=assignments, timing_microseconds=np.quantile(elapsed,[.5,.95]).tolist(),
                persistent_state_bytes=memory.stat().st_size, persisted_programs=len(restored), n_query_cell=query_count, duplicate_rows_excluded=int((~keep).sum()))


def main():
    report = {}
    for dataset in ARCHIVES:
        report[dataset] = study(dataset)
        dest = ROOT / f"{dataset}_trials.json"
        dest.write_text(json.dumps(report[dataset], separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
