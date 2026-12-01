from itertools import permutations, product

import numpy as np


SEED = 71207
CELLS = np.array(list(product((0, 1), repeat=3)))
A, B, C = CELLS.T.astype(bool)
RULES = {
    "single": A,
    "pair_parity": A ^ B,
    "triple_parity": A ^ B ^ C,
    "majority": (A & B) | (A & C) | (B & C),
    "directed": A & ~B,
    "exact_one": CELLS.sum(axis=1) == 1,
    "gated": A & (B ^ C),
    "mixed": A | (B & C),
}
SHOTS = (1, 2, 4, 8)
REPEATS = 4
NOVEL = {"gated", "mixed"}
ORIENTATIONS = tuple(permutations((0, 1, 2)))
ORACLE = np.unique([f[CELLS[:, p] @ np.array([4, 2, 1])] for f in RULES.values()
                    for p in ORIENTATIONS], axis=0)


def splits(categories):
    groups = np.random.default_rng(SEED).permutation(np.unique(categories)).reshape(-1, 2)
    pools = {}
    for c in np.unique(categories):
        rows = np.random.default_rng(SEED+int(c)).permutation(np.flatnonzero(categories == c))
        reserve = max(9, min(24, len(rows)//3))
        pools[int(c)] = (rows[reserve:], rows[:reserve])
    return groups, pools


def support_cells(rng, rule, withheld, categories):
    legal = [np.flatnonzero((rule == sign) & ~np.isin(np.arange(8), withheld)) for sign in (False, True)]
    for _ in range(1000):
        cells = np.stack([rng.choice(v, size=max(SHOTS)) for v in legal])
        amounts = np.bincount(CELLS[cells].ravel(), minlength=2)
        if all(n <= len(pool[0]) for n, pool in zip(amounts, categories)):
            return cells
    raise ValueError("Insufficient independent teaching constituents")


def board(rng, categories):
    gallery = np.stack([rng.choice(pool[1], size=3, replace=False) for pool in categories])
    return gallery[CELLS, np.arange(3)]


def episodes(categories, dev):
    groups, all_pools = splits(categories)
    choices = range(15) if dev else range(15, len(groups))
    for block in choices:
        for repeat in range(REPEATS):
            group = groups[block][::(-1 if repeat % 2 else 1)]
            pools = [all_pools[int(c)] for c in group]
            for i, (name, pattern) in enumerate(RULES.items()):
                if dev and name in NOVEL:
                    continue
                seed = SEED + 1000*block + 20*repeat + i
                rng = np.random.default_rng(seed)
                permutation = ORIENTATIONS[rng.integers(len(ORIENTATIONS))]
                rule = pattern[CELLS[:, permutation] @ np.array([4, 2, 1])]
                omitted = [int(rng.choice(np.flatnonzero(rule == sign))) for sign in (False, True)]
                selected = support_cells(rng, rule, omitted, pools)
                sampled = [iter(rng.permutation(pool[0])) for pool in pools]
                raw_support = np.array([[next(sampled[value]) for value in bits] for bits in CELLS[selected.ravel()]]).reshape(2, 8, 3)
                assert np.unique(raw_support).size == raw_support.size
                query = np.concatenate([board(rng, pools) for _ in range(6)])
                assert not np.intersect1d(raw_support, query).size
                for k in SHOTS:
                    cells, support = selected[:, :k].ravel(), raw_support[:, :k].reshape(-1, 3)
                    signs = np.where(rule[cells], 1, -1)
                    version = ORACLE[(ORACLE[:, cells] == rule[cells]).all(axis=1)]
                    identified = (version[:, omitted] == version[0, omitted]).all(axis=0)
                    assert len(version) and not np.isin(cells, omitted).any()
                    yield dict(block=block, repeat=repeat, family=name, group=group, shots=k, seed=seed,
                               rule=rule, omitted=omitted, cells=cells, signs=signs, identified=identified,
                               version_count=len(version), support=support, query=query)
