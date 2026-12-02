import json
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from research.confirmation.tasks import CELLS, ORIENTATIONS, RULES


ROOT = Path(__file__).resolve().parent
FULL = 255
SHOTS_PER_SIGN = 4
IDS = np.arange(8)


def table_code(labels):
    return int(np.asarray(labels, dtype=int) @ (1 << IDS))


@lru_cache(maxsize=None)
def coverage(mask, shots):
    cells = [i for i in range(8) if mask & (1 << i)]
    masks, probabilities = [], []
    for size in range(1, min(len(cells), shots) + 1):
        onto = sum((-1) ** j * comb(size, j) * (size - j) ** shots for j in range(size + 1))
        for selected in combinations(cells, size):
            masks.append(sum(1 << i for i in selected))
            probabilities.append(onto / len(cells) ** shots)
    np.testing.assert_allclose(sum(probabilities), 1.0)
    return np.array(masks), np.array(probabilities)


def exact_accuracy(prior, shots):
    mass = np.zeros((256, 256, 8, 2))
    for table, count in prior.items():
        yes = IDS[(table >> IDS) % 2 == 1]
        no = IDS[(table >> IDS) % 2 == 0]
        weight = count / prior.total() / (2 * len(yes) * len(no))
        for positive in yes:
            p, wp = coverage(table ^ (1 << int(positive)), shots)
            for negative in no:
                n, wn = coverage((FULL ^ table) ^ (1 << int(negative)), shots)
                joint = weight * np.outer(wp, wn)
                mass[p[:, None], n, positive, 1] += joint
                mass[p[:, None], n, negative, 0] += joint
    np.testing.assert_allclose(mass.sum(), 1.0)
    return float(mass.max(axis=-1).sum())


def main():
    eligible = Counter({table: 1 for table in range(256) if 2 <= table.bit_count() <= 6})
    structured = Counter(table_code(rule[CELLS[:, order] @ np.array([4, 2, 1])])
                         for name, rule in RULES.items() if name != "single" for order in ORIENTATIONS)
    assert len(eligible) == 238 and set(structured) <= set(eligible)
    results = {}
    for name, counts in (("uniform_eligible_tables", eligible), ("uniform_family_then_permutation", structured)):
        accuracy = exact_accuracy(counts, SHOTS_PER_SIGN)
        results[name] = dict(tables=len(counts), accuracy=accuracy,
                             prior_counts={str(code): count for code, count in sorted(counts.items())})
    np.testing.assert_allclose(results["uniform_eligible_tables"]["accuracy"], .5)
    result = dict(shots_per_sign=SHOTS_PER_SIGN, result=results)
    (ROOT / "teaching.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, values in results.items():
        print(name, values["tables"], values["accuracy"])


if __name__ == "__main__":
    main()
