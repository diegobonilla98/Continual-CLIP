import json
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from research.confirmation.tasks import CELLS
from research.reader_diagnosis.cube import ELIGIBLE, FAMILY_CODES, TABLES
from research.reader_diagnosis.food_features import DEVELOPMENT_BLOCKS, ROOT, digest, duplicates, select
from research.reader_diagnosis.food_study import BASELINES, EPS, aggregate, episode, locked_inputs, pool_indices


def sources(manifest):
    rows = manifest["rows"]
    groups = duplicates(rows)
    selected, blocks, unused = select(rows, groups)
    assert len(rows) == 25250 and len(selected) == 12000
    assert len({c for pair in blocks for c in pair}) == 100
    assert [list(pair) for pair in blocks] == manifest["blocks"] and unused == manifest["unused"]
    assert sum(map(len, groups.values())) == len(rows)
    assert all(rows[i]["group"] == group for group, members in groups.items() for i in members)
    selected_indices = np.array(sorted(selected))
    for feature_row, i in enumerate(selected_indices):
        assert rows[i]["feature_row"] == feature_row
        assert all(rows[i][k] == v for k, v in selected[i].items())
    assert {i for i, row in enumerate(rows) if "feature_row" in row} == set(selected)
    assert len({rows[i]["group"] for i in selected}) == len(selected)
    return selected_indices


def verified_episode(entry, pools, manifest, indices, grid):
    code = entry["code"]
    labels = manifest["blocks"][entry["block"]]
    generator = np.random.default_rng(entry["seed"])
    flip = generator.integers(2) if grid else entry["repetition"] % 2
    labels = labels[::-1] if flip else labels
    support, query, cells, omitted = episode(generator, [pools[label] for label in labels], code)
    np.testing.assert_array_equal(entry["cells"], cells)
    np.testing.assert_array_equal(entry["omitted"], omitted)
    category_to_bit = {label: bit for bit, label in enumerate(labels)}
    for board, expected in ((support, CELLS[cells]), (query, np.tile(CELLS, (6, 1)))):
        observed = [[category_to_bit[manifest["rows"][i]["category"]] for i in row] for row in indices[board]]
        np.testing.assert_array_equal(observed, expected)
    if not grid:
        np.testing.assert_array_equal(entry["support"], indices[support])
        np.testing.assert_array_equal(entry["query"], indices[query])


def margins_check(rows, test):
    path = ROOT / "food_margins.npz"
    assert digest(path) == test["margins_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        methods = archive["methods"].tolist()
        margins = archive["margins"]
    assert margins.shape == (len(rows), len(methods), 48)
    assert np.isfinite(margins).all()
    for obs, prediction in zip(rows, margins):
        code = obs["code"]
        rule = TABLES[code]
        y = 2 * rule - 1
        signed = prediction.reshape(len(methods), 6, 8) * y
        hits = np.where(signed > EPS, 1., np.where(signed < -EPS, 0., .5)).mean(axis=1)
        seen = np.unique(obs["cells"])
        pos = seen[rule[seen] == 1]
        neg = seen[rule[seen] == 0]
        expected = np.column_stack((hits[:, obs["omitted"]].mean(axis=1),
                                    (hits[:, pos].mean(axis=1) + hits[:, neg].mean(axis=1))/2))
        original = np.array([obs["accuracy"][name] for name in methods])
        np.testing.assert_allclose(original, expected, atol=1e-12)


def main():
    manifest = json.loads((ROOT / "food_manifest.json").read_bytes())
    dev = json.loads((ROOT / "food_development.json").read_bytes())
    test = json.loads((ROOT / "food_test.json").read_bytes())
    assert dev["lock"] == test["lock"] and dev["lock"]["hashes"] == locked_inputs()
    metrics = dev["lock"]["accuracy"]
    for method in metrics:
        np.testing.assert_allclose(metrics[method], np.mean([r["accuracy"][method][0] for r in dev["episodes"]]))
    assert max(BASELINES, key=metrics.__getitem__) == dev["lock"]["numeric"]
    assert max((m for m in metrics if m.startswith("grammar_")), key=metrics.__getitem__) == dev["lock"]["generic"]
    indices = sources(manifest)
    pools = pool_indices(manifest, {"indices": indices})
    for entries, ids in ((dev["episodes"], range(DEVELOPMENT_BLOCKS)),
                         (test["episodes"], range(DEVELOPMENT_BLOCKS, 50))):
        assert Counter((r["block"], r["family"]) for r in entries) == {
            (block, family): 4 for block in ids for family in FAMILY_CODES}
        for row in entries:
            assert row["code"] in FAMILY_CODES[row["family"]]
            verified_episode(row, pools, manifest, indices, False)
    assert Counter((r["block"], r["code"]) for r in test["table_grid"]) == {
        (block, code): 1 for block in range(DEVELOPMENT_BLOCKS, 50) for code in ELIGIBLE}
    for row in test["table_grid"]:
        verified_episode(row, pools, manifest, indices, True)
    margins_check(test["episodes"], test)
    assert aggregate(test["episodes"], test["table_grid"], test["lock"]) == test["results"]
    print("Verified 25,250 source records, 12,000 group representatives, 280 development episodes,",
          "1,120 confirmation episodes and 9,520 grid episodes.")
    print("Primary recipe matches the frozen hashes; recomputed every main endpoint from archived margins.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
