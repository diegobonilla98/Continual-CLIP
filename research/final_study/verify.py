import json
from pathlib import Path

import numpy as np

from research.final_study.summarize import dataset_summary


ROOT = Path(__file__).resolve().parent
TABLES = {"first": [0, 0, 1, 1], "second": [0, 1, 0, 1], "equal": [1, 0, 0, 1], "ordered": [0, 0, 1, 0]}


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def verify_cohort(dataset, expected, manifest):
    trials = read(f"{dataset}_trials")
    keys = [(r["block"], r["repeat"], r["family"], r["shots"]) for r in trials["records"]]
    assert len(set(keys)) == len(keys) == expected
    assert dataset_summary(dataset) == manifest
    support_rows, query_rows = set(), set()
    for episode in trials["assignments"]:
        train, test = np.asarray(episode["teaching"]), np.asarray(episode["query"])
        assert len(train) == 64 and len(test) == 4 * trials["n_query_cell"]
        support_rows.update(train.ravel())
        query_rows.update(test.ravel())
        for name, sequence in episode["tasks"].items():
            earlier = set()
            for n in (1, 2, 4, 8):
                selected = np.asarray(sequence[str(n)])
                assert earlier <= set(selected) and len(set(selected)) == len(selected) == 2*n
                assert sum(np.asarray(TABLES[name])[selected//16]) == n
                earlier = set(selected)
    assert support_rows.isdisjoint(query_rows)
    if dataset == "dtd":
        ids = read("encoding")["datasets"]["dtd"]["dtd_identifiers"]
        assert {ids[i][1] for i in support_rows}.isdisjoint(ids[i][1] for i in query_rows)
        assert trials["duplicate_rows_excluded"] == 7
    else:
        duplicates = read("encoding")["datasets"][dataset]["exact_pixel_duplicates"]
        assert trials["duplicate_rows_excluded"] == 2
        for indices in duplicates:
            assert len(set(indices) & (support_rows | query_rows)) <= 1
    for key in ("select_clip", "select_siglip", "crossed_clip", "crossed_siglip"):
        c = manifest["contrasts"][key]
        assert c["mean"][2] >= .02 and c["intervals"][2][0] > 0
    for key in ("clip_vs_hand", "siglip_vs_hand", "clip_vs_random", "siglip_vs_random"):
        assert manifest["contrasts"][key]["intervals"][2][0] > 0


def main():
    report = read("results")
    verify_cohort("cifar100", 640, report["cifar100"])
    verify_cohort("dtd", 1472, report["dtd"])
    merged = read("bridge_results")
    for value in merged.values():
        assert set(value["results"]) == {"uniform", "random", "hand", "clip", "siglip", "oracle"}
        for k, result in value["results"].items():
            samples = [r for r in value["trials"] if r["selector"] == k]
            for metric, estimate in result.items():
                assert np.isclose(np.mean([r[metric] for r in samples]), estimate)
    print("Verified 2,112 episode summaries, nested labels, exact DTD support/query disjointness and bridge records.")


if __name__ == "__main__":
    main()
