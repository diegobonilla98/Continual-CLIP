import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from research.confirmation.tasks import CELLS, NOVEL, episodes


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())


def flowers():
    source = read("flower_manifest")["rows"]
    assert len(source) == 8185 and len({r["encoded"] for r in source}) == len(source)
    assert len({r["decoded"] for r in source}) == len(source)
    categories = np.array([r["category"] for r in source])
    selections = {}
    observed = {}
    for branch in ("dev","test"):
        rows = read("flower_"+branch)
        expected = list(episodes(categories, branch=="dev"))
        assert len(rows)==len(expected)
        observed[branch] = {tuple(r["group"]) for r in rows}
        assert len({r["block"] for r in rows}) == (15 if branch=="dev" else 36)
        for actual, plan in zip(rows,expected):
            for key, value in plan.items():
                reference = value.tolist() if isinstance(value,np.ndarray) else value
                assert actual[key] == reference
            assert len(np.unique(actual["support"])) == 6*actual["shots"]
            assert not np.intersect1d(actual["support"], actual["query"]).size
            assert not set(actual["cells"]) & set(actual["omitted"])
            assert actual["rule"][actual["omitted"][0]] != actual["rule"][actual["omitted"][1]]
            if branch=="dev":
                assert actual["family"] not in NOVEL
            board = np.asarray(actual["query"]).reshape(-1,8,3)
            assert all(len(np.unique(row))==6 for row in board)
            actual_cat = categories[board] == actual["group"][1]
            assert np.all(actual_cat == CELLS)
        selections[branch] = [r for r in rows if r["family"]!="single" and r["shots"]==4]
    dev_classes = {c for pair in observed["dev"] for c in pair}
    test_classes = {c for pair in observed["test"] for c in pair}
    assert dev_classes.isdisjoint(test_classes) and len(dev_classes|test_classes)==102
    outcome = read("results")
    selection = outcome["selection"]
    selected = selection["selected"]
    for method, average in selection["means"].items():
        assert np.isclose(average,np.mean([r["scores"][method]["withheld"] for r in selections["dev"]]))
    assert selected == max(selection["means"],key=selection["means"].get)
    values = {}
    for row in selections["test"]:
        scores = row["scores"]
        values.setdefault(row["block"],[]).append(scores["siglip"]["withheld"] - scores[selected]["withheld"])
        for method in scores.values():
            assert np.isclose(method["withheld"],np.mean(np.asarray(method["cells"])[row["omitted"]]))
    blocks = np.array([np.mean(row) for row in values.values()])
    assert np.allclose(outcome["contrasts"]["relational"]["siglip"]["blocks"],blocks)
    assert np.isclose(outcome["contrasts"]["relational"]["siglip"]["mean"],blocks.mean())
    grammar = read("grammar_results")
    assert len(grammar["trials"]) == len(read("flower_test"))
    print("Verified 102 source categories, independent block assignment, distinct support, matched boards and primary contrast.")


def bongard():
    published = read("bongard_availability")
    outputs = read("bongard_results")
    assert outputs["availability_sha256"] == sha256((ROOT / "bongard_availability.json").read_bytes()).hexdigest()
    sources = {i["key"]:i["pixel_sha256"] for group in published.values() for task in group.values()
               for i in task if "sha256" in i}
    used = {}
    for partition, tasks in outputs["tasks"].items():
        assert len(published[partition])==200
        assert {task["id"] for task in tasks} <= set(published[partition])
        used[partition]=set()
        for row in tasks:
            hashes = [sources[i] for i in row["positive"]+row["negative"]+row["query"]]
            assert len(set(hashes))==len(hashes)==2*row["count"]+2
            used[partition].update(hashes)
    assert used["val"].isdisjoint(used["test"])
    for value in outputs["outcomes"].values():
        comparator = value["baseline"]
        for branch, results in value["trials"].items():
            estimate = np.mean([r["scores"]["siglip"]-r["scores"][comparator] for r in results])
            assert np.isclose(estimate, value["validation" if branch=="val" else "test"]["paired_gain"])
    print("Verified released puzzle IDs, exact validation-test pixel separation and external primary contrast.")


def followups():
    direct = read("bongard_vlm")
    openworld = read("bongard_results")
    for branch in ("val","test"):
        evaluated = direct["results"][branch]
        assert {r["id"] for r in evaluated["rows"]} == {r["id"] for r in openworld["tasks"][branch]}
        assert np.isclose(evaluated["accuracy"], np.mean([r["scores"]["siglip"] for r in evaluated["rows"]]))
    rwr = read("rwr_results")
    assert len({r["id"] for r in rwr["folds"]}) == rwr["original_puzzles"] == 60
    assert len(rwr["folds"]) == rwr["observed_folds"]
    for row in rwr["folds"]:
        keys = row["positive"]+row["negative"]+row["query"]
        hashes = [rwr["source"][key]["pixel_sha256"] for key in keys]
        assert len(set(hashes)) == len(hashes)
    assert np.isclose(rwr["summary"]["paired_gain"],np.mean([r["scores"]["siglip"]-r["scores"][rwr["baseline"]] for r in rwr["puzzle_means"]]))
    reuse = read("reuse_results")
    assert len(reuse["trials"]) == 144
    assert reuse["compact_candidate_count"] < reuse["original_candidate_count"]
    for trial in reuse["trials"]:
        previous = [i for stage in trial["previous"] for pair in stage for i in pair]
        downstream = [i for example in trial["new"] for i in example]
        assert len(set(previous+downstream))==len(previous)+len(downstream)
        assert not set(previous+downstream) & {i for example in trial["query"] for i in example}
        for shot in (1,2):
            scores = trial["shots"][str(shot)]["scores"]
            assert scores["library"] == scores["flat_exact"]
    print("Verified direct VLM task parity, RWR puzzle coverage and sequential supervision separation.")


if __name__ == "__main__":
    flowers()
    bongard()
    followups()
