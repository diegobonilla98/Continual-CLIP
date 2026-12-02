import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.reader_diagnosis.food_study import write_json
from research.reader_revision.confirm_posterior import adjusted_interval
from research.reader_revision.curi_binding import evaluate, features, scene_entry
from research.reader_revision.datasets import CURI, ROOT, sha256


FILES = ("curi_binding.py", "curi_binding_pilot.json", "curi_reserve.py", "CURI_PROTOCOL.md", "run_curi_reserve.py")


def hashes():
    return {f: sha256(ROOT / f) for f in FILES}


def lock():
    write_json(ROOT / "curi_lock.json", dict(inputs=hashes()))


def confirm():
    output = ROOT / "curi_reserve.json"
    assert not output.exists()
    locked = json.loads((ROOT / "curi_lock.json").read_bytes())
    assert locked["inputs"] == hashes()
    development = json.loads((ROOT / "curi_binding_pilot.json").read_bytes())
    manifest = development["selected_sources"]
    blocks = [b for b in development["plan"] if b["phase"] == "reserve"]
    ids = {i for b in blocks for pair in b["support"]+b["query"] for i in pair}
    old = {r["image_sha256"] for key,r in manifest.items() if "image_sha256" in r}
    records = {}
    for i in ids:
        row = manifest[str(i)]
        raw = (CURI / "scenes" / row["scene"]).read_bytes()
        records[i] = scene_entry(raw, row["scene"], row["file"])
        assert records[i]["digest"] == row["digest"]
    for block in blocks:
        predicate = tuple(block["predicate"])
        for yes,no in block["support"]+block["query"]:
            assert records[yes]["signature"] == records[no]["signature"]
            assert predicate in records[yes]["bound"] and predicate not in records[no]["bound"]
    vectors = features(blocks, records)
    assert old.isdisjoint(r["image_sha256"] for r in records.values())
    vocabulary = [tuple(row) for row in development["vocabulary"]]
    trials = [dict(b, **evaluate(b, records, vectors, vocabulary)) for b in blocks]
    comparison = {}
    for method, baseline in (("oracle_object_crops","whole"), ("scene_graph_posterior","bag_of_attributes"),
                             ("deterministic_crops","whole")):
        outcome = np.asarray([r["balanced_accuracy"][method]-r["balanced_accuracy"][baseline] for r in trials])
        comparison[method] = adjusted_interval(outcome, np.zeros(len(trials), dtype=int))
    scores = {m: float(np.mean([r["balanced_accuracy"][m] for r in trials]))
              for m in trials[0]["balanced_accuracy"]}
    source_hashes = {i: row["image_sha256"] for i,row in records.items()}
    write_json(output, dict(lock=locked, source_hashes=source_hashes, results=trials, gains=comparison, means=scores))
    print(scores)
    print({name:(v["mean"],v["adjusted"]) for name,v in comparison.items()})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        lock()
