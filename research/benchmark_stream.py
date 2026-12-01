import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from audit.personalized_retrieval import phrases
from retrieval import Concept, route_query


ROOT = Path(__file__).resolve().parent
INPUT = ROOT/"personalized_shared_scoring.json"
OUTPUT = ROOT/"personalized_stream.json"
MANIFEST = ROOT/"personalized_manifest.json"
STAGES = (5,10,15,20)


def routed_ids(query, enrolled):
    concepts, _ = route_query(query,enrolled)
    return tuple(int(c.name[5:])-71 for c in concepts)


def replay(scores, original, negatives, seed, collide):
    rng = np.random.default_rng(seed)
    order = rng.permutation(20)
    concepts = []
    start = {}
    records = []
    names = {str(i):f"vexal{i+71}" for i in range(20)}
    for idx,number in enumerate(order,1):
        name = names[str(number)]
        aliases = (name,)
        if collide and idx > 5 and idx % 5 == 0:
            aliases += (concepts[idx-10].name,)
        concept = Concept(name,aliases,"",np.empty((0,0)),frozenset(),frozenset())
        concepts.append(concept)
        if idx not in STAGES:
            continue
        known = set(order[:idx])
        eligible = []
        for row in scores:
            original_row = original[row["id"]]
            expected = tuple(dict.fromkeys(original_row["CONCEPTS"]))
            if not set(expected).issubset(known):
                continue
            actual = routed_ids(phrases(original_row,names),concepts)
            if actual not in (expected,()):
                raise AssertionError("Simulation requires exact resolution or abstention")
            values = row["metrics"]
            ap = values["dev_selected_oracle"][0] if actual else values["nonce_text"][0]
            eligible.append((row["id"],ap,actual==expected))
        old = [ap-start[key] for key,ap,_ in eligible if key in start]
        records.append(dict(bank_size=idx,queries=len(eligible),old_queries=len(old),
                            mean_AP=float(np.mean([ap for _,ap,_ in eligible])),
                            routed_recall=float(np.mean([correct for _,_,correct in eligible])),
                            backward_delta=float(np.mean(old)) if old else None,
                            changed_old_queries=sum(diff!=0 for diff in old),
                            ordinary_false_activation=sum(bool(routed_ids(q,concepts)) for q in negatives),
                            ordinary_queries=len(negatives)))
        for key,ap,_ in eligible:
            start.setdefault(key,ap)
    return records


def main():
    results = json.loads(INPUT.read_text())
    manifest = json.loads(MANIFEST.read_text())
    original = {r["id"]:{"LABEL":r["template"],"CONCEPTS":r["concepts"]} for r in manifest["test"]["queries"]}
    negatives = manifest["ordinary_test_queries"]
    output = {}
    for model,data in results["models"].items():
        scores = data["queries"]
        conditions = {mode:[replay(scores,original,negatives,s,mode=="shared_alias") for s in range(10)] for mode in ("distinct_alias","shared_alias")}
        output[model] = conditions
        summary = {mode:{"old_delta":float(np.mean([s[-1]["backward_delta"] for s in values])),
                         "routing_recall":float(np.mean([s[-1]["routed_recall"] for s in values]))}
                   for mode,values in conditions.items()}
        print(model,summary,flush=True)
    OUTPUT.write_text(json.dumps(output,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
