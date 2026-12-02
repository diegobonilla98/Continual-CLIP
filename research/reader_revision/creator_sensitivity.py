import json
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from research.reader_diagnosis.food_study import write_json
from research.reader_revision.datasets import ROOT


def main():
    source = json.loads((ROOT / "inat_sources.json").read_bytes())
    paired = [b for b in source["blocks"] if b["phase"] == "reserve"]
    creators = [{r["study_creator_group"] for r in block["rows"]} for block in paired]
    cross = [(i,j) for i,j in combinations(range(len(paired)), 2) if creators[i] & creators[j]]
    design = np.zeros((len(cross),len(paired)))
    for row,(i,j) in enumerate(cross):
        design[row,[i,j]] = 1.
    objective = -np.ones(len(paired)) + np.arange(len(paired))*1e-5
    result = milp(objective, integrality=np.ones(len(paired)), bounds=Bounds(0,1),
                  constraints=LinearConstraint(design, -np.inf, 1))
    assert result.success
    included = np.flatnonzero(result.x > .5)
    assert not any(creators[i] & creators[j] for i,j in combinations(included, 2))
    test = json.loads((ROOT / "soft_posterior_confirmation.json").read_bytes())
    results = {}
    for encoder, values in test["prespecified"].items():
        results[encoder] = {method: float(np.mean(np.asarray(stats["blocks"])[included]))
                            for method,stats in values.items()}
    records = dict(status="retrospective source-only maximum independent subset",
                   sharing_edges=len(cross), possible_edges=len(paired)*(len(paired)-1)//2,
                   selected=[paired[i]["index"] for i in included], gain=results)
    print(records)
    write_json(ROOT / "creator_sensitivity.json", records)


if __name__ == "__main__":
    main()
