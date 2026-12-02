import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.reader_diagnosis.cube import ELIGIBLE
from research.reader_diagnosis.food_study import write_json
from research.reader_revision.datasets import ROOT, sha256
from research.reader_revision.inat_confirmation import DRAWS, SEED
from research.reader_revision.posterior_utility import build_priors
from research.reader_revision.soft_posterior import evaluate_phase


FILES = ("inat_sources.json", "soft_posterior.py", "soft_posterior_development.json",
         "posterior_utility.py", "structure.json", "POSTERIOR_PROTOCOL.md", "confirm_posterior.py",
         "run_posterior_confirmation.py")
METHOD = "aware_uniform_orbits"
OUTPUT = ROOT / "soft_posterior_confirmation.json"


def hashes():
    return {name: sha256(ROOT / name) for name in FILES}


def lock():
    receipts = json.loads((ROOT / "soft_posterior_development.json").read_bytes())
    metrics = receipts["summaries"]["siglip"]["uniform_orbits"]
    comparison = max(("uniform", "adaptive", "interaction"), key=metrics.__getitem__)
    write_json(ROOT / "posterior_lock.json", dict(hashes=hashes(), comparator=comparison, method=METHOD,
                                                 minimum_accuracy_gain=.02))


def adjusted_interval(values, tiers):
    rng = np.random.default_rng(SEED)
    sample = np.concatenate([rng.choice(np.flatnonzero(tiers == t), replace=True,
                                        size=(DRAWS, int(np.sum(tiers == t)))) for t in sorted(set(tiers))], axis=1)
    averages = values[sample].mean(axis=1)
    return dict(mean=float(values.mean()), adjusted=np.quantile(averages, [.0125,.9875]).tolist(),
                nominal=np.quantile(averages, [.025,.975]).tolist(), blocks=values.tolist())


def evaluate():
    assert not OUTPUT.exists()
    locked = json.loads((ROOT / "posterior_lock.json").read_bytes())
    assert locked["hashes"] == hashes()
    archived = evaluate_phase("reserve")
    structure = json.loads((ROOT / "structure.json").read_bytes())
    prior = build_priors(np.asarray(structure["npn"]))["uniform_orbits"][ELIGIBLE]
    source = json.loads((ROOT / "inat_sources.json").read_bytes())
    tier = {b["index"]: b["tier"] for b in source["blocks"]}
    summaries = {}
    for encoder, blocks in archived["blocks"].items():
        assert len(blocks) == 36
        tiers = np.asarray([tier[r["block"]] for r in blocks])
        values = {other: np.asarray([[(row[METHOD] - row[other]) for row in block["outcomes"]] for block in blocks]) @ prior
                  for other in (locked["comparator"], "labels_uniform_orbits")}
        summaries[encoder] = {method: adjusted_interval(scores, tiers) for method, scores in values.items()}
        print(encoder, {name: (results["mean"], results["adjusted"])
                        for name, results in summaries[encoder].items()}, flush=True)
    write_json(OUTPUT, dict(lock=locked, prespecified=summaries, all=archived))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        lock()
