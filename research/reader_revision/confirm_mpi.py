import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.reader_diagnosis.cube import ELIGIBLE
from research.reader_diagnosis.food_study import write_json
from research.reader_revision.confirm_posterior import adjusted_interval
from research.reader_revision.datasets import ROOT, sha256
from research.reader_revision.mpi_probe import evaluate_phase
from research.reader_revision.posterior_utility import build_priors


FILES = ("mpi_probe.py", "mpi_probe_sources.json", "mpi_probe_development.json", "structure.json",
         "confirm_mpi.py", "run_mpi_confirmation.py", "MPI_PROTOCOL.md")
METHOD = "top_three_axes"


def hashes():
    return {f: sha256(ROOT / f) for f in FILES}


def lock():
    dev = json.loads((ROOT / "mpi_probe_development.json").read_bytes())["summaries"]["siglip"]["uniform_orbits"]
    comparison = max(("whole_rbf", "whole_poly"), key=dev.__getitem__)
    write_json(ROOT / "mpi_lock.json", dict(hashes=hashes(), comparator=comparison, method=METHOD,
                                           minimum_accuracy_gain=.02))


def confirm():
    output = ROOT / "mpi_confirmation.json"
    assert not output.exists()
    locked = json.loads((ROOT / "mpi_lock.json").read_bytes())
    assert locked["hashes"] == hashes()
    result = evaluate_phase("reserve")
    structure = json.loads((ROOT / "structure.json").read_bytes())
    prior = build_priors(np.asarray(structure["npn"]))["uniform_orbits"][ELIGIBLE]
    metrics = {}
    for encoder, blocks in result["results"].items():
        assert len(blocks) == 12
        comparison = {}
        for opponent in (locked["comparator"], "labels_only_top_axes"):
            delta = np.asarray([[row[METHOD]-row[opponent] for row in block["trial_accuracy"]]
                                for block in blocks]) @ prior
            comparison[opponent] = adjusted_interval(delta, np.zeros(len(blocks), dtype=int))
        metrics[encoder] = comparison
        print(encoder, {name: (x["mean"], x["adjusted"]) for name, x in comparison.items()}, flush=True)
    write_json(output, dict(lock=locked, prespecified=metrics, all=result))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        lock()
