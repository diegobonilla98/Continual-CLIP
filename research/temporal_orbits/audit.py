import hashlib
import json
import time

import numpy as np

from research.temporal_orbits.algebra import compose, signature
from research.temporal_orbits.data import CACHE, ROOT
from research.temporal_orbits.gestures import load_features, truth
from research.temporal_orbits.readout import Program, area, correct, enroll


def main():
    rng = np.random.default_rng(20261201)
    path = rng.normal(size=(43, 6)).cumsum(axis=0)
    assert np.allclose(area(path[::-1]), -area(path))
    refined = np.empty((2 * len(path) - 1, path.shape[1]))
    refined[::2], refined[1::2] = path, (path[:-1] + path[1:]) / 2
    assert np.allclose(area(refined), area(path))
    parts = [rng.normal(size=(n, 6)) for n in (17, 8, 24)]
    compiled = compose([signature(p) for p in parts], (0, 1, 2))
    direct = signature(np.concatenate(parts))
    assert np.allclose(compiled.third, direct.third, atol=1e-10)
    rows, fields = load_features()
    cells = np.array([r["label"] for r in rows])
    views = fields["clip_area"]
    test = np.array([i for i, r in enumerate(rows) if r["split"] == "test"])
    groups = sorted({(r["user"], r["light"]) for r in rows if r["split"] == "train"})
    rates, flips, reversal, timings = [], [], [], []
    for teacher in groups:
        group = [i for i, r in enumerate(rows) if (r["user"], r["light"]) == teacher]
        for missing in range(3, 7):
            train = [i for i in group if cells[i] != missing]
            base = [i for i in train if (cells[i] >= 5) != (missing >= 5)]
            assert len(base) == 2
            query = test[cells[test] == missing]
            ybase = truth(cells[base], False)
            normalized_relative = truth(cells[base], True) * (-1 if cells[base[0]] >= 5 else 1)
            assert np.array_equal(normalized_relative, ybase)
            no_bridge = enroll(views[base], ybase)
            s = no_bridge.score(views[query])
            rates.append(np.mean((correct(s, truth(cells[query], False)) +
                                  correct(s, -truth(cells[query], False))) / 2))
            directions = []
            for rel in (False, True):
                labels = truth(cells[train], rel) * (-1 if rel and cells[base[0]] >= 5 else 1)
                prog = enroll(views[train], labels)
                directions.append(np.sign(prog.score(views[query])))
            flips.append(np.mean(directions[0] != directions[1]))
    example = json.loads((ROOT / "enrolled.json").read_bytes())["False"]
    prog = Program.load(CACHE / "program_False.npz")
    assert np.array_equal(prog.direction, np.array(example["weights"], dtype=prog.direction.dtype))
    for ix in test:
        with np.load(CACHE / "features" / (rows[ix]["sha256"] + ".npz")) as f:
            path = f["clip"]
            reversal.append(abs(float(prog.score(area(path)) + prog.score(area(path[:, ::-1])))))
    idx = np.array([next(i for i, r in enumerate(rows) if r["sha256"] == s) for s in example["support"]])
    for _ in range(2000):
        start = time.perf_counter_ns()
        enroll(views[idx], truth(cells[idx], False))
        timings.append((time.perf_counter_ns() - start) / 1000)
    names = ("gesture_results", "gesture_episodes", "rgb_results", "rgb_trials", "enrolled", "manifest",
             "encoding", "flow_results", "circuit_manifest", "circuit_results", "catalog_results",
             "interior_results", "interior_sources", "return_results", "persistent_results", "registration_results", "growth_results")
    result = dict(unbridged_conflicting_targets=float(np.mean(rates)), bridge_prediction_flip=float(np.mean(flips)),
                  max_observed_reversal_error=max(reversal), enrollment_microseconds=np.quantile(timings, [.5, .95]).tolist(),
                  composition_error_max=float(np.max(abs(compiled.third-direct.third))),
                  result_sha256={k: hashlib.sha256((ROOT / (k + ".json")).read_bytes()).hexdigest() for k in names})
    (ROOT / "audit_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(result)


if __name__ == "__main__":
    main()
