import json
import sqlite3
import time
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from research.temporal_orbits.algebra import compose, signature
from research.temporal_orbits.circuit_data import RACING, TEST_DRIVERS
from research.temporal_orbits.circuits import fraction, tokens
from research.temporal_orbits.data import ROOT
from research.temporal_orbits.memory import SequenceMemory


def name(word):
    return "w" + "".join(map(str, word))


def main():
    original = RACING / "registered_programs.sqlite"
    if not original.exists():
        raise FileNotFoundError(original)
    target = RACING / "grown_programs.sqlite"
    if not target.exists():
        src, dest = sqlite3.connect(original), sqlite3.connect(target)
        src.backup(dest)
        src.close()
        dest.close()
    memory = SequenceMemory(target)
    short = list(product(range(6), repeat=4))
    long = list(product(range(6), repeat=5))
    before = np.stack([memory.read(name(w)).coordinates(3) for w in short])
    start = time.perf_counter()
    for word in long:
        memory.concatenate(name(word), [str(s) for s in word])
    seconds = time.perf_counter() - start
    memory.close()
    memory = SequenceMemory(target)
    states = np.stack([memory.read(name(w)).coordinates(3) for w in short + long])
    assert np.array_equal(before, states[:len(short)])
    atoms = [memory.read(str(i)) for i in range(6)]
    for i, word in enumerate(long, len(short)):
        assert np.array_equal(states[i], compose(atoms, word).coordinates(3))
    memory.close()
    sample = np.random.default_rng(20261201).choice(len(long), 256, replace=False)
    report = dict(old=len(short), added=len(long), total=len(states), old_state_checks=len(before),
                  new_state_checks=len(long), sqlite_bytes=target.stat().st_size,
                  append_seconds=seconds, new_test_indices=sample.tolist(), drivers={})
    clips = json.loads((ROOT / "circuit_manifest.json").read_bytes())["clips"]
    teach = sorted([c for c in clips if c["training"]], key=lambda c: (c["track"], c["sector"]))
    for driver in TEST_DRIVERS:
        choices = [c for c in clips if not c["training"] and c["driver"] == driver]
        bank = [min((c for c in choices if c["track"] == s["track"] and c["sector"] == s["sector"]),
                    key=lambda c: c["lap"]) for s in teach]
        paths = [tokens(c, "clip", atom=True) for c in bank]
        labels = np.r_[np.arange(len(short)), len(short) + sample]
        words = short + [long[i] for i in sample]
        old, expanded = [], []
        for i in range(0, len(words), 64):
            batch = words[i:i+64]
            observed = [np.concatenate([paths[s] for s in w]) for w in batch]
            scores = np.stack([signature(x).coordinates(3) for x in observed]) @ states.T
            truth = labels[i:i+len(batch)]
            expanded.extend(fraction(scores, truth))
            prior = truth < len(short)
            if np.any(prior):
                old.extend(fraction(scores[prior, :len(short)], truth[prior]))
        old, expanded = np.array(old), np.asarray(expanded)
        new_call = expanded[:len(short)]
        right = old == 1
        report["drivers"][str(driver)] = dict(old_catalog=float(old.mean()), expanded_old=float(new_call.mean()),
                                             expanded_new=float(expanded[len(short):].mean()),
                                             displaced_fraction=float((new_call[right] < 1).mean()))
    (ROOT / "growth_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(report["drivers"])


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
