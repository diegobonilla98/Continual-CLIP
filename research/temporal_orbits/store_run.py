import hashlib
import json
import time
from itertools import product

import numpy as np

from research.temporal_orbits.algebra import compose, signature
from research.temporal_orbits.circuit_data import RACING
from research.temporal_orbits.circuits import tokens
from research.temporal_orbits.data import ROOT
from research.temporal_orbits.memory import SequenceMemory


def main():
    dataset = json.loads((ROOT / "circuit_manifest.json").read_bytes())["clips"]
    teach = sorted([c for c in dataset if c["training"]], key=lambda c: (c["track"], c["sector"]))
    atoms = [signature(tokens(c, "clip")) for c in teach]
    path = RACING / "registered_programs.sqlite"
    memory = SequenceMemory(path)
    existing = memory.db.execute("SELECT count(*) FROM programs").fetchone()[0]
    for i, state in enumerate(atoms):
        memory.register(str(i), state)
    words = list(product(range(6), repeat=4))
    rng = np.random.default_rng(20261201)
    order = rng.permutation(len(words))
    initial = {}
    times = []
    for index in order:
        word = [str(x) for x in words[index]]
        name = "w" + "".join(word)
        start = time.perf_counter_ns()
        memory.concatenate(name, word)
        times.append((time.perf_counter_ns() - start) / 1e6)
        if len(initial) < 32:
            initial[name] = memory.read(name).coordinates(3)
    memory.close()
    memory = SequenceMemory(path)
    for name, old in initial.items():
        assert np.array_equal(old, memory.read(name).coordinates(3))
    digest = hashlib.sha256()
    for word in words:
        name = "w" + "".join(map(str, word))
        stored = memory.read(name).coordinates(3)
        assert np.array_equal(stored, compose(atoms, word).coordinates(3))
        digest.update(stored.tobytes())
    count = memory.db.execute("SELECT count(*) FROM programs").fetchone()[0]
    assert count == len(words) + len(teach)
    memory.close()
    report = dict(atomic_programs=len(teach), composed_programs=len(words), initial_rows=existing,
                  payload_digest=digest.hexdigest(), old_rows_checked=len(initial),
                  roundtrip_checks=len(words), sqlite_bytes=path.stat().st_size,
                  registration_ms_median_p95=np.quantile(times, [.5, .95]).tolist())
    (ROOT / "persistent_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
