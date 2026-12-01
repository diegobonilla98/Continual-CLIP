import sqlite3

import numpy as np

from research.temporal_orbits.algebra import Signature, compose


class SequenceMemory:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS programs (name TEXT PRIMARY KEY, dimension INTEGER NOT NULL, state BLOB NOT NULL)")

    def close(self):
        self.db.close()

    def register(self, name, program):
        d = len(program.first)
        levels = (program.first, program.second, program.third)
        if not name or any(x.shape != (d,) * k for k, x in enumerate(levels, 1)) or d == 0:
            raise ValueError("Invalid program name or tensor dimensions")
        payload = np.concatenate([x.ravel() for x in levels]).astype("<f8").tobytes()
        with self.db:
            added = self.db.execute("INSERT OR IGNORE INTO programs VALUES (?, ?, ?)", (name, d, payload))
            if not added.rowcount:
                stored = self.db.execute("SELECT dimension, state FROM programs WHERE name = ?", (name,)).fetchone()
                if stored != (d, payload):
                    raise ValueError(f"A different program already owns {name}")

    def read(self, name):
        record = self.db.execute("SELECT dimension, state FROM programs WHERE name = ?", (name,)).fetchone()
        if record is None:
            raise KeyError(name)
        d, payload = record
        v = np.frombuffer(payload, dtype="<f8")
        return Signature(v[:d], v[d:d+d*d].reshape(d, d), v[d+d*d:].reshape(d, d, d))

    def concatenate(self, name, parts):
        if not parts:
            raise ValueError("A sequence needs at least one registered part")
        states = {p: self.read(p) for p in set(parts)}
        self.register(name, compose(states, parts))
