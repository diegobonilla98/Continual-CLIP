import json
from itertools import groupby

import numpy as np
import requests
import torch
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from research.temporal_orbits.algebra import compose, signature
from research.temporal_orbits.circuit_data import boundaries, fetch, iso, timestamp
from research.temporal_orbits.circuit_features import charts, encode_entries
from research.temporal_orbits.circuits import edges, fraction, template, tokens
from research.temporal_orbits.data import ROOT


def extend(clips):
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=6, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))))
    sources, entries = {}, {}
    key = lambda c: (c["session"], c["driver"], c["lap"])
    testing = sorted([c for c in clips if not c["training"]], key=key)
    for (race, driver, lap), grouped in groupby(testing, key):
        group = list(grouped)
        common = dict(session_key=race, driver_number=driver)
        laps = fetch(session, "laps", common, sources)
        ends = boundaries(next(r for r in laps if r["lap_number"] == lap + 1))[1:]
        t0 = min(timestamp(c["start"]) for c in group)
        points = fetch(session, "location", {**common, "date>": iso(t0-1), "date<": iso(ends[-1]+1)}, sources)
        assert all(p["driver_number"] == driver and p["session_key"] == race for p in points)
        stream = np.array(sorted((timestamp(p["date"]), p["x"], p["y"]) for p in points if p["x"] or p["y"]))
        stream = stream[np.r_[True, np.diff(stream[:, 0]) > 0]]
        t = stream[:, 0]
        if t[0] > t0 or t[-1] < ends[-1] or np.diff(t).max() > 2.5:
            raise ValueError(f"Incomplete extended telemetry in {race} {driver} {lap}")
        for c in group:
            begin, end = timestamp(c["start"]), ends[c["sector"]]
            query = np.r_[begin, t[(t > begin) & (t < end)], end]
            coords = np.column_stack([np.interp(query, t, axis) for axis in stream[:, 1:].T])
            entries[c["key"] + "_interior"] = charts(coords)
    (ROOT / "interior_sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8", newline="\n")
    encode_entries(entries)


def evaluate(clips):
    output = {}
    supports = sorted([c for c in clips if c["training"]], key=lambda c: (c["track"], c["sector"]))
    test = [c for c in clips if not c["training"]]
    for source in ("clip", "raw"):
        paths = [tokens(c, source) for c in supports]
        atoms = [signature(p) for p in paths]
        coords = np.stack([s.coordinates(3) for s in atoms])
        dst = np.stack([signature(tokens(c, source, atom=True)).coordinates(3) for c in test])
        answer = np.array([next(i for i, s in enumerate(supports) if (s["track"], s["sector"]) ==
                                (c["track"], c["sector"])) for c in test])
        scores = dst @ coords.T
        output[source + "_sectors"] = dict(accuracy=float(fraction(scores, answer).mean()), scores=scores.tolist(),
                                           answer=answer.tolist(), keys=[c["key"] for c in test])
        for track in ("vegas", "miami"):
            rows = []
            for c in test:
                if c["track"] != track:
                    continue
                choices = [i for i, s in enumerate(supports) if s["track"] == track]
                a, b, d = (choices[(c["sector"] + offset) % 3] for offset in range(3))
                words = [(a, b, d, a), (a, d, b, a)]
                observed = tokens(dict(key=c["key"] + "_interior"), source)
                sig = signature(observed)
                programs = [compose(atoms, w) for w in words]
                series = [np.concatenate([paths[j] for j in w]) for w in words]
                values = {f"level_{n}": np.array([sig.coordinates(n) @ p.coordinates(n) for p in programs])
                          for n in (1, 2, 3)}
                for name, read in (("ordered_template", template), ("first_last", edges)):
                    values[name] = np.array([read(observed) @ read(p) for p in series])
                rows.append(dict(key=c["key"], scores={k: v.tolist() for k, v in values.items()}))
            output[track + "_" + source] = dict(trials=rows, accuracy={k: float(fraction(
                np.array([r["scores"][k] for r in rows]), np.zeros(len(rows), dtype=int)).mean()) for k in rows[0]["scores"]})
    (ROOT / "interior_results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    print({k: v["accuracy"] for k, v in output.items()})


if __name__ == "__main__":
    recordings = json.loads((ROOT / "circuit_manifest.json").read_bytes())["clips"]
    with torch.inference_mode():
        extend(recordings)
    evaluate(recordings)
