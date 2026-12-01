import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from research.temporal_orbits.data import CACHE, ROOT


RUNS = {"vegas": (9189, 9644), "miami": (9078, 9507)}
RACING = CACHE / "openf1"
TRAIN_DRIVERS = (1, 14, 44)
TEST_DRIVERS = (4, 16, 63, 81)


def timestamp(value):
    return datetime.fromisoformat(value).timestamp()


def iso(seconds):
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def fetch(client, endpoint, params, sources):
    url = "https://api.openf1.org/v1/" + endpoint
    key = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
    dest = RACING / (key + ".json")
    if not dest.exists():
        response = client.get(url, params=params, timeout=(15, 90))
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list) or not data:
            raise ValueError(f"No records returned for {params}")
        partial = dest.with_suffix(".partial")
        partial.write_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
        partial.replace(dest)
        time.sleep(0.45)
    content = dest.read_bytes()
    sources[key] = dict(endpoint=endpoint, params=params, sha256=hashlib.sha256(content).hexdigest())
    return json.loads(content)


def boundaries(lap):
    durations = [lap[f"duration_sector_{i}"] for i in (1, 2, 3)]
    if not lap["date_start"] or lap["is_pit_out_lap"] or not all(durations) or not lap["lap_duration"]:
        return None
    if min(durations) <= 0 or abs(sum(durations) - lap["lap_duration"]) > 1:
        return None
    return timestamp(lap["date_start"]) + np.cumsum([0., *durations])


def obtain():
    RACING.mkdir(parents=True, exist_ok=True)
    client = requests.Session()
    client.mount("https://", HTTPAdapter(max_retries=Retry(total=6, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))))
    sources, clips, blocks = {}, [], []
    for track, sessions in RUNS.items():
        for phase, session in enumerate(sessions):
            drivers = TEST_DRIVERS if phase else TRAIN_DRIVERS
            for index, driver in enumerate(drivers):
                common = dict(session_key=session, driver_number=driver)
                source = fetch(client, "laps", common, sources)
                valid = {r["lap_number"]: boundaries(r) for r in source if boundaries(r) is not None}
                median = np.median([b[-1] - b[0] for b in valid.values()])
                for window in ((8, 16, 24) if phase else (8,)):
                    eligible = [n for n in range(window, window + 5)
                                if n in valid and n+1 in valid and abs(valid[n][-1] - valid[n+1][0]) <= 1
                                and all(abs((valid[j][-1] - valid[j][0]) / median - 1) <= .15 for j in (n, n+1))]
                    if not eligible:
                        blocks.append(dict(track=track, driver=driver, window=window, selected=None))
                        continue
                    lap = eligible[0]
                    starts, following = valid[lap], valid[lap + 1]
                    intervals = [(index, starts[index], starts[index + 1])] if not phase else [
                        (i, starts[i], following[i]) for i in range(3)]
                    t0, t1 = min(c[1] for c in intervals), max(c[2] for c in intervals)
                    params = {**common, "date>": iso(t0 - 1), "date<": iso(t1 + 1)}
                    points = fetch(client, "location", params, sources)
                    if any(p["driver_number"] != driver or p["session_key"] != session for p in points):
                        raise ValueError("Mismatched location stream")
                    positions = np.array(sorted((timestamp(p["date"]), p["x"], p["y"]) for p in points
                                                if p["x"] or p["y"]))
                    t, xy = positions[:, 0], positions[:, 1:]
                    indices = np.r_[True, np.diff(t) > 0]
                    t, xy = t[indices], xy[indices]
                    if t[0] > t0 or t[-1] < t1 or np.diff(t).max() > 2.5:
                        raise ValueError(f"Incomplete telemetry in {track} {driver} {lap}")
                    blocks.append(dict(track=track, driver=driver, window=window, selected=lap))
                    for sector, begin, end in intervals:
                        times = np.r_[begin, t[(t > begin) & (t < end)], end]
                        coords = np.column_stack([np.interp(times, t, axis) for axis in xy.T])
                        key = f"{track}_{session}_{driver}_{lap}_{sector}"
                        np.save(RACING / key, coords, allow_pickle=False)
                        if phase:
                            atom_times = np.r_[begin, t[(t > begin) & (t < starts[sector + 1])], starts[sector + 1]]
                            atom = np.column_stack([np.interp(atom_times, t, axis) for axis in xy.T])
                            np.save(RACING / (key + "_atom.npy"), atom, allow_pickle=False)
                        clips.append(dict(key=key, track=track, session=session, driver=driver, lap=lap,
                                          sector=sector, training=not phase, start=iso(begin), end=iso(end),
                                          position_count=len(times), digest=hashlib.sha256(coords.tobytes()).hexdigest()))
            print(track, session, len(clips), flush=True)
    (ROOT / "circuit_manifest.json").write_text(json.dumps(dict(sources=sources, clips=clips, blocks=blocks), indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    obtain()
