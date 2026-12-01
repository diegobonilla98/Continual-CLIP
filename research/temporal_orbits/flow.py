import json

import cv2
import numpy as np

from research.temporal_orbits.data import CACHE, PAIRS, ROOT
from research.temporal_orbits.readout import centroid, correct


def describe(frames):
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    steps = []
    for first, last in zip(gray, gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(first, last, None, .5, 3, 21, 4, 7, 1.5, 0)
        length = np.linalg.norm(flow, axis=-1)
        moving = length >= np.quantile(length, .9)
        steps.append(np.r_[flow.mean(axis=(0, 1)), flow[moving].mean(axis=0),
                           cv2.resize(flow, (3, 3), interpolation=cv2.INTER_AREA).flatten()])
    return np.mean(steps, axis=0)


def main():
    rows = [r for r in json.loads((ROOT / "manifest.json").read_bytes()) if r["domain"] == "rgb"]
    desc = np.stack([describe(np.load(CACHE / "frames" / (r["sha256"] + ".npy"))) for r in rows])
    lookup = {r["sha256"]: i for i, r in enumerate(rows)}
    trials = json.loads((ROOT / "rgb_trials.json").read_bytes())
    output = {}
    for key, trial in trials.items():
        teach = key.split("_to_")[0]
        train = [lookup[k] for k in trial["train"]]
        test = [lookup[k] for k in trial["test"]]
        sign = np.array([1 if rows[i]["label"] == PAIRS[teach][0] else -1 for i in train])
        scores = centroid(desc[train], sign, desc[test])
        y = np.array(trial["signs"])
        right = correct(scores, y)
        output[key] = dict(accuracy=float(np.mean([right[y == s].mean() for s in (-1, 1)])),
                           decisions=np.sign(scores).tolist())
    (ROOT / "flow_results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    print({k: round(v["accuracy"], 3) for k, v in output.items()})


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
