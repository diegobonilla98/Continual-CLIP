import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(key):
    return json.loads((ROOT / (key + ".json")).read_bytes())


def verify():
    read_rgb = read("rgb_results")
    receipt = read("audit_results")
    for name, digest in receipt["result_sha256"].items():
        assert hashlib.sha256((ROOT / (name + ".json")).read_bytes()).hexdigest() == digest, name
    assert read("encoding")["manifest"] == receipt["result_sha256"]["manifest"]
    manifest = read("manifest")
    extension = read("return_results")
    hashes = [r["sha256"] for r in manifest + extension["rows"]]
    assert len(set(hashes)) == len(hashes) == 808
    by_hash = {r["sha256"]: r for r in manifest}
    for key, trial in read("rgb_trials").items():
        assert set(trial["train"]).isdisjoint(trial["test"])
        assert len(trial["train"]) == 6 and all(by_hash[k]["domain"] == "rgb" for k in trial["test"])
        y = np.array(trial["signs"])
        for method, signs in trial["decisions"].items():
            accuracy = (1 + y * np.array(signs)) / 2
            score = np.mean([accuracy[y == c].mean() for c in (-1, 1)])
            assert np.isclose(score, read_rgb[key][method])
    gestures = read("gesture_episodes")
    people = sorted({r["user"] for r in gestures})
    assert len(people) == 6 and len(gestures) == 18 * 4 * 2 * len(people)
    for rel, name in ((True, "limb_relative"), (False, "world")):
        selected = [r for r in gestures if r["relative"] == rel]
        estimate = np.mean([np.mean([r["accuracy"]["clip_area"][r["missing"]-3] for r in selected if r["user"] == u])
                            for u in people])
        assert np.isclose(estimate, read("gesture_results")[name]["clip_area"]["withheld"])
    captures = read("circuit_manifest")["clips"]
    teach, test = [[r for r in captures if r["training"] == value] for value in (True, False)]
    assert len(teach) == 6 and len(test) == 72
    assert {r["driver"] for r in teach}.isdisjoint(r["driver"] for r in test)
    assert len({(r["session"], r["driver"], r["lap"]) for r in test}) == 24
    for name in ("vegas_clip", "miami_clip", "vegas_raw", "miami_raw"):
        block = read("interior_results")[name]
        for method, mean in block["accuracy"].items():
            margins = [r["scores"][method][0] - r["scores"][method][1] for r in block["trials"]]
            m = np.array(margins)
            assert np.isclose(((m > 1e-9) + .5 * (abs(m) <= 1e-9)).mean(), mean)
    growth = read("growth_results")
    assert growth["total"] == growth["old_state_checks"] + growth["new_state_checks"] == 9072
    print(f"Verified {len(receipt['result_sha256'])} receipts, 808 video/event recordings, 24 racing blocks and 9072 program checks.")


if __name__ == "__main__":
    verify()
