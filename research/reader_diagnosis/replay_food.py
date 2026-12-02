import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.reader_diagnosis.food_features import CACHE, ROOT
from research.reader_diagnosis.food_study import grammars, locked_inputs, read_arrays, sample_blocks, table_grid


def main():
    manifest = json.loads((ROOT / "food_manifest.json").read_bytes())
    archived = json.loads((ROOT / "food_test.json").read_bytes())
    frozen = archived["lock"]
    assert frozen["hashes"] == locked_inputs()
    arrays = read_arrays(CACHE / "food_features.npz", manifest["feature_sha256"])
    all_priors = grammars()
    tested_priors = {name: all_priors[name] for name in ("matched", "expanded", "broad", frozen["generic"])}
    fresh, margins, _ = sample_blocks(manifest, arrays, False, tested_priors, frozen["prior"], True)
    assert fresh == archived["episodes"]
    with np.load(ROOT / "food_margins.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(margins, stored["margins"])
    grid = table_grid(manifest, arrays, tested_priors)
    assert grid == archived["table_grid"]
    print("Independently refit all 10,640 Food-101 test episodes in a fresh process. All scores and margins agree.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
