import json

import numpy as np

from research.latent_interactions.birds import scorer
from research.latent_interactions.encode import BIRD, CACHE, ROOT
from research.partition_rules.boards import digest, save_json


FILES = ("bird_results.json", "product_results.json", "reserve_results.json", "layer_results.json")


def verify_factorization():
    gallery = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    data = np.stack((gallery, np.ones_like(gallery)), axis=2)
    labels = np.array([1., -1., -1., 1.])
    pairs = np.array([[[0, 0], [0, 1], [2, 0], [2, 1]]])
    inferred, edits = scorer(data, np.arange(4), labels, np.arange(4), pairs)
    assert np.array_equal(np.sign(inferred["bilinear"]), labels)
    assert np.array_equal(np.sign(inferred["shared_axis"]), labels)
    assert edits["additive"][0] == .5 and edits["bilinear"][0] == 1.


def main():
    verify_factorization()
    original, fresh = (json.loads((BIRD / f"{n}.json").read_bytes()) for n in ("natural_manifest", "assignment_manifest"))
    old = original["photos"]
    new = [r for r in fresh["photos"] if not r["support"]]
    hashed = {r["sha256"] for r in old}
    assert not hashed & {r["sha256"] for r in new}
    for draw in original["draws"]:
        example = [old[i] for i in draw]
        assert all(r["support"] for r in example) and len({r["species"] for r in example}) == 4
        assert {r["state"] for r in example} == set(range(4))
        assert not {r["species"] for r in example} & {r["species"] for r in new}
    for tag in ("clip", "siglip"):
        receipt = json.loads((CACHE / f"bird_{tag}_encoding.json").read_bytes())
        assert receipt["feature_sha256"] == digest(CACHE / f"bird_{tag}.npz")
    numbers = {name: digest(ROOT / name) for name in FILES}
    save_json(ROOT / "audit_results.json", {"result_sha256": numbers, "original_teaching_draws": len(original["draws"]),
                                             "fresh_files": len(new), "group_separation": True,
                                             "exact_factorization_and_additive_null": True})
    print("Bilinear and additive invariants, execution receipts and source separation verified.")


if __name__ == "__main__":
    main()
