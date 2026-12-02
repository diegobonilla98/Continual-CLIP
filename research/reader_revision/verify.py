import json

import numpy as np
from threadpoolctl import threadpool_limits

from research.reader_diagnosis.cube import ELIGIBLE
from research.reader_diagnosis.food_features import duplicates
from research.reader_revision.confirm_mpi import hashes as mpi_hashes
from research.reader_revision.confirm_posterior import adjusted_interval, hashes as posterior_hashes
from research.reader_revision.creator_confirmation import hashes as creator_hashes
from research.reader_revision.curi_reserve import hashes as curi_hashes
from research.reader_revision.datasets import INAT_METADATA, ROOT, sha256
from research.reader_revision.inat_confirmation import file_hashes, score
from research.reader_revision.posterior_utility import build_priors


def read(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())


def sources():
    blocks = read("inat_sources")["blocks"]
    dev, reserve = ({taxon["family"] for b in blocks if b["phase"] == phase for taxon in b["species"]}
                    for phase in ("development", "reserve"))
    assert dev.isdisjoint(reserve)
    split = [r for b in blocks for r in b["rows"]]
    assert len({r["id"] for r in split}) == len(split)
    assert all(len(group) == 1 for group in duplicates(split).values())
    for b in blocks:
        groups = {}
        for r in b["rows"]:
            groups.setdefault(r["creator_group"], set()).add(r["pool"])
        assert all(len(g) == 1 for g in groups.values())
        assert all(sum(r["role"] == role and r["pool"] == part for r in b["rows"]) >= expected
                   for role in (0, 1) for part, expected in enumerate((24, 12, 6)))
    return {r["index"]: r["tier"] for r in blocks}


def posterior(archived, endpoint, prior, tiers):
    saved = archived["lock"]
    for name in ("siglip", "dino"):
        blocks = archived["all"][endpoint][name]
        assert len(blocks) == len(tiers)
        key = "outcomes" if endpoint == "blocks" else "trial_accuracy"
        for comparator, receipt in archived["prespecified"][name].items():
            deltas = []
            for block in blocks:
                delta = [r[saved["method"]]-r[comparator] for r in block[key]]
                assert len(delta) == len(ELIGIBLE)
                deltas.append(delta)
            actual = adjusted_interval(np.asarray(deltas) @ prior, tiers)
            assert actual == receipt


def creator_followup(prior):
    source = read("creator_confirmation_sources")
    previous = read("inat_sources")["blocks"]
    fresh = source["blocks"]
    old_families = {t["family"] for b in previous for t in b["species"]}
    new_families = {t["family"] for b in fresh for t in b["species"]}
    assert old_families.isdisjoint(new_families)
    all_sources = [r for b in previous+fresh for r in b["rows"]]
    assert all(len(group) == 1 for group in duplicates(all_sources).values())
    pools = [set(r["creator_group"] for r in b["rows"]) for b in fresh]
    assert sum(map(len, pools)) == len(set.union(*pools))
    if INAT_METADATA.is_file():
        assert sha256(INAT_METADATA) == source["source_sha256"]
        keys = {r["id"] for r in all_sources}
        raw = json.loads(INAT_METADATA.read_bytes())
        contributors = {r["id"]: r["rights_holder"] for r in raw["images"] if r["id"] in keys}
        old = {contributors[r["id"]] for b in previous for r in b["rows"]}
        new = [{contributors[r["id"]] for r in b["rows"]} for b in fresh]
        assert old.isdisjoint(set.union(*new)) and sum(map(len, new)) == len(set.union(*new))
        print("Verified original metadata creator exclusion across both studies.")
    results = read("creator_confirmation")
    assert results["lock"]["inputs"] == creator_hashes()
    tiers = np.asarray([b["tier"] for b in fresh])
    assert len(tiers) == 24
    names = ("aware_uniform_orbits", "adaptive", "labels_uniform_orbits")
    for encoder, blocks in results["outcomes"].items():
        data = np.asarray([[[r[m] for m in names] for r in b["outcomes"]] for b in blocks])
        weighted = np.einsum("nik,i->nk", data, prior)
        computed = results["summary"][encoder]
        np.testing.assert_array_equal(weighted.mean(axis=0), computed["accuracy"])
        for i, method in ((1, "over_adaptive"), (2, "over_labels")):
            assert adjusted_interval(weighted[:,0]-weighted[:,i], tiers) == computed[method]


def curi():
    test = read("curi_reserve")
    development = read("curi_binding_pilot")
    assert test["lock"]["inputs"] == curi_hashes()
    assert len(test["results"]) == 12
    previous = {r["image_sha256"] for r in development["selected_sources"].values() if "image_sha256" in r}
    assert previous.isdisjoint(test["source_hashes"].values())
    for method, baseline in (("oracle_object_crops","whole"), ("scene_graph_posterior","bag_of_attributes"),
                             ("deterministic_crops","whole")):
        rows = [r["balanced_accuracy"] for r in test["results"]]
        delta = np.asarray([r[method]-r[baseline] for r in rows])
        assert adjusted_interval(delta, np.zeros(len(rows), dtype=int)) == test["gains"][method]


def main():
    tier = sources()
    geometry = read("inat_confirmation")
    assert geometry["freeze"]["inputs"] == file_hashes()
    assert geometry["comparisons"] == score(geometry["episode_summary"], geometry["freeze"])
    structure = read("structure")
    assert structure["full_automorphisms"] == 48 and structure["bank_automorphisms"] == 12
    for contrast in structure["contrasts"].values():
        np.testing.assert_allclose(contrast["predictions"]["full"], contrast["predictions"]["bank_orbit"], atol=1e-10)
    prior = build_priors(np.asarray(structure["npn"]))["uniform_orbits"][ELIGIBLE]
    inat = read("soft_posterior_confirmation")
    assert inat["lock"]["hashes"] == posterior_hashes()
    order = np.asarray([tier[r["block"]] for r in inat["all"]["blocks"]["siglip"]])
    posterior(inat, "blocks", prior, order)
    mpi = read("mpi_confirmation")
    assert mpi["lock"]["hashes"] == mpi_hashes()
    posterior(mpi, "results", prior, np.zeros(12, dtype=int))
    assert set(read("mpi_probe_sources")["pixels_sha256"]).isdisjoint(read("mpi_reserve_sources")["pixels_sha256"])
    creator_followup(prior)
    curi()
    print("Verified source groups, five study locks, and every prespecified reserve endpoint")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
