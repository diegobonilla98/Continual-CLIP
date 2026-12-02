import json
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from research.confirmation.encode import encode
from research.reader_diagnosis.cube import ELIGIBLE
from research.reader_diagnosis.food_features import fingerprint
from research.reader_diagnosis.food_study import write_json
from research.reader_revision.confirm_posterior import adjusted_interval
from research.reader_revision.datasets import INAT_IMAGES, INAT_METADATA, ROOT, sha256
from research.reader_revision.inat_source import STRATA, choose_pair, partition, species_records
from research.reader_revision.posterior_utility import POLICIES, build_priors
from research.reader_revision.soft_posterior import possible_teaching_events, process


SEED = 629231
PAIRS_PER_STRATUM = 8
PLAN = ROOT / "creator_confirmation_sources.json"
LOCK = ROOT / "creator_lock.json"
OUTPUT = ROOT / "creator_confirmation.json"
FILES = ("creator_confirmation.py", "run_creator_confirmation.py", "CREATOR_PROTOCOL.md",
         "creator_confirmation_sources.json", "soft_posterior.py", "posterior_lock.json", "structure.json")


def sources():
    old = json.loads((ROOT / "inat_sources.json").read_bytes())["blocks"]
    removed_families = {t["family"] for b in old for t in b["species"]}
    old_rows = [r for b in old for r in b["rows"]]
    original_ids = {row["id"] for row in old_rows}
    seen_exact = {r[k] for r in old_rows for k in ("encoded", "decoded")}
    seen_near = [r["phash"] for r in old_rows]
    raw = json.loads(INAT_METADATA.read_bytes())
    old_creators = {row.get("rights_holder") for row in raw["images"] if row["id"] in original_ids}
    raw.clear()
    taxonomy, photos = species_records()
    possible = {k: [r for r in photos[k] if r.get("rights_holder") and r["rights_holder"] not in old_creators]
                for k,v in taxonomy.items() if v["family"] not in removed_families}
    taxonomy = {k: t for k,t in taxonomy.items() if len(possible.get(k, ())) >= 42}
    families = {t["family"]: "fresh" for t in taxonomy.values()}
    seen_creators = set(old_creators)
    chosen_families = set()
    rng = np.random.default_rng(SEED)

    @lru_cache(maxsize=256)
    def checked(category):
        output = []
        for r in possible[category]:
            file = INAT_IMAGES / r["file_name"]
            if file.is_file():
                compressed, decoded, perceptual = fingerprint(file.read_bytes())
                output.append(dict(file=r["file_name"], id=r["id"], license=r["license"],
                                   encoded=compressed, decoded=decoded, phash=perceptual,
                                   creator_group=r["rights_holder"]))
        return output

    def available(category):
        return [r for r in checked(category) if r["creator_group"] not in seen_creators]

    blocks = []
    for tier in STRATA:
        for local in range(PAIRS_PER_STRATUM):
            for pair in choose_pair(rng, taxonomy, "fresh", families, chosen_families, tier):
                if any(sum(r["rights_holder"] not in seen_creators for r in possible[member]) < 42 for member in pair):
                    continue
                rows = partition(available, pair, rng, seen_exact, seen_near)
                if rows is not None:
                    break
            else:
                raise ValueError(f"Creator-disjoint source quota failed in {tier} after {local} accepted pairs")
            named = sorted({r["creator_group"] for r in rows})
            creator_index = {name: j+len(seen_creators) for j,name in enumerate(named)}
            assert not seen_creators.intersection(named)
            for row in rows:
                row["creator_group"] = creator_index[row["creator_group"]]
                seen_exact.update((row["encoded"],row["decoded"]))
                seen_near.append(row["phash"])
            seen_creators.update(named)
            species = [taxonomy[k] for k in pair]
            chosen_families.update(t["family"] for t in species)
            blocks.append(dict(index=100+len(blocks), tier=tier, species=species, rows=rows))
            print("Creator-disjoint source pair", tier, local+1, len(rows), flush=True)
    write_json(PLAN, dict(source_sha256=sha256(INAT_METADATA), blocks=blocks))


def hashes():
    return {f: sha256(ROOT / f) for f in FILES}


def lock():
    assert not OUTPUT.exists()
    if not PLAN.exists():
        sources()
    comparator = json.loads((ROOT / "posterior_lock.json").read_bytes())["comparator"]
    assert comparator == "adaptive"
    write_json(LOCK, dict(inputs=hashes(), comparator=comparator, minimum_accuracy_gain=.02))


def confirm():
    assert not OUTPUT.exists()
    locked = json.loads(LOCK.read_bytes())
    assert locked["inputs"] == hashes()
    blocks = json.loads(PLAN.read_bytes())["blocks"]
    assert len(blocks) == 24
    photographs = []
    for row in (r for b in blocks for r in b["rows"]):
        location = INAT_IMAGES / row["file"]
        assert sha256(location) == row["encoded"]
        with Image.open(location) as file:
            img = ImageOps.exif_transpose(file).convert("RGB")
            img.thumbnail((256,256), Image.Resampling.LANCZOS)
            photographs.append(img)
    features = encode(photographs)
    structure = json.loads((ROOT / "structure.json").read_bytes())
    priors = build_priors(np.asarray(structure["npn"]))
    hypotheses = {name: possible_teaching_events(priors[name]) for name in POLICIES}
    results = {name: [] for name in ("siglip", "dino")}
    start = 0
    for block in blocks:
        rows = block["rows"]
        end = start+len(rows)
        pools = tuple(tuple(np.array([i for i, row in enumerate(rows)
                                     if row["role"] == role and row["pool"] == part])
                            for part in range(3)) for role in (0,1))
        for name in results:
            vectors = features[name][start:end].astype(np.float64)
            results[name].append(process(vectors, pools, block["index"], priors, hypotheses))
        start = end
        print("Creator-disjoint evaluation", block["index"], flush=True)
    tiers = np.asarray([block["tier"] for block in blocks])
    summary = {}
    for encoder, values in results.items():
        task = np.asarray([[[r[m] for m in ("aware_uniform_orbits", "adaptive", "labels_uniform_orbits")]
                            for r in block["outcomes"]] for block in values])
        weighted = np.einsum("nik,i->nk", task, priors["uniform_orbits"][ELIGIBLE])
        summary[encoder] = dict(accuracy=weighted.mean(axis=0).tolist(),
                                over_adaptive=adjusted_interval(weighted[:,0]-weighted[:,1], tiers),
                                over_labels=adjusted_interval(weighted[:,0]-weighted[:,2], tiers))
        print(encoder, {k: v["mean"] for k,v in summary[encoder].items() if isinstance(v,dict)}, flush=True)
    write_json(OUTPUT, dict(lock=locked, outcomes=results, summary=summary))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        lock()
