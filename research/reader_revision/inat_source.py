import json
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from research.confirmation.encode import DINO, REVISION, encode
from research.reader_diagnosis.food_features import duplicates, fingerprint
from research.reader_diagnosis.food_study import write_json
from research.reader_revision.datasets import FEATURE_CACHE, INAT_IMAGES, INAT_METADATA, ROOT, sha256


SEED = 261202
STRATA = ("same_genus", "same_family", "different_order")
NUMBER = {"development": 6, "reserve": 12}
MINIMUM = np.array([24, 12, 6])
PLAN = ROOT / "inat_sources.json"


def species_records():
    raw = json.loads(INAT_METADATA.read_bytes())
    taxonomy = {c["id"]: c for c in raw["categories"] if c.get("genus") and c.get("family") and c.get("order")}
    label = {item["image_id"]: item["category_id"] for item in raw["annotations"]}
    records = defaultdict(list)
    for row in raw["images"]:
        category = label[row["id"]]
        if category in taxonomy:
            records[category].append(row)
    return taxonomy, records


def choose_pair(rng, taxonomy, phase, families, used_families, stratum):
    eligible = [category for category, row in taxonomy.items()
                if families[row["family"]] == phase and row["family"] not in used_families]
    key = {"same_genus": "genus", "same_family": "family", "different_order": "class"}[stratum]
    groups = defaultdict(list)
    for category in eligible:
        row = taxonomy[category]
        group = (row["kingdom"], row["class"], row[key])
        groups[group].append(category)
    choices = [rows for rows in groups.values() if len(rows) >= 2]
    for position in rng.permutation(len(choices)):
        category_ids = choices[position]
        for _ in range(24):
            first, second = map(int, rng.choice(category_ids, 2, replace=False))
            a, b = taxonomy[first], taxonomy[second]
            feasible = {"same_genus": a["family"] == b["family"],
                        "same_family": a["genus"] != b["genus"],
                        "different_order": a["order"] != b["order"] and a["family"] != b["family"]}
            if feasible[stratum]:
                yield first, second


def partition(records, pair, rng, seen_exact, seen_near):
    rows = []
    for label, category in enumerate(pair):
        for row in records(category):
            if row["encoded"] in seen_exact or row["decoded"] in seen_exact:
                continue
            if any((row["phash"] ^ other).bit_count() <= 4 for other in seen_near):
                continue
            rows.append(dict(role=label, **row))
    components = duplicates(rows)
    kept = [rows[key] for key, group in components.items()
            if len({rows[i]["role"] for i in group}) == 1]
    group_ids = sorted({row["creator_group"] for row in kept})
    position = {collective: i for i, collective in enumerate(group_ids)}
    grouped = np.zeros((len(position), 2), dtype=int)
    for row in kept:
        grouped[position[row["creator_group"]], row["role"]] += 1
    if np.any(grouped.sum(axis=0) < MINIMUM.sum()):
        return None
    for _ in range(512):
        memberships = rng.choice(3, size=len(group_ids), p=[.57, .28, .15])
        counts = np.stack([grouped[memberships == key].sum(axis=0) for key in range(3)])
        if np.all(counts >= MINIMUM[:, None]):
            return [dict(row, pool=int(memberships[position[row["creator_group"]]])) for row in kept]
    return None


def prepare():
    taxonomy, photos = species_records()
    rng = np.random.default_rng(SEED)
    names = sorted({r["family"] for r in taxonomy.values()})
    families = {name: "development" if rng.random() < .34 else "reserve" for name in names}
    seen_exact = set()
    seen_near = []
    use = set()
    creator_ids = {}

    @lru_cache(maxsize=256)
    def checked(category):
        output = []
        for row in photos[category]:
            path = INAT_IMAGES / row["file_name"]
            if path.is_file():
                content = path.read_bytes()
                raw, decoded, perceptual = fingerprint(content)
                creator = row.get("rights_holder") or str(row["id"])
                output.append(dict(file=row["file_name"], id=row["id"], license=row["license"], encoded=raw,
                                   decoded=decoded, phash=perceptual, creator_group=creator))
        return output

    manifest = []
    for phase in NUMBER:
        for tier in STRATA:
            for block in range(NUMBER[phase]):
                for pair in choose_pair(rng, taxonomy, phase, families, use, tier):
                    rows = partition(checked, pair, rng, seen_exact, seen_near)
                    if rows is not None:
                        break
                else:
                    raise ValueError(f"Insufficient eligible {phase} category pairs in {tier}")
                block_index = len(manifest)
                info = [taxonomy[key] for key in pair]
                use.update(row["family"] for row in info)
                group_map = {creator: i for i, creator in enumerate(sorted({r["creator_group"] for r in rows}))}
                for row in rows:
                    name = row["creator_group"]
                    row["creator_group"] = group_map[name]
                    row["study_creator_group"] = creator_ids.setdefault(name, len(creator_ids))
                    seen_exact.update((row["encoded"], row["decoded"]))
                    seen_near.append(row["phash"])
                counts = Counter((r["role"], r["pool"]) for r in rows)
                for role in (0, 1):
                    assert all(counts[(role, p)] >= MINIMUM[p] for p in range(3))
                assert len({(r["creator_group"], r["pool"]) for r in rows}) == len(group_map)
                manifest.append(dict(index=block_index, tier=tier, phase=phase, species=info, rows=rows))
                print("Verified source groups", phase, tier, block+1, len(rows), flush=True)
    write_json(PLAN, dict(seed=SEED, dataset_sha256=sha256(INAT_METADATA),
                          factors=["support", "query", "geometry"], blocks=manifest))


def cache_features(phase):
    source = json.loads(PLAN.read_bytes())
    blocks = [b for b in source["blocks"] if b["phase"] == phase]
    photos = []
    for row in (r for b in blocks for r in b["rows"]):
        path = INAT_IMAGES / row["file"]
        assert sha256(path) == row["encoded"]
        with Image.open(path) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
            photo.thumbnail((256, 256), Image.Resampling.LANCZOS)
            photos.append(photo)
    vectors = encode(photos)
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    path = FEATURE_CACHE / f"inat_{phase}.npz"
    np.savez_compressed(path, **vectors)
    write_json(ROOT / f"inat_{phase}_cache.json", dict(source_sha256=sha256(PLAN), vectors_sha256=sha256(path),
                                                     dino=dict(model=DINO, revision=REVISION), count=len(photos)))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if not PLAN.exists():
            prepare()
        cache_features("development")
