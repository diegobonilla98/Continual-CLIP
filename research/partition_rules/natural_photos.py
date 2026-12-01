import json
from itertools import product

import numpy as np
import pandas as pd
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, embedding_space, encode_images, encode_texts, load_model_and_processor
from research.partition_rules.boards import DATA, ROOT, digest, save_json


CUB = DATA / "CUB_200_2011"
COLORS = ("black", "white")
PARTS = ("crown", "breast")
PHRASES = [f"a photo of a bird with a {c} crown and a {b} breast" for c, b in product(COLORS, repeat=2)]
PART_PROMPTS = [f"a photo of a bird with a {c} {p}" for p in PARTS for c in COLORS]
CROP_PROMPTS = [f"a close-up photo of {c} bird plumage" for c in COLORS]


def table(name, cols):
    return pd.read_csv(CUB / name, sep=r"\s+", names=cols, header=None, usecols=range(len(cols)))


def cohort():
    birds = table("images.txt", ["id", "path"]).set_index("id")
    birds["species"] = table("image_class_labels.txt", ["id", "species"]).set_index("id").species
    birds["train"] = table("train_test_split.txt", ["id", "train"]).set_index("id").train
    boxes = table("bounding_boxes.txt", ["id", "x", "y", "w", "h"]).set_index("id")
    points = table("parts/part_locs.txt", ["id", "part", "x", "y", "visible"])
    points = points[points.part.isin([4, 5])].pivot(index="id", columns="part")
    attr = table("attributes/image_attribute_labels.txt", ["id", "attribute", "yes", "cert"])
    attr = attr[attr.attribute.isin([117, 118, 305, 306])].pivot(index="id", columns="attribute")
    valid = (attr.cert >= 3).all(axis=1) & points.visible.all(axis=1)
    valid &= (attr.yes[305] + attr.yes[306] == 1) & (attr.yes[117] + attr.yes[118] == 1)
    birds["state"] = 2 * attr.yes[306] + attr.yes[118]
    blocks = json.loads((ROOT / "manifest.json").read_text())
    excluded = {p for block in blocks for p, _ in block["birds"]["sources"]}
    selected = birds[valid & ((birds.species % 3 == 0) == birds.train.astype(bool))]
    records = []
    for row in selected.itertuples():
        path = CUB / "images" / row.path
        if path.relative_to(DATA).as_posix() in excluded:
            continue
        size = max(3, round(.18 * max(boxes.w[row.Index], boxes.h[row.Index])))
        centers = [[float(points.x[p][row.Index]), float(points.y[p][row.Index])] for p in (5, 4)]
        records.append({"id": row.Index, "path": row.path, "sha256": digest(path), "state": row.state,
                        "species": row.species, "support": bool(row.train), "size": size, "centers": centers})
    rng = np.random.default_rng(59177)
    pools = [[i for i, row in enumerate(records) if row["support"] and row["state"] == s] for s in range(4)]
    draws = []
    for _ in range(64):
        while True:
            selection = [int(rng.choice(pool)) for pool in pools]
            if len({records[i]["species"] for i in selection}) == 4:
                draws.append(rng.permutation(selection).tolist())
                break
    return {"photos": records, "draws": draws, "protocol": digest(ROOT / "natural_protocol.md")}


def views(row):
    path = CUB / "images" / row["path"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"Changed bird photograph {path}")
    with Image.open(path) as source:
        image = source.convert("RGB")
    side = min(row["size"], *image.size)
    cells = []
    for x, y in row["centers"]:
        left = int(np.clip(round(x - side / 2), 0, image.width - side))
        top = int(np.clip(round(y - side / 2), 0, image.height - side))
        cells.append(image.crop((left, top, left + side, top + side)))
    return [image, *cells]


def encode_source(name, records):
    model, proc, device = load_model_and_processor(name, local_files_only=True)
    text = encode_texts(model, proc, PHRASES + PART_PROMPTS + CROP_PROMPTS).cpu().numpy()
    pooled, local, luminosity = [], [], []
    for i in range(0, len(records), 16):
        batches = [views(r) for r in records[i:i + 16]]
        vectors = encode_images(model, proc, [v for batch in batches for v in batch], batch_size=16).cpu().numpy()
        vectors = vectors.reshape(len(batches), 3, -1)
        pooled.extend(vectors[:, 0])
        local.extend(vectors[:, 1:] @ (text[9] - text[8]))
        luminosity.extend([[np.median(np.asarray(v.convert("L"))) - 127.5 for v in batch[1:]] for batch in batches])
    pooled = np.stack(pooled)
    phrase = pooled @ text[:4].T
    parts = pooled @ (text[[5, 7]] - text[[4, 6]]).T
    return {"pooled": pooled, "whole_parts": parts, "localized": np.array(local),
            "luma": np.array(luminosity), "phrase": phrase}


def main():
    manifest_path = ROOT / "natural_manifest.json"
    if not manifest_path.exists():
        save_json(manifest_path, cohort())
    manifest = json.loads(manifest_path.read_text())
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        features = encode_source(name, manifest["photos"])
        path = ROOT / f"natural_{tag}.npz"
        np.savez_compressed(path, **features)
        save_json(ROOT / f"natural_{tag}_receipt.json", {"features": digest(path), "space": embedding_space(name),
                  "manifest": digest(manifest_path), "source": digest(ROOT / "natural_photos.py")})
        print(tag, len(manifest["photos"]), flush=True)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
