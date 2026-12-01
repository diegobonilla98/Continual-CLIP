import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, embedding_space, encode_images, load_model_and_processor
from research.partition_rules.boards import digest, save_json


ROOT = Path(__file__).resolve().parent
BIRD = ROOT.parent / "partition_rules"
CACHE = Path(".artifacts/latent_interactions")
DATA = Path(os.environ.get("FCS_DATA_ROOT", "D:/hf")) / "CUB_200_2011" / "images"
SOURCES = ("natural_manifest", "assignment_manifest")


def views(row):
    source = DATA / row["path"]
    if digest(source) != row["sha256"]:
        raise ValueError(f"Image changed: {row['path']}")
    with Image.open(source) as handle:
        image = handle.convert("RGB")
    side = min(row["size"], *image.size)
    parts = []
    for x, y in row["centers"]:
        left = int(np.clip(round(x - side / 2), 0, image.width - side))
        top = int(np.clip(round(y - side / 2), 0, image.height - side))
        parts.append(image.crop((left, top, left + side, top + side)))
    return [image, *parts]


def encode(model, processor, photos):
    frozen, raw = [], []
    for i in range(0, len(photos), 16):
        sample = [views(row) for row in photos[i:i + 16]]
        vectors = encode_images(model, processor, [im for group in sample for im in group], batch_size=24)
        frozen.extend(vectors.cpu().numpy().reshape(len(sample), 3, -1))
        raw.extend([[np.asarray(src.resize((8, 8), Image.Resampling.BOX)).flatten()
                     for src in group[1:]] for group in sample])
    return np.stack(frozen), np.asarray(raw, dtype=np.float32) / 255.


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    manifests = [json.loads((BIRD / f"{key}.json").read_bytes()) for key in SOURCES]
    original = manifests[0]["photos"]
    fresh = [x for x in manifests[1]["photos"] if not x["support"]]
    photos = [*original, *fresh]
    if len(photos) != len({row["sha256"] for row in photos}):
        raise ValueError("Gallery overlaps a teaching or earlier evaluation file")
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, device = load_model_and_processor(name, local_files_only=True)
        start = time.perf_counter()
        vectors, rgb = encode(model, processor, photos)
        file = CACHE / f"bird_{tag}.npz"
        np.savez_compressed(file, frozen=vectors, pixels=rgb)
        receipt = {"feature_sha256": digest(file), "space": embedding_space(name), "photos": len(photos),
                   "seconds": time.perf_counter() - start, "device": str(device),
                   "source": digest(ROOT / "encode.py"),
                   "manifests": {k: digest(BIRD / f"{k}.json") for k in SOURCES}}
        save_json(CACHE / f"bird_{tag}_encoding.json", receipt)
        print(tag, receipt["seconds"], flush=True)
        del model


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
