import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, load_model_and_processor
from research.emerging_concepts.bus_reserve import BOXES
from research.emerging_concepts.cache import ROOT as STAGED
from research.emerging_concepts.cache import features as frozen_features
from research.emerging_concepts.score import outcomes
from research.latent_interactions.products import INPUT, ROOT, spaces
from research.partition_rules.boards import digest, save_json
from retrieval import unit


VIEWS = ("full", "gray", "box", "gray_box")


def decode(record):
    source = Path(record["path"])
    if digest(source) != record["sha256"]:
        raise ValueError(f"Incorrect media for {record['unit']}")
    with Image.open(source) as handle:
        image = ImageOps.exif_transpose(handle).convert("RGB")
    resized = ImageOps.contain(image, (320, 250))
    ox, oy = (320 - resized.width) // 2, (250 - resized.height) // 2
    a, b, c, d = BOXES[record["unit"]]
    crop = image.crop(tuple(round(v) for v in ((a - ox) * image.width / resized.width,
                                              (b - oy) * image.height / resized.height,
                                              (c - ox) * image.width / resized.width,
                                              (d - oy) * image.height / resized.height)))
    gray = lambda img: ImageOps.grayscale(img).convert("RGB")
    return [ImageOps.pad(view, (224, 224), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
            for view in (image, gray(image), crop, gray(crop))]


def assess(staged, reserve, y, paired, support, contrasts):
    scores = []
    for pos in combinations(support, 4):
        mean = unit(staged[list(pos), 0].mean(axis=0))
        for rival in contrasts:
            normal = unit(mean - staged[rival, 0])
            scores.append([outcomes(view @ normal, y, paired) for view in reserve.transpose(1, 0, 2)])
    return dict(zip(VIEWS, np.mean(scores, axis=0).tolist()))


def main():
    manifest_path = STAGED / "manifest.json"
    reserve_path = STAGED / "bus_sources.json"
    manifest = json.loads(manifest_path.read_bytes())
    reserve = json.loads(reserve_path.read_bytes())
    case = next(c for c in manifest["cases"] if c["concept"]["id"] == "byd-bd11")
    index = {k: i for i, k in enumerate(manifest["assets"])}
    positives = np.array([index[r["id"]] for r in case["support"]])
    ids = set(case["concept"]["matched_control_ids"])
    rivals = {}
    for row in sorted(case["gallery"], key=lambda r: r["id"]):
        if row["control_id"] in ids:
            rivals.setdefault(row["group"], index[row["id"]])
    known = {r["original_sha256"] for key in ("gallery", "support") for r in case[key]}
    if any(r["sha256"] in known for r in reserve):
        raise ValueError("Bus reserve overlaps enrollment media")
    y = np.array([r["model"] == "BYD BD11" for r in reserve])
    capture = np.array([r["group"] for r in reserve])
    same = np.equal.outer(capture[y], capture[~y])
    pictures = [image for r in reserve for image in decode(r)]
    report = {"source": digest(ROOT / "reserve.py"), "protocol": digest(ROOT / "BUS_CHECK.md"),
              "reserve": digest(reserve_path), "metric_order": ["all_pairs", "same_outing"], "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, device = load_model_and_processor(name, local_files_only=True)
        p, l = frozen_features(model, processor, device, name, pictures)
        with np.load(INPUT / f"{tag}_features.npz", allow_pickle=False) as archive:
            staged = archive["patches"]
            baseline = archive["pooled"][positives, 0]
        size = len(staged)
        local = np.concatenate((staged, l.reshape(len(reserve), len(VIEWS), *l.shape[-2:])))
        features = spaces(local, np.random.default_rng(591133))
        report["models"][tag] = {key: assess(values[:size], values[size:], y, same, positives, rivals.values())
                                 for key, values in features.items()}
        baseline = p.reshape(len(reserve), len(VIEWS), -1) @ unit(baseline.mean(axis=0))
        report["models"][tag]["centroid5"] = {key: outcomes(baseline[:, i], y, same) for i, key in enumerate(VIEWS)}
        print(tag, report["models"][tag], flush=True)
        del model
    save_json(ROOT / "reserve_results.json", report)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
