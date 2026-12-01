import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_images, load_model_and_processor
from research.emerging_concepts.cache import PROMPTS, ROOT
from research.emerging_concepts.contrast_budget import choose
from research.emerging_concepts.score import apply_rule, outcomes, profile
from research.partition_rules.boards import digest, save_json
from retrieval import unit


BOXES = {"ED151": (15, 25, 303, 224), "LF26KUB": (34, 8, 278, 248),
         "LF26GLG": (62, 86, 217, 237), "LB69JPV": (60, 53, 264, 198),
         "80426": (72, 53, 256, 222), "LJ24ZKX": (61, 58, 258, 207)}


def collect(rows, manifest):
    seen = {v[1] for v in manifest["assets"].values()}
    seen.update(r["original_sha256"] for c in manifest["cases"] for r in c["support"] + c["gallery"])
    batches = []
    for r in rows:
        if digest(Path(r["path"])) != r["sha256"] or r["sha256"] in seen:
            raise ValueError(f"Recorded bytes changed or overlap prior photos: {r['unit']}")
        seen.add(r["sha256"])
        with Image.open(r["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        resized = ImageOps.contain(image, (320, 250))
        ox, oy = (320 - resized.width) // 2, (250 - resized.height) // 2
        x1, y1, x2, y2 = BOXES[r["unit"]]
        box = ((x1 - ox) * image.width / resized.width, (y1 - oy) * image.height / resized.height,
               (x2 - ox) * image.width / resized.width, (y2 - oy) * image.height / resized.height)
        cropped = image.crop(tuple(round(v) for v in box))
        batches.extend(ImageOps.pad(photo, (224, 224), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
                       for photo in (image, cropped, ImageOps.grayscale(cropped).convert("RGB")))
    return batches


def score(cache, data, case, lookup, y, same):
    prompt = dict(zip(cache["prompts"], cache["text"]))
    vocab = np.stack([prompt[p] for p in PROMPTS])
    axes = unit(vocab[::2] - vocab[1::2])
    staged = cache["pooled"][:, 0]
    profiles = profile(staged @ axes.T)
    test = profile(data @ axes.T)
    positive = np.array([lookup[r["id"]] for r in case["support"]])
    rivals = {}
    for r in case["gallery"]:
        if r["control_id"] in case["concept"]["matched_control_ids"]:
            rivals.setdefault(r["group"], lookup[r["id"]])
    results = {"centroid5": [outcomes(view @ unit(staged[positive].mean(axis=0)), y, same) for view in data]}
    for name in ("requested", "detailed", "coarse"):
        results[f"text_{name}"] = [outcomes(view @ prompt[case["prompts"][name]], y, same) for view in data]
    estimates = {}
    for num in (1, 2):
        for chosen in combinations(rivals.values(), num):
            for target in combinations(positive, 5 - num):
                target = list(target)
                chosen = list(chosen)
                rule = choose(profiles, target, chosen)
                for j, view in enumerate(data):
                    mean, minimum = apply_rule(test[j], rule)
                    signed = view @ unit(unit(staged[target].mean(axis=0)) - unit(staged[chosen].mean(axis=0)))
                    for kind, value in (("mean", mean), ("conjunction", minimum), ("signed", signed)):
                        estimates.setdefault(f"{5-num}_{num}_{kind}", [[], [], []])[j].append(outcomes(value, y, same))
    results.update({k: np.mean(items, axis=1).tolist() for k, items in estimates.items()})
    return results


def main():
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    case = next(c for c in manifest["cases"] if c["concept"]["id"] == "byd-bd11")
    sources = json.loads((ROOT / "bus_sources.json").read_bytes())
    lookup = {k: i for i, k in enumerate(manifest["assets"])}
    y = np.array([r["model"] == "BYD BD11" for r in sources])
    groups = np.array([r["group"] for r in sources])
    same = np.equal.outer(groups[y], groups[~y])
    assert same.sum() == 1
    data = collect(sources, manifest)
    report = {"manifest": digest(manifest_path), "reserve": digest(ROOT / "bus_sources.json"),
              "source": digest(ROOT / "bus_reserve.py"), "crop_coordinates_on_320x250_pad": BOXES,
              "view_order": ["full", "box", "gray_box"], "metric_order": ["all_nine_pairs", "same_outing_pair"],
              "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        vectors = encode_images(model, processor, data).cpu().numpy().reshape(len(sources), 3, -1).transpose(1, 0, 2)
        with np.load(ROOT / f"{tag}_features.npz", allow_pickle=False) as cache:
            scores = score(dict(cache), vectors, case, lookup, y, same)
        report["models"][tag] = scores
        print(tag, {key: np.round(value, 3).tolist() for key, value in scores.items()}, flush=True)
        del model
    save_json(ROOT / "bus_reserve_results.json", report)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
