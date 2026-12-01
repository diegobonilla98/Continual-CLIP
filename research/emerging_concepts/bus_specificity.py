import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_images, load_model_and_processor
from research.emerging_concepts.bus_reserve import BOXES, collect
from research.emerging_concepts.cache import PROMPTS, ROOT
from research.emerging_concepts.contrast_budget import choose
from research.emerging_concepts.score import apply_rule, blank_controls, outcomes, profile
from research.emerging_concepts.vocabulary import PAIRS
from research.partition_rules.boards import digest, save_json
from retrieval import unit


def exterior(rows):
    results = []
    for r in rows:
        with Image.open(Path(r["path"])) as source:
            photo = ImageOps.pad(ImageOps.exif_transpose(source).convert("RGB"), (320, 250),
                                method=Image.Resampling.BICUBIC, color=(127, 127, 127))
        ImageDraw.Draw(photo).rectangle(BOXES[r["unit"]], fill=(127, 127, 127))
        results.append(ImageOps.pad(photo, (224, 224), method=Image.Resampling.BICUBIC, color=(127, 127, 127)))
    return results


def test(staged, data, axes, enrollment, y, same):
    known = profile(staged @ axes.T)
    observed = profile(data @ axes.T)
    results = []
    keywords = Counter()
    for target, rival in enrollment:
        program = choose(known, target, [rival])
        cols = program[0]
        keywords.update(PAIRS[c % len(PAIRS)][int(c >= len(PAIRS))] for c in cols)
        results.append([outcomes(apply_rule(view, program)[1], y, same) for view in observed])
    return np.mean(results, axis=0), keywords.most_common()


def main():
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    sources = json.loads((ROOT / "bus_sources.json").read_bytes())
    case = next(c for c in manifest["cases"] if c["concept"]["id"] == "byd-bd11")
    index = {k: i for i, k in enumerate(manifest["assets"])}
    positive = [index[r["id"]] for r in case["support"]]
    rivals = {}
    for r in case["gallery"]:
        if r["control_id"] in case["concept"]["matched_control_ids"]:
            rivals.setdefault(r["group"], index[r["id"]])
    enrollment = [(list(targets), rival) for targets in combinations(positive, 4) for rival in rivals.values()]
    y = np.array([r["model"] == "BYD BD11" for r in sources])
    groups = np.array([r["group"] for r in sources])
    same = np.equal.outer(groups[y], groups[~y])
    images = [*collect(sources, manifest), *exterior(sources)]
    report = {"source": digest(ROOT / "bus_specificity.py"), "reserve": digest(ROOT / "bus_sources.json"),
              "order": ["full", "box", "gray_box", "exterior_with_box_removed"], "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        vectors = encode_images(model, processor, images).cpu().numpy()
        data = np.concatenate((vectors[:18].reshape(6, 3, -1).transpose(1, 0, 2), vectors[None, 18:]))
        with np.load(ROOT / f"{tag}_features.npz", allow_pickle=False) as cache:
            text = dict(zip(cache["prompts"], cache["text"]))
            embeddings = np.array([text[p] for p in PROMPTS])
            axes = unit(embeddings[::2] - embeddings[1::2])
            staged = cache["pooled"][:, 0]
        actual, props = test(staged, data, axes, enrollment, y, same)
        rotated = np.stack([test(staged, data, random, enrollment, y, same)[0]
                            for random in blank_controls(axes, np.random.default_rng(1404))])
        report["models"][tag] = {"real": actual.tolist(), "rotations_median": np.median(rotated, axis=0).tolist(),
                                 "rotations_p95": np.quantile(rotated, .95, axis=0).tolist(), "properties_tally": props}
        print(tag, actual.tolist(), np.quantile(rotated, .95, axis=0).tolist(), props[:5], flush=True)
    save_json(ROOT / "bus_specificity_results.json", report)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
