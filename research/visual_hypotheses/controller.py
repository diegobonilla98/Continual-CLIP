import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_images, encode_texts, load_model_and_processor
from research.emerging_concepts.score import outcomes
from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.compile import contextual, parse, parse_substitution
from research.visual_hypotheses.controller_sources import LOCAL
from research.visual_hypotheses.enroll import MODELS, PAIR_TASK, ROOT, generate, load, mosaic, read_photo
from research.visual_hypotheses.substitute import QUESTION
from research.visual_hypotheses.verify_visual import read_pair
from retrieval import unit


TEACH = ("matt", "kyu", "video3", "tim")
TEST = ("retail_front", "leo", "evan_front", "taurus", "retail_rear")
BOXES = {"matt": (62, 67, 166, 141), "kyu": (22, 18, 216, 156), "video3": (86, 39, 193, 128),
         "tim": (52, 4, 161, 156), "retail_front": (28, 43, 182, 149), "leo": (66, 65, 155, 134),
         "evan_front": (17, 40, 203, 148), "taurus": (14, 14, 206, 153), "retail_rear": (21, 33, 187, 151)}
MASKS = {"cue": (103, 111, 115, 123), "logo": (111, 53, 123, 65), "sham": (87, 121, 99, 133)}
ORACLE = {
    "front": ("a game controller with a separate small button below the right analog stick near the middle",
              "a game controller with blank plastic below and to the left of the right analog stick"),
    "rear": ("a rear view of a game controller with two inset grip buttons",
             "a rear view of a game controller with plain grips without buttons"),
}
BASELINES = ("a photo of a Nintendo Switch 2 Pro Controller",
             "a photo of a black game controller with pale collars on both thumbsticks, a small button below the right thumbstick, and white shoulder accents")


def views_for(key, photo):
    standardized = ImageOps.pad(photo, (660, 498), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    cropped = standardized.crop(tuple(3 * x for x in BOXES[key]))
    if key == "tim":
        cropped = cropped.rotate(90, expand=True)
    if key == "video3":
        photo = cropped
    result = {"full": photo, "object": cropped}
    if key == "retail_front":
        for variant, rect in MASKS.items():
            canvas = standardized.copy()
            bounds = tuple(3 * x for x in rect)
            fill = tuple(np.median(np.asarray(canvas.crop(bounds)), axis=(0, 1)).astype(int))
            ImageDraw.Draw(canvas).rectangle(bounds, fill=fill)
            result[variant] = canvas.crop(tuple(3 * x for x in BOXES[key]))
    return result


def label_splits():
    source = json.loads((LOCAL / "screened.json").read_bytes())
    picked = {r["id"]: dict(r) for r in source if r["id"] in (*TEACH, *TEST)}
    picked["leo"]["license"] = "CC BY 4.0"
    if len({r["sha256"] for r in picked.values()}) != len(TEACH) + len(TEST):
        raise ValueError("Missing or repeated source")
    for r in picked.values():
        if digest(Path(r["path"])) != r["sha256"]:
            raise ValueError(f"Source mismatch {r['id']}")
    return {"source": picked, "teach": TEACH, "test": TEST, "boxes": BOXES, "masks": MASKS,
            "protocol": digest(ROOT / "CONTROLLER.md")}


def generate_rules(views):
    rules = {}
    reader = {}
    for tag in MODELS:
        model, processor = load(tag)
        teaching = [views[key]["object"] for key in TEACH]
        output = ROOT / f"controller_{tag}_raw.json"
        if output.exists():
            records = json.loads(output.read_bytes())
        else:
            records = {k: generate(model, processor, mosaic(teaching, index), q)
                       for k, index, q in (("taught", 3, PAIR_TASK), ("permuted", 0, PAIR_TASK),
                                           ("substitute", 3, QUESTION), ("permuted_substitute", 0, QUESTION))}
            save_json(output, records)
        rules[tag] = {k: parse_substitution(val["text"]) if "substitute" in k else parse(val["text"])
                      for k, val in records.items()}
        if tag == "qwen":
            token_ids = torch.tensor([processor.tokenizer.encode(x, add_special_tokens=False)[0]
                                      for x in ("A", "B", "C")], device="cuda")
            for name, pair in ORACLE.items():
                reader[name] = {k: read_pair(model, processor, views[k]["object"], pair, token_ids)
                                for k in TEST}
                for variant in MASKS:
                    reader[name][variant] = read_pair(model, processor, views["retail_front"][variant], pair, token_ids)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return rules, reader


def score(rules, views, name):
    model, processor, _ = load_model_and_processor(name, local_files_only=True)
    phrases = sorted(set(BASELINES) | {contextual(word) for vec in list(ORACLE.values()) +
                     [p for bank in rules.values() for case in bank.values() for p in case] for word in vec})
    lexicon = dict(zip(phrases, encode_texts(model, processor, phrases).cpu().numpy()))
    result = {}
    for channel in ("full", "object"):
        photographs = [views[k][channel] for k in (*TEACH, *TEST)]
        if channel == "object":
            photographs += [views["retail_front"][key] for key in MASKS]
        vectors = encode_images(model, processor, photographs).cpu().numpy()
        training, gallery = vectors[:len(TEACH)], vectors[len(TEACH):]
        center = unit(training[:3].mean(axis=0))
        directions = {"centroid3": center, "signed_visual": unit(center - training[3]),
                      **{f"text_{i}": lexicon[q] for i, q in enumerate(BASELINES)}}
        for key, pp in ORACLE.items():
            directions[key] = lexicon[contextual(pp[0])] - lexicon[contextual(pp[1])]
        for tag, conditions in rules.items():
            for key, pairs in conditions.items():
                vectors = [lexicon[contextual(a)] - lexicon[contextual(b)] for a, b in pairs]
                directions[f"{tag}_{key}"] = np.mean(vectors, axis=0) if vectors else np.zeros(len(center))
        target = np.array([True, True, False, False])
        methods = {}
        columns = list(TEST) + (list(MASKS) if channel == "object" else [])
        for key, v in directions.items():
            values = gallery @ v
            gain, _ = outcomes(values[:4], target, np.zeros((2, 2), dtype=bool))
            row = {"front_pair_accuracy": gain, "image_scores": dict(zip(columns, values.astype(float).tolist()))}
            if channel == "object":
                row["mask_deltas"] = (values[-3:] - values[0]).astype(float).tolist()
            methods[key] = row
        result[channel] = methods
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    split = label_splits()
    manifest = ROOT / "controller_manifest.json"
    save_json(manifest, split)
    views = {k: views_for(k, read_photo((r["path"], r["sha256"]))) for k, r in split["source"].items()}
    start = time.perf_counter()
    inferred, oracle_visual = generate_rules(views)
    output = {"manifest": digest(manifest), "method": digest(ROOT / "controller.py"),
              "oracle_visual": oracle_visual, "generated": inferred,
              "models": {("clip" if c == CLIP else "siglip"): score(inferred, views, c) for c in CHECKPOINTS},
              "whole_run_seconds": time.perf_counter() - start}
    save_json(ROOT / "controller_results.json", output)
    print(inferred, oracle_visual, flush=True)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
