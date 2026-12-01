import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, embedding_space, encode_texts, load_model_and_processor
from research.assemble_prospective_study import WAVES
from research.emerging_concepts.vocabulary import PAIRS
from research.partition_rules.boards import digest, save_json


ROOT = Path(__file__).resolve().parent
VIEWS = ("rgb", "gray", "occluded", "corners")
PROMPTS = [f"a detail photograph showing {text}" for pair in PAIRS for text in pair]


def load_designs():
    assets = {}
    cases = []
    designs = {}
    for review, directory in WAVES:
        path = review.with_name("design.json")
        designs[path.as_posix()] = digest(path)
        design = json.loads(path.read_bytes())
        records = {r["id"]: r for r in design["gallery"]}
        for r in design["support"] + design["gallery"]:
            filename = directory / r["path"]
            if digest(filename) != r["sha256"]:
                raise ValueError(f"Media changed: {filename}")
            assets.setdefault(r["id"], (str(filename), r["sha256"]))
        for q in design["queries"]:
            key, = q["concepts"]
            concept = next(c for c in design["concepts"] if c["id"] == key)
            positives = [r for r in design["support"] if key in r["concepts"]]
            gallery = [records[k] for k in q["candidates"]]
            fields = ("id", "group", "original_sha256", "sha256", "concepts", "control_id")
            cases.append({"concept": concept, "wave": path.parent.name, "prompts": q["model_text"],
                          "support": [{k: r.get(k) for k in fields} for r in positives],
                          "gallery": [{k: r.get(k) for k in fields} for r in gallery]})
    return {"designs": designs, "cases": cases, "assets": dict(sorted(assets.items()))}


def views(image):
    photo = ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    center_removed = photo.copy()
    ImageDraw.Draw(center_removed).rectangle((51, 51, 172, 172), fill=(127, 127, 127))
    corners = Image.new("RGB", photo.size, (127, 127, 127))
    for y in (0, 168):
        for x in (0, 168):
            corners.paste(photo.crop((x, y, x + 56, y + 56)), (x, y))
    return photo, ImageOps.grayscale(photo).convert("RGB"), center_removed, corners


def features(model, proc, device, model_name, pictures):
    pixels = proc(images=pictures, return_tensors="pt").to(device)
    vision = model.get_image_features(**pixels)
    pooled = torch.nn.functional.normalize(vision.pooler_output.float(), dim=-1)
    patches = vision.last_hidden_state
    if model_name == CLIP:
        patches = model.visual_projection(model.vision_model.post_layernorm(patches[:, 1:]))
    side = int(patches.shape[1] ** .5)
    grid = patches.reshape(len(pictures), side, side, -1)
    spans = (slice(0, (side + 1) // 2), slice(side // 4, side - side // 4), slice(side // 2, side))
    means = [grid[:, ys, xs].mean(dim=(1, 2)) for ys in spans for xs in spans]
    regions = torch.nn.functional.normalize(torch.stack(means, dim=1).float(), dim=-1)
    return pooled.cpu().numpy(), regions.cpu().numpy()


def encode(manifest, model_name):
    model, proc, device = load_model_and_processor(model_name, local_files_only=True)
    all_prompts = list(dict.fromkeys([*PROMPTS, *(p for c in manifest["cases"] for p in c["prompts"].values())]))
    text = encode_texts(model, proc, all_prompts, batch_size=32).cpu().numpy()
    rows = list(manifest["assets"].values())
    base, local, pixels = [], [], []
    began = time.perf_counter()
    for begin in range(0, len(rows), 8):
        images = []
        for filename, checksum in rows[begin:begin + 8]:
            with Image.open(filename) as source:
                images.extend(views(ImageOps.exif_transpose(source).convert("RGB")))
        g, l = features(model, proc, device, model_name, images)
        base.append(g.reshape(-1, len(VIEWS), g.shape[-1]))
        local.append(l.reshape(-1, len(VIEWS), *l.shape[-2:]))
        rgb = np.stack([np.asarray(image.resize((8, 8), Image.Resampling.BOX)).flatten()
                        for image in images]).astype(np.float32)
        pixels.append(rgb.reshape(-1, len(VIEWS), rgb.shape[-1]) / 255.)
    tag = "clip" if model_name == CLIP else "siglip"
    output = ROOT / f"{tag}_features.npz"
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, pooled=np.concatenate(base), patches=np.concatenate(local),
                        rgb=np.concatenate(pixels), text=text, prompts=np.array(all_prompts))
    save_json(ROOT / f"{tag}_receipt.json", {"features": digest(output), "manifest": digest(ROOT / "manifest.json"),
              "encoder": embedding_space(model_name), "gpu": torch.cuda.get_device_name(device),
              "batch_total_seconds_including_io": time.perf_counter() - began,
              "boards": len(rows) * len(VIEWS), "source": digest(ROOT / "cache.py"),
              "vocabulary": digest(ROOT / "vocabulary.py"), "protocol": digest(ROOT / "PROTOCOL.md")})
    print(tag, len(rows), flush=True)


def main():
    manifest = load_designs()
    save_json(ROOT / "manifest.json", manifest)
    for name in CHECKPOINTS:
        encode(manifest, name)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
