import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoProcessor


OUTPUT = Path(__file__).resolve().parent
CUB = Path("D:/hf/CUB_200_2011")
HUB = Path("D:/hf/hub")
MODELS = {
    "clip": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", "c237dc49a33fc61debc9276459120b7eac67e7ef"),
    "siglip": ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"),
}
SEED = 20261130
BATCH = 16
BANK_NAMES = ["apple vision pro", "labubu doll", "rabbit r1", "steam deck", "tung tung tung sahur"]
CONTROLS = BANK_NAMES + ["a gray labubu doll", "gray labubu", "a collectible plush toy with pointed ears", "hot dog", "a bowl of soup", "without a steam deck", "steam decking for patios", "a rabbit r1 beside a steam deck", "a handheld gaming computer", "a VR headset", "labubu dollhouse"]


def fields(file):
    return dict(row.split(maxsplit=1) for row in (CUB / file).read_text().splitlines())


def sample():
    rng = np.random.default_rng(SEED)
    paths = fields("images.txt")
    split = fields("train_test_split.txt")
    labels = fields("image_class_labels.txt")
    names = fields("classes.txt")
    selected = rng.choice(np.arange(1, 201), size=48, replace=False)
    records = []
    for pos, cls in enumerate(selected):
        for train in (True, False):
            ids = [i for i in paths if labels[i] == str(cls) and split[i] == str(int(train))]
            for i in rng.choice(ids, size=16, replace=False):
                p = CUB / "images" / paths[i]
                records.append(dict(id=int(i), species=int(cls), name=names[str(cls)].split(".")[1].replace("_", " ").lower(),
                                    fold="dev" if pos < 12 else "test", train=train, path=paths[i],
                                    sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    assert len({r["sha256"] for r in records}) == len(records)
    return records


def scene(pair, seed):
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (224, 224), tuple(int(i) for i in rng.integers(200, 255, size=3)))
    draw = ImageDraw.Draw(img)
    centers = [56, 168]
    if rng.integers(2):
        centers.reverse()
    for shape, x, color in zip(["square", "circle"], centers, (["red", "blue"] if pair == 0 else ["blue", "red"])):
        x += rng.integers(-8, 9)
        y, rad = rng.integers(85, 139), rng.integers(25, 45)
        box = (x-rad, y-rad, x+rad, y+rad)
        if shape == "square":
            draw.rectangle(box, fill=color)
        else:
            draw.ellipse(box, fill=color)
    return img


def features(values, mode, model, processor, device, siglip):
    result = []
    with torch.inference_mode():
        for start in range(0, len(values), BATCH):
            batch = values[start:start+BATCH]
            if mode == "text":
                inputs = processor(text=batch, padding="max_length" if siglip else True, truncation=True, return_tensors="pt")
                output = model.get_text_features(**inputs.to(device))
            else:
                images = [Image.open(v).convert("RGB") if isinstance(v, Path) else v for v in batch]
                output = model.get_image_features(**processor(images=images, return_tensors="pt").to(device))
            pooled = output if isinstance(output, torch.Tensor) else output.pooler_output
            result.append(torch.nn.functional.normalize(pooled.float()).cpu().numpy())
    return np.concatenate(result)


def main():
    records = sample()
    names = list(dict.fromkeys(r["name"] for r in records))
    attrs = fields("attributes.txt")
    part_names = {"has_wing_color": "wings", "has_breast_color": "breast", "has_bill_color": "bill"}
    modifiers = {int(k): "with " + v.split("::")[1] + " " + part_names[v.split("::")[0]] for k, v in attrs.items() if v.split("::")[0] in part_names}
    row_by_id = {r["id"]: pos for pos, r in enumerate(records)}
    attr_col = {k: idx for idx, k in enumerate(modifiers)}
    annotations = np.full((len(records), len(modifiers)), -1, dtype=np.int8)
    with (CUB / "attributes/image_attribute_labels.txt").open() as handle:
        for line in handle:
            img_id, attr, present, certainty = map(int, line.split()[:4])
            if img_id in row_by_id and attr in attr_col and certainty >= 3:
                annotations[row_by_id[img_id], attr_col[attr]] = present
    texts = ["a photo of a " + n for n in names] + ["a photo of a bird " + a for a in modifiers.values()]
    bindings = ["a red square and a blue circle", "a blue square and a red circle"]
    extras = ["a photo of a bird"] + bindings + CONTROLS
    metadata = dict(seed=SEED, records=records, names=names, modifiers=modifiers, control_queries=CONTROLS, bindings=bindings, model_revisions=MODELS)
    (OUTPUT / "cub_manifest.json").write_text(json.dumps(metadata, indent=1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = [CUB / "images" / r["path"] for r in records]
    shapes = [scene(label, seed) for seed in range(32) for label in (0, 1)]
    for tag, (name, rev, weight_rev) in MODELS.items():
        cache = HUB / ("models--" + name.replace("/", "--")) / "snapshots"
        processor = AutoProcessor.from_pretrained(cache / rev)
        config = transformers.AutoConfig.from_pretrained(cache / rev)
        model = AutoModel.from_pretrained(cache / weight_rev, config=config).to(device).eval()
        start = time.perf_counter()
        im = features(paths, "images", model, processor, device, tag == "siglip")
        elapsed = time.perf_counter() - start
        embedded = features(texts+extras, "text", model, processor, device, tag == "siglip")
        scenes = features(shapes, "image", model, processor, device, tag == "siglip")
        np.savez_compressed(OUTPUT / f"features_{tag}.npz", images=im, attributes=annotations, species_text=embedded[:len(names)],
                            attr_text=embedded[len(names):len(texts)], generic=embedded[len(texts)], binding_text=embedded[len(texts)+1:len(texts)+3],
                            control_text=embedded[len(texts)+3:], scenes=scenes, image_seconds=elapsed,
                            torch=str(torch.__version__), transformers=transformers.__version__, device=torch.cuda.get_device_name() if device=="cuda" else device)
        print(tag, im.shape, elapsed, flush=True)
        del model


if __name__ == "__main__":
    main()
