import io
import json
import os
import tarfile
import time
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.io import loadmat
from transformers import AutoImageProcessor, AutoModel

from encoder_utils import CLIP, SIGLIP, encode_images, load_model_and_processor
from research.final_study.features import handcrafted


ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("CONFIRMATION_DATA", "D:/hf/confirmatory_concepts"))
DINO = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SOURCES = {"flowers.tgz": "52808999861908f626f3c1f4e79d11fa",
           "flowers_labels.mat": "e0620be6f572b9609742df49c70aed4d"}


def photos():
    labels = loadmat(CACHE / "flowers_labels.mat", squeeze_me=True)["labels"]
    rows, seen = {}, set()
    with tarfile.open(CACHE / "flowers.tgz", "r:gz") as archive:
        for m in archive:
            if not m.isfile():
                continue
            stem = PurePosixPath(m.name).stem
            i = int(stem.rsplit("_", 1)[1])
            content = archive.extractfile(m).read()
            parents = sha256(content).hexdigest()
            with Image.open(io.BytesIO(content)) as file:
                image = ImageOps.exif_transpose(file).convert("RGB")
                digest = sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                image.thumbnail((256, 256), Image.Resampling.LANCZOS)
            if parents in seen or digest in seen:
                continue
            seen.update((parents, digest))
            rows[i] = (image, dict(id=i, category=int(labels[i-1]), encoded=parents, decoded=digest))
    return list(zip(*(rows[i] for i in sorted(rows))))


def digest(path, method="sha256"):
    with path.open("rb") as stream:
        return file_digest(stream, method).hexdigest()


@torch.inference_mode()
def encode(images):
    vectors = {"hand": np.stack([handcrafted(image) for image in images])}
    for model_name, label in ((CLIP, "clip"), (SIGLIP, "siglip")):
        start = time.perf_counter()
        model, processor, device = load_model_and_processor(model_name)
        if device.type == "cuda":
            model.half()
        vectors[label] = encode_images(model, processor, images, batch_size=48).cpu().numpy()
        print(label, len(images), round(time.perf_counter()-start, 2), flush=True)
        del model
    start = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(DINO, revision=REVISION)
    model = AutoModel.from_pretrained(DINO, revision=REVISION, use_safetensors=True).requires_grad_(False).eval().to(device)
    if device.type == "cuda":
        model.half()
    features = []
    for i in range(0, len(images), 48):
        batch = processor(images=images[i:i+48], return_tensors="pt").to(device, dtype=model.dtype)
        pooled = model(**batch).last_hidden_state[:, 0].float()
        features.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
    vectors["dino"] = np.concatenate(features)
    print("dino", len(images), round(time.perf_counter()-start, 2), flush=True)
    return vectors


def main():
    for name, md5 in SOURCES.items():
        assert digest(CACHE / name, "md5") == md5
    images, source = photos()
    vectors = encode(list(images))
    path = CACHE / "flowers_features.npz"
    np.savez_compressed(path, categories=[r["category"] for r in source], **vectors)
    receipt = dict(sources={name: digest(CACHE / name) for name in SOURCES}, dino_revision=REVISION,
                   descriptors=digest(path), rows=source)
    (ROOT / "flower_manifest.json").write_text(json.dumps(receipt, separators=(",", ":"))+"\n",
                                               encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
