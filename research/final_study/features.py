import hashlib
import io
import json
import os
import pickle
import tarfile
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import CLIPVisionModelWithProjection

from encoder_utils import CLIP, SIGLIP, embedding_space, encode_images, load_model_and_processor


ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("FINAL_CONCEPT_DATA", "D:/hf/final_concept_study"))
ARCHIVES = {"cifar100": "cifar100_official.tar.gz", "dtd": "dtd.tar.gz"}
MD5 = {"cifar100": "eb9058c3a382ffc7106e4002c42a8d85", "dtd": "fff73e5086ae6bdbea199a49dfb8a4c1"}
RANDOM_SEED = 701


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def decode(dataset, archive):
    if dataset == "cifar100":
        with tarfile.open(archive, "r:gz") as records:
            table = pickle.load(records.extractfile("cifar-100-python/test"), encoding="bytes")
        images = table[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        digests = defaultdict(list)
        for i, row in enumerate(table[b"data"]):
            digests[hashlib.sha256(row.tobytes()).hexdigest()].append(i)
        duplicates = [indices for indices in digests.values() if len(indices) > 1]
        return [Image.fromarray(row) for row in images], np.column_stack(
            (table[b"coarse_labels"], table[b"fine_labels"])), {}, duplicates
    with tarfile.open(archive, "r:gz") as records:
        splits = [records.extractfile(f"dtd/labels/{split}1.txt").read().decode().splitlines()
                  for split in ("train", "test")]
        needed = {f"dtd/images/{name}": (kind, name) for kind, split in enumerate(splits) for name in split}
        labels = {c: i for i, c in enumerate(sorted({n.split("/")[0] for s in splits for n in s}))}
        images, rows, ids = [], [], []
        for member in records:
            if member.name not in needed:
                continue
            kind, name = needed[member.name]
            binary = records.extractfile(member).read()
            with Image.open(io.BytesIO(binary)) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
                image.thumbnail((256, 256))
                images.append(image)
            rows.append((labels[name.split("/")[0]], kind))
            ids.append((PurePosixPath(name).as_posix(), hashlib.sha256(binary).hexdigest()))
    assert len(images) == 3760
    return images, np.asarray(rows), dict(zip(labels.values(), labels)), ids


def handcrafted(image):
    small = cv2.resize(np.asarray(image), (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    color = np.sqrt(cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).ravel())
    reduced = cv2.resize(small, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    low = np.stack([cv2.dct(c)[:5, :5].flatten() for c in reduced.transpose(2, 0, 1)])
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9).compute(gray).ravel()
    padded = np.pad(gray, 1, mode="reflect")
    lbp = np.zeros_like(gray)
    offsets = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    for bit, (i, j) in enumerate(offsets):
        lbp |= (padded[i:i+64, j:j+64] >= gray).astype("uint8") << bit
    texture = np.sqrt(np.bincount(lbp.ravel(), minlength=256))
    return unit(np.concatenate([unit(v) for v in (color, low.ravel(), hog, texture)])).astype(np.float32)


@torch.inference_mode()
def encode_dataset(name, images):
    out = {"hand": np.stack([handcrafted(image) for image in images])}
    for model_name, label in ((CLIP, "clip"), (SIGLIP, "siglip")):
        model, processor, device = load_model_and_processor(model_name)
        start = time.perf_counter()
        if device.type == "cuda":
            model.half()
        out[label] = encode_images(model, processor, images, batch_size=48).cpu().numpy()
        print(name, label, len(images), round(time.perf_counter()-start, 1), flush=True)
        if label == "clip":
            torch.manual_seed(RANDOM_SEED)
            random = CLIPVisionModelWithProjection(model.config.vision_config).requires_grad_(False).eval().to(device)
            if device.type == "cuda":
                random.half()
            vectors = []
            for i in range(0, len(images), 48):
                batch = processor(images=images[i:i+48], return_tensors="pt").to(device)
                vectors.append(torch.nn.functional.normalize(random(**batch).image_embeds.float(), dim=-1).cpu().numpy())
            out["random"] = np.concatenate(vectors)
            del random
        del model
    return out


def main():
    cv2.setNumThreads(1)
    receipt = {}
    for dataset, file in ARCHIVES.items():
        archive = CACHE / file
        with archive.open("rb") as handle:
            md5 = hashlib.file_digest(handle, "md5").hexdigest()
        if md5 != MD5[dataset]:
            raise ValueError(f"{dataset} archive MD5 differs from the pinned source: {md5}")
        decoded = decode(dataset, archive)
        images, labels = decoded[:2]
        ids = decoded[3]
        start = time.perf_counter()
        features = encode_dataset(dataset, images)
        for tag, values in features.items():
            assert np.isfinite(values).all() and len(values) == len(labels) and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4), tag
        path = CACHE / f"{dataset}.npz"
        np.savez_compressed(path, labels=labels, **features)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        receipt[dataset] = dict(archive_md5=md5, rows=len(labels), file_sha256=digest,
                                seconds=time.perf_counter()-start, **{("dtd_identifiers" if dataset == "dtd" else "exact_pixel_duplicates"): ids})
        (ROOT / "encoding.json").write_text(json.dumps(dict(datasets=receipt, random_seed=RANDOM_SEED,
            checkpoints=[embedding_space(CLIP), embedding_space(SIGLIP)], torch=str(torch.__version__),
            opencv=cv2.__version__), indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
