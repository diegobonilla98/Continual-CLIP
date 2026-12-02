import io
import json
import os
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CLIP, SIGLIP, embedding_space, encode_images, load_model_and_processor
from research.final_study.features import handcrafted
from research.reader_diagnosis.teaching import ROOT


CACHE = Path(os.environ.get("READER_DIAGNOSIS_DATA", "D:/hf/reader_diagnosis"))
REVISION = "e06acf2a88084f04bce4d4a525165d68e0a36c38"
SHARDS = dict(zip((f"validation-{i:05d}-of-00003.parquet" for i in range(3)), (
    "2815a26a09dc7cb1e587a83065ecb5691a76ae72796f9f49b6e9bd1b471b5f11",
    "7ca90c6195f711b8884eff2c3035e18e7a18ba1fbb01f8ebdd8b0ee31c64bd8b",
    "eb53efb57324418771304663cff8b7bbdf149dfd69996a7d15b3a94a04e62999",
)))
SEED = 20261202
BANDS = (0, 13, 26, 39, 52, 63)
PER_CLASS = 120
QUERY_PER_CLASS = 24
DEVELOPMENT_BLOCKS = 10


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def open_image(content):
    with Image.open(io.BytesIO(content)) as file:
        return ImageOps.exif_transpose(file).convert("RGB")


def sources():
    for shard in SHARDS:
        table = pq.ParquetFile(CACHE / shard)
        metadata = json.loads(table.schema_arrow.metadata[b"huggingface"])
        names = metadata["info"]["features"]["label"]["names"]
        row = 0
        for batch in table.iter_batches(columns=["image", "label"], batch_size=128):
            for entry in batch.to_pylist():
                yield shard, row, names[entry["label"]], entry["image"]["bytes"]
                row += 1


def fingerprint(content):
    image = open_image(content)
    decoded = sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    thumbnail = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = cv2.dct(np.asarray(thumbnail, dtype=np.float32))[:8, :8].ravel()[1:]
    bits = low > np.median(low)
    perceptual = int(bits @ (1 << np.arange(63, dtype=np.int64)))
    return sha256(content).hexdigest(), decoded, perceptual


def duplicates(rows):
    parent = list(range(len(rows)))
    exact = {}
    buckets = defaultdict(list)

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, row in enumerate(rows):
        linked = set()
        for key in ("encoded", "decoded"):
            linked.add(exact.setdefault(row[key], i))
        value = row["phash"]
        for band, (lo, hi) in enumerate(zip(BANDS, BANDS[1:])):
            key = band, (value >> lo) & ((1 << (hi - lo)) - 1)
            pool = buckets[key]
            linked.update(j for j in pool if (value ^ rows[j]["phash"]).bit_count() <= 4)
            pool.append(i)
        for j in linked:
            a, b = root(i), root(j)
            parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)
    return groups


def select(rows, groups):
    rng = np.random.default_rng(SEED)
    available = defaultdict(list)
    labels = sorted({row["category"] for row in rows})
    for key, group in groups.items():
        present = {rows[i]["category"] for i in group}
        if len(present) == 1:
            available[present.pop()].append(key)
    shuffled = rng.permutation(labels).tolist()
    blocks = list(zip(shuffled[:-1:2], shuffled[1:-1:2]))
    selected = {}
    for block, pair in enumerate(blocks):
        for label in pair:
            choices = rng.permutation(sorted(available[label]))[:PER_CLASS]
            assert len(choices) == PER_CLASS
            for order, index in enumerate(choices):
                selected[int(index)] = dict(block=block, pool="query" if order < QUERY_PER_CLASS else "support")
    return selected, blocks, shuffled[-1]


def main():
    for shard, expected in SHARDS.items():
        assert digest(CACHE / shard) == expected
    print("Verified pinned Food-101 shards.", flush=True)
    rows = []
    for shard, row, category, content in sources():
        encoded, decoded, perceptual = fingerprint(content)
        rows.append(dict(shard=shard, row=row, category=category, encoded=encoded, decoded=decoded, phash=perceptual))
    counts = Counter(row["category"] for row in rows)
    assert len(counts) == 101 and set(counts.values()) == {250}
    groups = duplicates(rows)
    selected, blocks, unused = select(rows, groups)
    indices = sorted(selected)
    path = CACHE / "food_features.npz"
    dev_path = CACHE / "food_development_features.npz"
    row_positions = {index: position for position, index in enumerate(indices)}
    for key, group in groups.items():
        for index in group:
            rows[index]["group"] = key
        if key in selected:
            rows[key].update(selected[key], feature_row=row_positions[key])
    manifest_path = ROOT / "food_manifest.json"
    print("Audited", len(rows), "photos,", len(groups), "source groups,", len(indices), "selected.", flush=True)
    arrays = {"indices": np.array(indices)}
    for model_name, label in ((SIGLIP, "siglip"), (CLIP, "clip")):
        model, processor, device = load_model_and_processor(model_name, local_files_only=True)
        if device.type == "cuda":
            model.half()
        images, vectors, descriptors = [], [], []
        for i, (_, _, _, content) in enumerate(sources()):
            if i not in selected:
                continue
            image = open_image(content)
            image.thumbnail((256, 256), Image.Resampling.LANCZOS)
            images.append(image)
            if label == "siglip":
                descriptors.append(handcrafted(image))
            if len(images) == 48:
                vectors.append(encode_images(model, processor, images, batch_size=len(images)).cpu().numpy())
                images.clear()
                if len(vectors) % 40 == 0:
                    print(label, 48 * len(vectors), flush=True)
        if images:
            vectors.append(encode_images(model, processor, images, batch_size=len(images)).cpu().numpy())
        arrays[label] = np.concatenate(vectors)
        if descriptors:
            arrays["hand"] = np.stack(descriptors)
        assert len(arrays[label]) == len(indices)
        del model
    np.savez_compressed(path, **arrays)
    dev_mask = np.array([selected[i]["block"] < DEVELOPMENT_BLOCKS for i in indices], dtype=bool)
    np.savez_compressed(dev_path, **{key: value[dev_mask] for key, value in arrays.items()})
    manifest = dict(revision=REVISION, shards=SHARDS, seed=SEED, blocks=blocks, unused=unused,
                    development_blocks=DEVELOPMENT_BLOCKS, rows=rows, feature_sha256=digest(path),
                    development_feature_sha256=digest(dev_path),
                    encoders=[embedding_space(name) for name in (SIGLIP, CLIP)],
                    runtime=dict(platform=str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
                                 torch=torch.__version__, pillow=version("Pillow"), numpy=np.__version__,
                                 cv2=cv2.__version__, pyarrow=version("pyarrow")))
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False) + "\n",
                             encoding="utf-8", newline="\n")
    print("Feature and data manifest written", path, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
