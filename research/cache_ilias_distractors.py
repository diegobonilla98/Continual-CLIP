import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps

from encoder_utils import CHECKPOINTS, embedding_space, encode_images, load_model_and_processor
from research.cache_ilias import DATASET, MANIFEST, REVISION
from research.cohort_review import canonical_json, digest, file_sha256


CACHE = Path(".artifacts/ilias_scale")
SAMPLE_MANIFEST = CACHE / "sample.json"
SHARDS = (0, 13, 29, 43)
CHUNK_SIZE = 5_000
PHOTOS_PER_SHARD = 25_000
BATCH_SIZE = 48
MODE = "collect"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


def load_state(core):
    if SAMPLE_MANIFEST.is_file():
        recorded = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
        if recorded["core_sha256"] != core or recorded["revision"] != REVISION or tuple(recorded["shards"]) != SHARDS:
            raise ValueError("The existing sample belongs to a different dataset or shard selection")
        return recorded
    return {"dataset": DATASET, "revision": REVISION, "core_sha256": core, "shards": SHARDS, "chunks": []}


def sample_name(shard):
    return f"mini_ilias_yfcc100m-{shard:06d}.tar"


def next_chunk(session, shard, offset, count, reserved, position):
    name = sample_name(shard)
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
    stem = f"mini-{shard:06d}-{position:06d}"
    target = CACHE / f"{stem}.tar"
    temporary = CACHE / f"{stem}.part"
    downloaded = []
    source_start = offset
    started = time.perf_counter()
    headers = {"Range": f"bytes={offset}-", "Accept-Encoding": "identity"}
    with session.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
        response.raise_for_status()
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError(f"Unexpected byte range for {name} at {offset}")
        with tarfile.open(fileobj=response.raw, mode="r|", bufsize=128 * 1024) as source, tarfile.open(temporary, "w") as output:
            for member in source:
                offset = source_start + member.offset_data + ((member.size + 511) // 512) * 512
                if not member.isfile() or not member.name.lower().endswith(IMAGE_SUFFIXES):
                    continue
                content = source.extractfile(member).read()
                fingerprint = hashlib.sha256(content).hexdigest()
                if fingerprint in reserved:
                    continue
                reserved.add(fingerprint)
                name_in_sample = Path(member.name).name
                output_member = tarfile.TarInfo(name_in_sample)
                output_member.size = len(content)
                output.addfile(output_member, io.BytesIO(content))
                downloaded.append({"name": name_in_sample, "sha256": fingerprint})
                if len(downloaded) == count:
                    break
    if len(downloaded) != count:
        raise ValueError(f"Shard {name} ended before reaching {count} new images")
    temporary.replace(target)
    return {"shard": shard, "sample": target.name, "sample_sha256": file_sha256(target), "source_stop": offset,
            "image_count": count, "seconds": time.perf_counter() - started, "items": downloaded}


def collect(core_bytes):
    state = load_state(hashlib.sha256(core_bytes).hexdigest())
    core = json.loads(core_bytes)
    reserved = {item["sha256"] for field in ("support", "gallery") for item in core[field]}
    reserved.update(item["sha256"] for chunk in state["chunks"] for item in chunk["items"])
    with requests.Session() as session:
        session.headers["User-Agent"] = "FrozenConceptSearchResearch/0.1 (pinned public ILIAS sample)"
        for position in range(0, PHOTOS_PER_SHARD, CHUNK_SIZE):
            for shard in SHARDS:
                prior = [record for record in state["chunks"] if record["shard"] == shard]
                current = sum(record["image_count"] for record in prior)
                if current > position:
                    continue
                if current != position:
                    raise ValueError(f"Incomplete chunk prefix for source shard {shard}")
                offset = prior[-1]["source_stop"] if prior else 0
                count = min(CHUNK_SIZE, PHOTOS_PER_SHARD - position)
                record = next_chunk(session, shard, offset, count, reserved, position)
                state["chunks"].append(record)
                pending = SAMPLE_MANIFEST.with_suffix(".part")
                pending.write_bytes(canonical_json(state))
                pending.replace(SAMPLE_MANIFEST)
                print(record["sample"], count, round(record["seconds"], 1), flush=True)


def feature_chunk_path(name, chunk):
    cache_key = digest([embedding_space(name), chunk["sample_sha256"]])
    return CACHE / f"{cache_key}.npy"


def extract_features(model, processor, chunk):
    source = CACHE / chunk["sample"]
    if file_sha256(source) != chunk["sample_sha256"]:
        raise ValueError(f"Pinned sample archive changed: {source.name}")
    embeddings = []
    pending = []
    with tarfile.open(source, "r|") as archive:
        for expected in chunk["items"]:
            member = archive.next()
            if member.name != expected["name"]:
                raise ValueError(f"Sample order changed in {source.name}")
            binary = archive.extractfile(member).read()
            if hashlib.sha256(binary).hexdigest() != expected["sha256"]:
                raise ValueError(f"Image bytes changed: {member.name}")
            with Image.open(io.BytesIO(binary)) as image:
                pending.append(ImageOps.exif_transpose(image).convert("RGB"))
            if len(pending) == BATCH_SIZE:
                embeddings.append(encode_images(model, processor, pending, batch_size=BATCH_SIZE).cpu().numpy())
                pending.clear()
        if archive.next() is not None:
            raise ValueError(f"Unexpected extra images in {source.name}")
    if pending:
        embeddings.append(encode_images(model, processor, pending, batch_size=BATCH_SIZE).cpu().numpy())
    return np.concatenate(embeddings)


def encode(core_bytes):
    state = load_state(hashlib.sha256(core_bytes).hexdigest())
    for name in CHECKPOINTS:
        missing = [chunk for chunk in state["chunks"] if not feature_chunk_path(name, chunk).exists()]
        if not missing:
            continue
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        for chunk in missing:
            started = time.perf_counter()
            features = extract_features(model, processor, chunk)
            path = feature_chunk_path(name, chunk)
            temporary = path.with_suffix(".part")
            with temporary.open("wb") as buffer:
                np.save(buffer, features, allow_pickle=False)
            temporary.replace(path)
            print(name, chunk["sample"], features.shape, round(time.perf_counter() - started, 1), flush=True)
        del model


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    core = MANIFEST.read_bytes()
    if MODE == "collect":
        collect(core)
    elif MODE == "encode":
        encode(core)
    else:
        raise ValueError("Choose collect or encode")


if __name__ == "__main__":
    main()
