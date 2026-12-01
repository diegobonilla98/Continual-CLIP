import hashlib
import io
import json
import os
import tarfile
from pathlib import Path, PurePosixPath

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
import requests


ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("TEMPORAL_CONCEPT_DATA", "D:/hf/temporal_concepts"))
SOURCES = {
    "dvs_train.tar.gz": ("https://ndownloader.figshare.com/files/38022171", "md5", "3a8f0d4120a166bac7591f77409cb105"),
    "dvs_test.tar.gz": ("https://ndownloader.figshare.com/files/38020584", "md5", "56070e45dadaa85fff82e0fbfbc06de5"),
    "ssv2.parquet": ("https://huggingface.co/datasets/mteb/SomethingSomethingV2/resolve/13bbc49a06df3ffe41f3823cf429e2d8d685689f/data/test-00000-of-00001.parquet", "sha256", "b03f7e334bfd535e5432a5612856a210764784f39f6ad07bad6797b56e1d6e7b"),
}
PAIRS = {"push": (93, 94), "pull": (86, 87), "pan": (167, 166), "vertical": (45, 43),
         "opening": (46, 5), "unfolding": (172, 14), "uncovering": (171, 6)}


def acquire():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (url, algorithm, expected) in SOURCES.items():
        dest = CACHE / name
        candidate = dest if dest.exists() else dest.with_suffix(".partial")
        if candidate != dest:
            with requests.get(url, stream=True, timeout=(15, 120)) as reply, candidate.open("wb") as handle:
                reply.raise_for_status()
                for block in reply.iter_content(2**20):
                    handle.write(block)
        with candidate.open("rb") as handle:
            if hashlib.file_digest(handle, algorithm).hexdigest() != expected:
                raise ValueError(f"Unexpected {algorithm} for {candidate}")
        if candidate != dest:
            candidate.replace(dest)


def event_frames(content):
    events = np.load(io.BytesIO(content), allow_pickle=False)
    times = events[:, 3]
    assert np.all(np.diff(times) >= 0)
    edges = np.searchsorted(times, np.linspace(times[0], np.nextafter(times[-1], np.inf), 49))
    pixels = events[:, 1].astype(int) * 128 + events[:, 0].astype(int)
    counts = np.stack([np.bincount(pixels[a:b], minlength=128**2).reshape(128, 128)
                       for a, b in zip(edges, edges[1:])])
    compressed = np.log1p(counts)
    scale = np.quantile(compressed[compressed > 0], 0.99)
    return np.repeat(np.uint8(255 * np.minimum(compressed / scale, 1))[..., None], 3, axis=-1)


def rgb_frames(data):
    with av.open(io.BytesIO(data)) as container:
        frames = [cv2.resize(f.to_ndarray(format="rgb24"), (128, 128), interpolation=cv2.INTER_AREA)
                  for f in container.decode(video=0)]
    indices = np.rint(np.linspace(0, len(frames) - 1, 16)).astype(int)
    return np.stack([frames[i] for i in indices])


def prepare():
    acquire()
    frame_dir = CACHE / "frames"
    frame_dir.mkdir(exist_ok=True)
    rows = []
    for split in ("train", "test"):
        with tarfile.open(CACHE / f"dvs_{split}.tar.gz", "r|gz") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if path.suffix != ".npy":
                    continue
                person, light = path.parent.name.split("_", 1)
                user = int(person[4:])
                label = int(path.stem)
                if label not in (3, 4, 5, 6) or (split == "train" and user > 4):
                    continue
                data = archive.extractfile(member).read()
                key = hashlib.sha256(data).hexdigest()
                np.save(frame_dir / key, event_frames(data), allow_pickle=False)
                rows.append(dict(domain="dvs", split=split, user=user, light=light, label=label,
                                 sha256=key, source=member.name))
    reader = pq.ParquetFile(CACHE / "ssv2.parquet")
    labels = {item for pair in PAIRS.values() for item in pair}
    for batch in reader.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if row["label"] not in labels:
                continue
            data = row["video"]["bytes"]
            key = hashlib.sha256(data).hexdigest()
            np.save(frame_dir / key, rgb_frames(data), allow_pickle=False)
            rows.append(dict(domain="rgb", label=row["label"], source=row["video"]["path"], sha256=key))
    assert len({r["sha256"] for r in rows}) == len(rows)
    assert {r["user"] for r in rows if r.get("split") == "train"} == {1, 2, 3, 4}
    rows.sort(key=lambda r: r["sha256"])
    (ROOT / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(len(rows), "recordings", flush=True)


if __name__ == "__main__":
    prepare()
