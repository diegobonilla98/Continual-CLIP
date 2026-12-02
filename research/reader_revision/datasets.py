import json
import os
import struct
from collections import Counter
from hashlib import file_digest
from math import prod
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image

from research.reader_diagnosis.food_study import write_json


ROOT = Path(__file__).resolve().parent
DATASETS = Path("E:/datasets")
INAT_METADATA = DATASETS / "inat_comp/train_mini.json"
INAT_IMAGES = DATASETS / "inat_comp/train_mini.tar/train_mini"
CURI = DATASETS / "CURI/CURI_50K"
MPI3D = DATASETS / "mpi3d/mpi3d_realistic.npz"
FEATURE_CACHE = Path("D:/hf/reader_revision")
MPI_FACTORS = (6, 6, 2, 3, 3, 40, 40)


def files_beneath(path):
    for folder, _, names in os.walk(path):
        relative = Path(folder).relative_to(path)
        for name in names:
            yield (relative / name).as_posix()


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inspect_inat():
    meta = json.loads(INAT_METADATA.read_bytes())
    images = {row["id"]: row for row in meta["images"]}
    labels = {row["id"]: row for row in meta["categories"]}
    annotations = {row["image_id"]: row["category_id"] for row in meta["annotations"]}
    assert len(images) == len(meta["images"]) == len(annotations) == len(meta["annotations"])
    assert set(images) == set(annotations) and set(annotations.values()) <= set(labels)
    tagged = Counter(annotations.values())
    actual = set(files_beneath(INAT_IMAGES))
    expected = {r["file_name"] for r in images.values()}
    assert len(expected) == len(images)
    good = sorted(actual & expected)
    samples = np.linspace(0, len(good)-1, min(len(good), 200), dtype=int)
    for position in samples:
        with Image.open(INAT_IMAGES / good[position]) as picture:
            picture.load()
    licenses = Counter(row["license"] for row in images.values())
    return dict(publisher=meta["info"], JSON_SHA256=sha256(INAT_METADATA), expected_images=len(expected),
                images_present=len(good), missing_images=len(expected-actual), extra_files=len(actual-expected),
                sample_decode_count=len(samples), categories=len(labels), annotated_images_per_species=dict(Counter(tagged.values())),
                taxonomy={key: len({r.get(key) for r in labels.values()})
                          for key in ("genus", "family", "order", "class", "phylum", "kingdom")},
                licenses=[dict(id=row["id"], name=row["name"], url=row["url"],
                               image_count=licenses[row["id"]]) for row in meta["licenses"]])


def inspect_curi():
    contents = {}
    for folder in ("images", "scenes"):
        contents[folder] = {Path(key).stem: key for key in files_beneath(CURI / folder)}
    images, scenes = (contents[key] for key in ("images", "scenes"))
    common = sorted(images.keys() & scenes.keys())
    samples = np.linspace(0, len(common)-1, min(len(common), 256), dtype=int)
    scene_splits, sample_sizes, sample_attributes = Counter(), Counter(), Counter()
    for index in samples:
        key = common[index]
        scene = json.loads((CURI / "scenes" / scenes[key]).read_bytes())
        assert Path(scene["image_filename"]).stem == key
        scene_splits[scene["split"]] += 1
        sample_sizes[len(scene["objects"])] += 1
        sample_attributes.update(field for obj in scene["objects"] for field in obj)
        with Image.open(CURI / "images" / images[key]) as picture:
            picture.load()
    return dict(paired=len(common), images_only=len(images.keys()-scenes.keys()),
                scenes_only=len(scenes.keys()-images.keys()),
                filename_partitions=dict(Counter(key.rsplit("_", 1)[0] for key in images)),
                sampled_scene_splits=dict(scene_splits), sampled_object_counts=dict(sample_sizes),
                sampled_object_fields=dict(sample_attributes), sample_decode_count=len(samples),
                companion_files=sorted(path.name for path in CURI.iterdir() if path.is_file()))


def mapped_mpi3d():
    with ZipFile(MPI3D) as archive:
        member = archive.getinfo("images.npy")
        assert member.compress_type == ZIP_STORED and not (member.flag_bits & 1)
        with archive.open(member) as stream:
            assert np.lib.format.read_magic(stream) == (1, 0)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            header_bytes = stream.tell()
    with MPI3D.open("rb") as stream:
        stream.seek(member.header_offset)
        local = stream.read(30)
        assert local[:4] == b"PK\x03\x04"
        size_name, size_extra = struct.unpack_from("<HH", local, 26)
    assert not fortran and dtype == np.uint8 and shape == (prod(MPI_FACTORS), 64, 64, 3)
    assert member.file_size == header_bytes + prod(shape)
    offset = member.header_offset + 30 + size_name + size_extra + header_bytes
    return np.memmap(MPI3D, mode="r", dtype=dtype, shape=shape, offset=offset), member


def inspect_mpi3d():
    pixels, member = mapped_mpi3d()
    example_positions = np.linspace(0, len(pixels)-1, 32, dtype=int)
    data = pixels[example_positions]
    assert data.shape == (32, 64, 64, 3) and np.all(data.std(axis=(1, 2, 3)) > 0)
    with ZipFile(MPI3D) as archive:
        assert archive.testzip() is None
    return dict(shape=list(pixels.shape), archive_bytes=MPI3D.stat().st_size, stored_member_bytes=member.file_size,
                crc32=f"{member.CRC:08x}", crc_verified=True, header_and_random_access_verified=True,
                filename=MPI3D.name)


if __name__ == "__main__":
    receipt = {"physical_inventory": sorted(p.name for p in DATASETS.iterdir()),
               "inat2021": inspect_inat(), "curi": inspect_curi(), "mpi3d": inspect_mpi3d()}
    write_json(ROOT / "dataset_inventory.json", receipt)
    print(json.dumps(receipt, indent=2))
