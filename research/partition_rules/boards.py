import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
DATA = Path("D:/hf")
BLOCKS = 64
SEED = 316829
TRAIN = ("airplane", "bird", "deer", "frog", "ship")
BITS = np.array([[i >> 2, (i >> 1) & 1, i & 1] for i in range(8)])
TILES = ((0, 0), (112, 0), (0, 112), (112, 112))
LAYOUT = np.array([[0, 1, 2, 3], [0, 2, 1, 3]])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False)
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Different content already exists at {path}")
    if not path.exists():
        pending = path.with_suffix(".pending")
        pending.write_text(payload, encoding="utf-8")
        pending.replace(path)


def source_pools(rng):
    cub = DATA / "CUB_200_2011"
    split = dict(line.split() for line in (cub / "train_test_split.txt").read_text().splitlines())
    birds = {}
    for line in (cub / "images.txt").read_text().splitlines():
        index, name = line.split()
        if split[index] == "0":
            birds.setdefault(name.split("/")[0], []).append(cub / "images" / name)
    pools = {"birds": birds}
    for group, directory in (("support", "train"), ("objects", "test")):
        folders = sorted((DATA / directory).iterdir())
        pools[group] = {p.name: sorted(p.glob(f"cifar10-{directory}-*.png")) for p in folders
                        if p.is_dir() and ((p.name in TRAIN) == (group == "support"))}
    for pool in pools.values():
        for paths in pool.values():
            rng.shuffle(paths)
    return pools


def make_manifest():
    rng = np.random.default_rng(SEED)
    pools = source_pools(rng)
    used = set()

    def quartet(pool):
        names = rng.choice(sorted(pool), 2, replace=False).tolist()
        entries = []
        for name in names:
            while len(entries) < 2 * (names.index(name) + 1):
                path = pool[name].pop()
                checksum = digest(path)
                if checksum not in used:
                    used.add(checksum)
                    entries.append([path.relative_to(DATA).as_posix(), checksum])
        return {"sources": entries, "categories": names, "style_seed": int(rng.integers(2**31))}

    blocks = []
    for _ in range(BLOCKS):
        origin = int(rng.integers(8))
        teaching = rng.permutation([origin, origin ^ 1, origin ^ 2, origin ^ 4]).tolist()
        bound = {group: quartet(pools[group]) for group in ("objects", "birds")}
        blocks.append({"states": teaching, "support": [quartet(pools["support"]) for _ in teaching], **bound})
    return blocks


def material(record):
    images = []
    for name, checksum in record["sources"]:
        path = DATA / name
        if digest(path) != checksum:
            raise ValueError(f"Source digest changed for {name}")
        with Image.open(path) as source:
            images.append(ImageOps.fit(source.convert("RGB"), (96, 96), method=Image.Resampling.BICUBIC))
    rng = np.random.default_rng(record["style_seed"])
    colors = rng.integers(15, 241, (2, 3))
    while np.linalg.norm(colors[0] - colors[1]) < 70:
        colors[1] = rng.integers(15, 241, 3)
    patterns = rng.integers(0, 2, (2, 4, 4), dtype=np.uint8) * 255
    while np.array_equal(*patterns):
        patterns[1] = rng.integers(0, 2, (4, 4), dtype=np.uint8) * 255
    marks = [Image.fromarray(p).resize((8, 8), Image.Resampling.NEAREST).convert("RGB") for p in patterns]
    return images, [tuple(map(int, c)) for c in colors], marks


def render(parts, state):
    images, colors, marks = parts
    content, hue, pattern = BITS[state]
    board = Image.new("RGB", (224, 224))
    for slot, (x, y) in enumerate(TILES):
        board.paste(colors[LAYOUT[hue, slot] // 2], (x, y, x + 112, y + 112))
        board.paste(images[LAYOUT[content, slot]], (x + 8, y + 8))
        board.paste(marks[LAYOUT[pattern, slot] // 2], (x + 52, y))
    return board
