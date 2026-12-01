import hashlib
import json
import time

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, embedding_space, encode_images, load_model_and_processor
from research.partition_rules.boards import ROOT, TILES, digest, make_manifest, material, render, save_json
from research.partition_rules.provenance import verify


BATCH = 16


def orientations(vectors):
    a, b, c, d = vectors.transpose(1, 0, 2)
    return ((a * c + b * d) - (a * b + c * d)).sum(axis=-1)


def cosine_orientations(vectors):
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return orientations(vectors / np.maximum(norm, 1.e-10))


def board_features(model, processor, device, boards, name):
    pixels = processor(images=boards, return_tensors="pt").to(device)
    vision = model.get_image_features(**pixels)
    pooled = torch.nn.functional.normalize(vision.pooler_output.float(), dim=-1)
    tokens = vision.last_hidden_state
    if name == CLIP:
        tokens = model.visual_projection(model.vision_model.post_layernorm(tokens[:, 1:]))
    side = int(tokens.shape[1] ** .5)
    grid = tokens.reshape(len(boards), side, side, -1)
    half = side // 2
    slices = (slice(0, half), slice(side - half, side))
    features = []
    for ys in slices:
        for xs in slices:
            cell = grid[:, ys, xs].flatten(1, 2)
            vector = cell.mean(dim=1) if name == CLIP else model.vision_model.head(cell)
            features.append(vector.float().cpu().numpy())
    return pooled.cpu().numpy(), cosine_orientations(np.stack(features, axis=1))


def crops(board, box):
    a, b, c, d = box
    return [board.crop((x + a, y + b, x + c, y + d)) for x, y in TILES]


def rgb_cells(cells, size):
    return np.array([np.asarray(cell.resize(size, Image.Resampling.BOX)).flatten()
                     for cell in cells], dtype=np.float32)


def encode_batch(model, processor, device, name, boards, timers):
    began = time.perf_counter()
    pool, patches = board_features(model, processor, device, boards, name)
    timers["board_seconds"] += time.perf_counter() - began
    interiors = [crops(board, (8, 8, 104, 104)) for board in boards]
    keys = [[hashlib.sha256(cell.tobytes()).digest() for cell in cells] for cells in interiors]
    distinct = {key: cell for row, cells in zip(keys, interiors) for key, cell in zip(row, cells)}
    began = time.perf_counter()
    vectors = encode_images(model, processor, list(distinct.values()), batch_size=BATCH).cpu().numpy()
    timers["interior_seconds"] += time.perf_counter() - began
    timers["encoded_interiors"] += len(vectors)
    cache = dict(zip(distinct, vectors))
    interior = cosine_orientations(np.array([[cache[key] for key in row] for row in keys]))
    pixel = cosine_orientations(np.array([rgb_cells(cells, (8, 8)) for cells in interiors]))
    tags = []
    for box, size in (((0, 0, 8, 8), (1, 1)), ((52, 0, 60, 8), (4, 4))):
        tags.append(orientations(np.array([rgb_cells(crops(board, box), size) for board in boards])))
    return {"pooled": pool, "patch": patches, "crop": interior, "rgb": pixel,
            "hue": tags[0], "pattern": tags[1]}


def run(name, blocks):
    model, processor, device = load_model_and_processor(name, local_files_only=True)
    if device.type != "cuda":
        raise ValueError("This timing protocol uses CUDA")
    timers = {"board_seconds": 0., "interior_seconds": 0., "encoded_interiors": 0}
    rows = []
    for block in blocks:
        boards = [render(material(record), state) for record, state in zip(block["support"], block["states"])]
        for domain in ("objects", "birds"):
            parts = material(block[domain])
            boards.extend(render(parts, state) for state in range(8))
        rows.append(encode_batch(model, processor, device, name, boards, timers))
    tag = "clip" if name == CLIP else "siglip"
    path = ROOT / f"features_{tag}.npz"
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    np.savez_compressed(path, **arrays)
    receipt = {"space": embedding_space(name), "gpu": torch.cuda.get_device_name(device),
               "timings": timers, "boards": len(blocks) * 20, "arrays": digest(path),
               "manifest": digest(ROOT / "manifest.json"), "protocol": digest(ROOT / "protocol.md"),
               "source": {f: digest(ROOT / f) for f in ("encode.py", "boards.py")}}
    (ROOT / f"encoding_{tag}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(tag, timers, flush=True)


def main():
    path = ROOT / "manifest.json"
    if not path.exists():
        save_json(path, make_manifest())
    blocks = json.loads(path.read_text(encoding="utf-8"))
    verify(blocks)
    for name in CHECKPOINTS:
        run(name, blocks)


if __name__ == "__main__":
    with threadpool_limits(limits=1), torch.inference_mode():
        main()
