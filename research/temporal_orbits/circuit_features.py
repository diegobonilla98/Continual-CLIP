import hashlib
import json

import cv2
import numpy as np
import torch

from encoder_utils import CLIP, load_model_and_processor
from research.temporal_orbits.circuit_data import RACING
from research.temporal_orbits.data import ROOT
from research.temporal_orbits.features import hidden


STEP = 250.
OFFSETS = np.arange(-4, 5)


def charts(coords):
    distance = np.r_[0., np.linalg.norm(np.diff(coords, axis=0), axis=1).cumsum()]
    keep = np.r_[True, np.diff(distance) > 0]
    distance, coords = distance[keep], coords[keep]
    stations = np.arange(4 * STEP, distance[-1] - 4 * STEP, STEP)
    samples = stations[:, None] + STEP * OFFSETS
    xy = np.stack([np.interp(samples, distance, a) for a in coords.T], axis=-1)
    xy -= xy[:, 4:5]
    tangent = xy[:, 5] - xy[:, 3]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-10)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    return np.stack([(xy * axis[:, None]).sum(axis=-1) for axis in (tangent, normal)], axis=-1) / (4 * STEP)


def render(coords):
    frame = np.full((96, 96, 3), 255, np.uint8)
    vertices = np.rint(coords * 42 + 47.5).astype(np.int32)
    cv2.polylines(frame, [vertices], False, (0, 0, 0), 3, cv2.LINE_AA)
    return frame


def featurize():
    manifest = json.loads((ROOT / "circuit_manifest.json").read_bytes())
    clips = manifest["clips"]
    entries = {}
    for c in clips:
        coords = np.load(RACING / (c["key"] + ".npy"), allow_pickle=False)
        assert hashlib.sha256(coords.tobytes()).hexdigest() == c["digest"]
        entries[c["key"]] = charts(coords)
        if not c["training"]:
            entries[c["key"] + "_atom"] = charts(np.load(RACING / (c["key"] + "_atom.npy")))
    encode_entries(entries)


def encode_entries(entries):
    straight = np.stack([OFFSETS / 4., np.zeros(9)], axis=1)
    model, processor, device = load_model_and_processor(CLIP)
    if device.type == "cuda":
        model.half()
    mean = torch.tensor(processor.image_processor.image_mean, device=device)[None, :, None, None]
    std = torch.tensor(processor.image_processor.image_std, device=device)[None, :, None, None]
    _, ref = hidden(model, render(straight)[None], mean, std)
    random = np.random.default_rng(20261201).normal(size=(512, 8)).astype(np.float32)
    raw_projection = np.random.default_rng(20261201).normal(size=(18, 8)).astype(np.float32)
    for i, (key, windows) in enumerate(entries.items()):
        vectors = []
        for j in range(0, len(windows), 32):
            batch = np.stack([render(w) for w in windows[j:j+32]])
            _, pooled = hidden(model, batch, mean, std)
            vectors.extend((pooled - ref).cpu().numpy() @ random)
        raw = (windows - straight).reshape(len(windows), -1) @ raw_projection
        output = {}
        for name, vec in (("clip", np.asarray(vectors)), ("raw", raw)):
            scaled = vec / (.25 + np.linalg.norm(vec, axis=1, keepdims=True))
            output[name] = np.column_stack((np.ones(len(scaled)), scaled)).astype(np.float64) / 100
        np.savez(RACING / (key + "_tokens.npz"), **output)
        if i % 30 == 0:
            print(i, "of", len(entries), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        featurize()
