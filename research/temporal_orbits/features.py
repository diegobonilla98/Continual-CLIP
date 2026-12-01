import hashlib
import json
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from encoder_utils import CLIP, embedding_space, load_model_and_processor
from research.temporal_orbits.data import CACHE, ROOT


def spatial_path(weights):
    width = weights.shape[-1]
    axis = np.linspace(-1, 1, width)
    x, y = np.meshgrid(axis, axis)
    basis = [x, y, x * y, x * x, y * y]
    for v in (-0.65, 0., 0.65):
        for u in (-0.65, 0., 0.65):
            basis.append(np.exp(-((x - u)**2 + (y - v)**2) / 0.4))
    mass = weights.reshape(len(weights), -1)
    return ((mass @ np.asarray(basis).reshape(len(basis), -1).T) /
            np.maximum(mass.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def hidden(model, frames, mean, std, include_last=False):
    tensor = torch.from_numpy(np.ascontiguousarray(frames)).to(mean.device)
    tensor = tensor.permute(0, 3, 1, 2).float().div_(255)
    tensor = F.interpolate(tensor, (224, 224), mode="bicubic", align_corners=False, antialias=True).clamp_(0, 1)
    result = model.vision_model(pixel_values=((tensor - mean) / std).to(model.dtype), output_hidden_states=True)
    early = result.hidden_states[3][:, 1:].float()
    pooled = F.normalize(model.visual_projection(result.pooler_output).float())
    if include_last:
        return early, pooled, result.last_hidden_state[:, 1:].float()
    return early, pooled


def extract():
    rows = json.loads((ROOT / "manifest.json").read_bytes())
    model, processor, device = load_model_and_processor(CLIP, local_files_only=False)
    if device.type == "cuda":
        model.half()
    mean = torch.tensor(processor.image_processor.image_mean, device=device)[None, :, None, None]
    std = torch.tensor(processor.image_processor.image_std, device=device)[None, :, None, None]
    neutral, _ = hidden(model, np.zeros((1, 128, 128, 3), np.uint8), mean, std)
    out = CACHE / "features"
    out.mkdir(exist_ok=True)
    start = time.perf_counter()
    for i, row in enumerate(rows):
        frames = np.load(CACHE / "frames" / (row["sha256"] + ".npy"), allow_pickle=False)
        pooled, active, raw = [], [], []
        for view in (frames, frames[:, :, ::-1]):
            blocks = [hidden(model, view[j:j + 24], mean, std) for j in range(0, len(view), 24)]
            tokens = torch.cat([block[0] for block in blocks])
            pooled.append(torch.cat([block[1] for block in blocks]).cpu().numpy())
            event = row["domain"] == "dvs"
            reference = neutral if event else tokens.median(dim=0).values
            change = (tokens - reference).norm(dim=-1).reshape(len(view), 7, 7).cpu().numpy()
            active.append(spatial_path(change))
            rgb = view.astype(np.float32) / 255.
            background = 0. if event else np.median(rgb, axis=0)
            rms = np.linalg.norm(rgb - background, axis=-1)
            raw.append(spatial_path(np.stack([cv2.resize(f, (7, 7), interpolation=cv2.INTER_AREA) for f in rms])))
        np.savez_compressed(out / (row["sha256"] + ".npz"), pooled=pooled, clip=active, pixel=raw)
        if i % 100 == 0:
            print(i, "of", len(rows), flush=True)
    receipt = dict(model=embedding_space(CLIP), device=str(device), dtype=str(model.dtype),
                   torch=str(torch.__version__), opencv=cv2.__version__, numpy=np.__version__,
                   manifest=hashlib.sha256((ROOT / "manifest.json").read_bytes()).hexdigest(),
                   recordings=len(rows), seconds=time.perf_counter() - start)
    (ROOT / "encoding.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    with torch.inference_mode():
        extract()
