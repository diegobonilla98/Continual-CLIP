import hashlib
import json

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score

from encoder_utils import CLIP, load_model_and_processor
from research.temporal_orbits.data import CACHE, ROOT, rgb_frames
from research.temporal_orbits.features import hidden
from research.temporal_orbits.readout import centroid, correct, unit


FAMILIES = {"lift": (28, 27), "tilt": (31, 30), "plug": (50, 49)}


def distances(path):
    start = path[:2].mean(axis=0)
    end = path[-2:].mean(axis=0)
    interior = np.quantile(np.linalg.norm(path[2:-2] - start, axis=-1), .75, axis=1)
    final = np.quantile(np.linalg.norm(end - start, axis=-1), .75)
    peak = max(interior.max(), 1e-8)
    return dict(closure=float((peak-final) / max(peak+final, 1e-8)), end=float(final), peak=float(peak))


def extract():
    model, processor, device = load_model_and_processor(CLIP)
    if device.type == "cuda":
        model.half()
    mean = torch.tensor(processor.image_processor.image_mean, device=device)[None, :, None, None]
    std = torch.tensor(processor.image_processor.image_std, device=device)[None, :, None, None]
    seen = {r["sha256"] for r in json.loads((ROOT / "manifest.json").read_bytes())}
    rows, fields = [], {}
    wanted = {c for pair in FAMILIES.values() for c in pair}
    for batch in pq.ParquetFile(CACHE / "ssv2.parquet").iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if r["label"] not in wanted:
                continue
            video = r["video"]
            key = hashlib.sha256(video["bytes"]).hexdigest()
            assert key not in seen
            seen.add(key)
            frames = rgb_frames(video["bytes"])
            early, pooled, last = hidden(model, frames, mean, std, include_last=True)
            small = np.stack([cv2.resize(f, (28, 28), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32) / 255.
            patches = small.reshape(16, 7, 4, 7, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(16, 49, 48)
            z = pooled.cpu().numpy()
            options = {"clip3": unit(early.cpu().numpy()), "clip12": unit(last.cpu().numpy()),
                       "pixels": patches, "pooled": z[:, None]}
            metrics = {k: distances(v) for k, v in options.items()}
            shuffled = np.r_[0, 1, np.random.default_rng(42).permutation(np.arange(2, 14)), 14, 15]
            assert distances(options["clip3"][shuffled]) == metrics["clip3"]
            rows.append(dict(sha256=key, source=video["path"], label=r["label"], measurements=metrics))
            fields[key] = (z.mean(axis=0), z[-2:].mean(axis=0) - z[:2].mean(axis=0))
    return sorted(rows, key=lambda x: x["sha256"]), fields


def experiment():
    rows, embeddings = extract()
    labels = np.array([r["label"] for r in rows])
    train = np.concatenate([np.flatnonzero(labels == c)[:3] for c in FAMILIES["lift"]])
    ytrain = np.where(labels[train] == 28, 1, -1)
    scores = {}
    teaching = {}
    for readout in rows[0]["measurements"]:
        for stat in ("closure", "end", "peak"):
            v = np.array([r["measurements"][readout][stat] for r in rows])
            pos, neg = [float(np.median(v[train][ytrain == s])) for s in (1, -1)]
            name = readout + "_" + stat
            scores[name] = np.sign(pos-neg) * (v - .5*(pos+neg))
            teaching[name] = [pos, neg]
    for i, method in enumerate(("pooled_centroid", "pooled_delta")):
        v = np.stack([embeddings[r["sha256"]][i] for r in rows])
        scores[method] = centroid(v[train], ytrain, v)
    summary = {}
    for family, pair in FAMILIES.items():
        test = np.flatnonzero(np.isin(labels, pair) & ~np.isin(np.arange(len(rows)), train))
        y = np.where(labels[test] == pair[0], 1, -1)
        summary[family] = {}
        for name, value in scores.items():
            right = correct(value[test], y)
            summary[family][name] = dict(accuracy=float(np.mean([right[y == s].mean() for s in (-1, 1)])),
                                         auc=float(roc_auc_score(y, value[test])))
    report = dict(train=[rows[i]["sha256"] for i in train], class_medians=teaching, results=summary,
                  rows=rows, scores={k: v.tolist() for k, v in scores.items()})
    (ROOT / "return_results.json").write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print({k: {m: v[m] for m in ("clip3_closure", "clip12_closure", "pixels_closure", "pooled_delta")} for k, v in summary.items()})


if __name__ == "__main__":
    with torch.inference_mode():
        experiment()
