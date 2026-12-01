import hashlib
import json
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoModel

from encoder_utils import CHECKPOINTS, CLIP, encode_images, load_model_and_processor
from research.partition_rules.boards import ROOT, digest, material, render, save_json
from research.partition_rules.encode import board_features, cosine_orientations, crops
from research.partition_rules.evaluate import analyze


SEEDS = (71, 72, 73)


def boards_for(block):
    boards = [render(material(rec), state) for rec, state in zip(block["support"], block["states"])]
    for domain in ("objects", "birds"):
        parts = material(block[domain])
        boards.extend(render(parts, state) for state in range(8))
    return boards


def random_cells(model, processor, blocks):
    rows = []
    for block in blocks:
        boards = boards_for(block)
        cells = [crops(b, (8, 8, 104, 104)) for b in boards]
        keys = [[hashlib.sha256(c.tobytes()).digest() for c in group] for group in cells]
        unique = {key: cell for row, group in zip(keys, cells) for key, cell in zip(row, group)}
        vectors = encode_images(model, processor, list(unique.values()), batch_size=16).cpu().numpy()
        stored = dict(zip(unique, vectors))
        rows.append(cosine_orientations(np.array([[stored[key] for key in row] for row in keys])))
    return np.stack(rows)


def paired_latency(model, processor, device, name, boards):
    rng = np.random.default_rng(59180)
    sample = boards[:16]
    trials = {"pooled": [], "patch": [], "four_interiors": []}
    for i in range(35):
        for key in rng.permutation(list(trials)):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            if key == "pooled":
                encode_images(model, processor, sample, batch_size=16).cpu().numpy()
            elif key == "patch":
                board_features(model, processor, device, sample, name)
            else:
                interiors = [c for b in sample for c in crops(b, (8, 8, 104, 104))]
                vec = encode_images(model, processor, interiors, batch_size=16).cpu().numpy()
                cosine_orientations(vec.reshape(len(sample), 4, -1))
            torch.cuda.synchronize()
            if i >= 5:
                trials[key].append(1000 * (time.perf_counter() - tick) / len(sample))
    return {key: {"ms_per_board_batch16_p50_p95": np.quantile(v, [.5, .95]).tolist(),
                  "paired_incremental_p50_p95": np.quantile(np.array(v) - trials["pooled"], [.5, .95]).tolist()}
            for key, v in trials.items()}


def main():
    blocks = json.loads((ROOT / "manifest.json").read_text())
    resamples = np.random.default_rng(81527).integers(len(blocks), size=(10000, len(blocks)))
    output = {"manifest": digest(ROOT / "manifest.json"), "source": digest(ROOT / "encoder_controls.py"), "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, device = load_model_and_processor(name, local_files_only=True)
        timing = paired_latency(model, processor, device, name, boards_for(blocks[0]))
        config = model.config
        del model
        with np.load(ROOT / f"features_{tag}.npz", allow_pickle=False) as cache:
            data = dict(cache)
        output["models"][tag] = {"timing": timing, "random_seeds": {}}
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = AutoModel.from_config(config).requires_grad_(False).to(device).eval()
            data["crop"] = random_cells(model, processor, blocks)
            by_domain = {}
            for domain, start in (("objects", 4), ("birds", 12)):
                section = analyze(data, blocks, start, resamples)
                by_domain[domain] = {"balanced": section["primary"]["crop"]["balanced"],
                                     "primitives": section["primitive_accuracy"]["crop"],
                                     "blocks": section["block_primary_balanced"]["crop"]}
            output["models"][tag]["random_seeds"][str(seed)] = by_domain
            print(tag, seed, [round(v["balanced"][0], 3) for v in by_domain.values()], flush=True)
            del model
    save_json(ROOT / "encoder_control_results.json", output)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
