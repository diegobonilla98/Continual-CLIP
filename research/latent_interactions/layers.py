import gc
import json
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, embedding_space, load_model_and_processor
from research.latent_interactions.birds import counterfactuals, intervals, positive_scores, scorer, within_species
from research.latent_interactions.encode import BIRD, CACHE, ROOT, views
from research.partition_rules.boards import digest, save_json


def collect(model, processor, device, model_name, photos):
    results = {k: [] for k in ("input", "middle", "last")}
    for start in range(0, len(photos), 16):
        examples = [views(r)[1:] for r in photos[start:start + 16]]
        tensor = processor(images=[p for pair in examples for p in pair], return_tensors="pt").to(device)
        values = model.get_image_features(**tensor, output_hidden_states=True).hidden_states
        layers = {"input": values[0], "middle": values[len(values) // 2], "last": values[-1]}
        offset = int(model_name == CLIP)
        for label, reps in layers.items():
            pooled = reps[:, offset:].mean(dim=1).float()
            normalized = torch.nn.functional.normalize(pooled, dim=-1)
            results[label].append(normalized.cpu().numpy().reshape(len(examples), 2, -1))
    return {name: np.concatenate(rows) for name, rows in results.items()}


def run(features, state, species, train_draws, gallery):
    ranks, edits, cluster = {}, {}, {}
    pairs = counterfactuals(state, gallery)
    labels = np.isin(state, (0, 3)).astype(int)
    frozen = features.astype(np.float64)
    for draws in train_draws:
        train = np.array(draws)
        score, swap = scorer(frozen, train, 2 * labels[train] - 1, gallery, pairs)
        for key in ("bilinear", "shared_axis", "additive"):
            ranks.setdefault(key, []).append(positive_scores(labels[gallery], state[gallery], score[key]))
            edits.setdefault(key, []).append(swap[key])
            cluster.setdefault(key, []).append(list(within_species(labels[gallery], species[gallery], score[key]).values()))
    return {"natural": {k: np.mean(v, axis=0).tolist() for k, v in ranks.items()},
            "recombination": {k: np.mean(v, axis=0).tolist() for k, v in edits.items()},
            "within_species": {k: intervals(np.mean(v, axis=0)) for k, v in cluster.items()},
            "within_species_values": {k: np.mean(v, axis=0).tolist() for k, v in cluster.items()}}


def main():
    original, reserve = [json.loads((BIRD / f"{n}.json").read_bytes()) for n in ("natural_manifest", "assignment_manifest")]
    a = original["photos"]
    b = [row for row in reserve["photos"] if not row["support"]]
    all_rows = a + b
    states = np.array([r["state"] for r in all_rows])
    species = np.array([r["species"] for r in all_rows])
    gallery = {"original": np.where([not row["support"] for row in a])[0], "fresh": np.arange(len(a), len(a) + len(b))}
    report = {"source": digest(ROOT / "layers.py"), "protocol": digest(ROOT / "LAYER_CHECK.md"), "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, device = load_model_and_processor(name, local_files_only=True)
        start = time.perf_counter()
        layer = collect(model, processor, device, name, all_rows)
        seconds = time.perf_counter() - start
        file = CACHE / f"layers_{tag}.npz"
        np.savez_compressed(file, **layer)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        with np.load(CACHE / f"bird_{tag}.npz", allow_pickle=False) as archive:
            layer["projected"] = archive["frozen"][:, 1:]
        model_runs = {view: {k: run(v, states, species, original["draws"], ids) for k, v in layer.items()}
                      for view, ids in gallery.items()}
        del layer
        for view in gallery:
            candidate = model_runs[view]
            old = np.array(candidate["projected"]["within_species_values"]["bilinear"])
            for entry in candidate.values():
                entry["bilinear_paired_within_species_vs_projected"] = intervals(
                    np.array(entry["within_species_values"]["bilinear"]) - old)
        report["models"][tag] = {"backbone": embedding_space(name), "encode_seconds": seconds,
                                 "feature_sha256": digest(file), "results": model_runs}
        print(tag, {k: [round(v["natural"]["bilinear"][0], 3), round(v["within_species"]["bilinear"][0], 3),
                        round(v["recombination"]["bilinear"][0], 3)] for k, v in model_runs["fresh"].items()}, flush=True)
    save_json(ROOT / "layer_results.json", report)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
