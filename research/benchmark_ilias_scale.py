import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, embedding_space
from research.benchmark_ilias import BLEND_WEIGHTS, KERNEL_BETAS, KERNEL_WEIGHTS, make_partitions, paired_ap
from research.cache_ilias import MANIFEST, feature_path
from research.cache_ilias_distractors import SAMPLE_MANIFEST, feature_chunk_path, load_state


ROOT = Path(__file__).resolve().parent
CORE_REPORT = ROOT / "ilias_retrieval.json"
OUTPUT = ROOT / "ilias_real_scale.json"
DEVICE = "cuda"
QUERY_BATCH = 24
DISTRACTOR_BLOCK = 10_000
STAGES = (0, 5_000, 20_000, 40_000, 60_000, 100_000)
METRICS = ("AP", "AP@1000", "hit@1", "recall@10", "recall@100", "recall@1000", "nDCG@10")
BLEND = tuple(("blend", weight, 0.) for weight in BLEND_WEIGHTS)
KERNEL = tuple(("kernel", weight, beta) for beta in KERNEL_BETAS for weight in KERNEL_WEIGHTS if weight)
TEXT = ("blend", 0., 0.)
VISUAL = ("visual", 0., 0.)
WRONG = ("wrong", .25, 0.)
FIXED = ("blend", .25, 0.)
POLICIES = (*BLEND, *KERNEL, VISUAL, WRONG)


def cached_common_prefix(state):
    records = []
    for record in state["chunks"]:
        if not all(feature_chunk_path(name, record).is_file() for name in CHECKPOINTS):
            break
        records.append(record)
    count = len(records) - len(records) % len(state["shards"])
    return records[:count]


def positive_indices(relevant):
    width = max(map(len, relevant))
    positions = np.full((len(relevant), width), -1, dtype=np.int64)
    for i, indices in enumerate(relevant):
        positions[i, :len(indices)] = indices
    return positions


def ranks_by_stage(scores, positions, core_size, stages, block_size=DISTRACTOR_BLOCK):
    cutoffs = scores.gather(1, positions.clamp(min=0)).unsqueeze(-1)
    core = scores[:, None, :core_size]
    earlier = torch.arange(core_size, device=scores.device) < positions.unsqueeze(-1)
    counts = ((core > cutoffs) | ((core == cutoffs) & earlier)).sum(-1) + 1
    result = {0: counts.cpu().numpy().copy()}
    offset = 0
    for end in stages[1:]:
        for start in range(offset, end, block_size):
            stop = min(start + block_size, end)
            counts += (scores[:, None, core_size + start:core_size + stop] > cutoffs).sum(-1)
        result[end] = counts.cpu().numpy().copy()
        offset = end
    return result


def rank_metrics(ranks, positions):
    ranks = np.sort(np.where(positions >= 0, ranks, np.iinfo(np.int64).max), axis=1)
    count = (positions >= 0).sum(axis=1)
    observed = np.arange(ranks.shape[1])[None, :] < count[:, None]
    precision = (np.arange(ranks.shape[1]) + 1) / ranks
    depth = np.arange(2, 12)
    ideal = (1 / np.log2(depth)).cumsum()[np.minimum(count, 10) - 1]
    return np.stack(((precision * observed).sum(axis=1) / count,
                     (precision * (ranks <= 1000)).sum(axis=1) / np.minimum(count, 1000),
                     ranks[:, 0] == 1, (ranks <= 10).sum(axis=1) / count, (ranks <= 100).sum(axis=1) / count,
                     (ranks <= 1000).sum(axis=1) / count, ((ranks <= 10) / np.log2(ranks.astype(float) + 1)).sum(axis=1) / ideal), axis=1)


def production_core_choice(original, name):
    method, weight = original["models"][name]["variants"]["core_1"]["selected_official"]
    if method == "blend":
        return "blend", weight, 0.
    return ("kernel", weight, float(method.split("_")[1])) if weight else TEXT


def catalog_tensor(data, chunks, model_name, device):
    length = len(data["gallery"]) + sum(record["image_count"] for record in chunks)
    dimension = data["gallery"].shape[1]
    gallery = torch.empty((length, dimension), dtype=torch.float32, device=device)
    size = len(data["gallery"])
    gallery[:size].copy_(torch.from_numpy(data["gallery"]))
    for record in chunks:
        path = feature_chunk_path(model_name, record)
        features = np.load(path, allow_pickle=False)
        if features.shape != (record["image_count"], dimension) or features.dtype != np.float32 or not np.isfinite(features).all():
            raise ValueError(f"Invalid feature chunk {path.name}")
        gallery[size:size + len(features)].copy_(torch.from_numpy(features))
        size += len(features)
    return gallery


def all_metrics(data, gallery, canonical, available, development, stages, policies,
                query_batch=QUERY_BATCH, block_size=DISTRACTOR_BLOCK):
    device = gallery.device
    benchmark_count = len(canonical)
    positions = positive_indices(available)
    wrong = np.empty_like(canonical)
    for split in (sorted(development), sorted(set(range(benchmark_count)) - development)):
        wrong[split] = canonical[np.roll(split, 1)]
    output = {(stage, policy): np.empty((benchmark_count, len(METRICS))) for stage in stages for policy in policies}
    text_inputs = torch.from_numpy(data["official"]).to(device)
    enrolled = torch.from_numpy(data["support"][canonical]).to(device)
    swapped = torch.from_numpy(data["support"][wrong]).to(device)
    kernel_betas = sorted({beta for method, _, beta in policies if method == "kernel"})
    for start in range(0, benchmark_count, query_batch):
        batch = slice(start, start + query_batch)
        text = text_inputs[batch] @ gallery.T
        memory = enrolled[batch] @ gallery.T
        wrong_memory = swapped[batch] @ gallery.T
        labels = torch.from_numpy(positions[batch]).to(device)
        kernels = {beta: torch.exp(beta * (memory - 1)) for beta in kernel_betas}
        for policy in policies:
            method, weight, beta = policy
            if policy == TEXT:
                scores = text
            elif method == "visual":
                scores = memory
            elif method == "wrong":
                scores = text + weight * wrong_memory
            elif method == "kernel":
                scores = text + weight * kernels[beta]
            else:
                scores = text + weight * memory
            for stage, ranks in ranks_by_stage(scores, labels, len(data["gallery"]), stages, block_size).items():
                output[stage, policy][batch] = rank_metrics(ranks, positions[batch])
        if start % (query_batch * 10) == 0:
            print("evaluated", start + len(text), "of", benchmark_count, flush=True)
    return output


def summarize(metrics, stages, development, concepts, core_choice, tuning_policies=(*BLEND, *KERNEL)):
    test = np.array(sorted(set(range(len(concepts))) - development))
    dev = np.array(sorted(development))
    report = {}
    for stage in stages:
        selected = max(tuning_policies, key=lambda p: metrics[stage, p][dev, 0].mean())
        selected_linear = max(BLEND, key=lambda p: metrics[stage, p][dev, 0].mean())
        policies = {"text": TEXT, "reference_only": VISUAL, "fixed_visual_weight": FIXED, "wrong_reference": WRONG,
                    "core_selected": core_choice, "development_selected": selected, "development_selected_linear": selected_linear}
        vectors = {label: metrics[stage, policy][test] for label, policy in policies.items()}
        growth = {}
        for label in ("text", "reference_only", "fixed_visual_weight", "core_selected"):
            before = metrics[0, policies[label]][test]
            current = vectors[label]
            delta = current - before
            if np.any(delta[:, [0, -1]] > 1.e-12):
                raise ValueError("Distractors cannot improve AP or nDCG at a fixed scoring policy")
            growth[label] = {"AP_change": paired_ap(current, before), "nDCG10_change": paired_ap(current[:, -1:], before[:, -1:]),
                             "identities_lower_AP": int((delta[:, 0] < -1.e-12).sum()),
                             "identities_lower_nDCG10": int((delta[:, -1] < -1.e-12).sum())}
        report[stage] = {"policies": policies, "means": {label: value.mean(axis=0).tolist() for label, value in vectors.items()},
                         "catalog_growth_fixed_policy": growth,
                         "paired_AP": {f"{a}_minus_{b}": paired_ap(vectors[a], vectors[b]) for a, b in (
                             ("core_selected", "text"), ("core_selected", "reference_only"),
                             ("development_selected", "text"), ("development_selected", "reference_only"),
                             ("development_selected_linear", "text"), ("fixed_visual_weight", "wrong_reference"))},
                         "per_identity": {concepts[i]: {label: values[j].tolist() for label, values in vectors.items()}
                                          for j, i in enumerate(test)}}
    return report


def main():
    core = MANIFEST.read_bytes()
    core_hash = hashlib.sha256(core).hexdigest()
    manifest = json.loads(core)
    state = load_state(core_hash)
    chunks = cached_common_prefix(state)
    count = sum(item["image_count"] for item in chunks)
    if not count:
        raise ValueError("Both backbones need one completed round of distractor feature chunks")
    stages = tuple(sorted(set((*[n for n in STAGES if n <= count], count))))
    prior = json.loads(CORE_REPORT.read_text(encoding="utf-8"))
    if prior["manifest_sha256"] != core_hash:
        raise ValueError("The frozen core settings belong to another manifest")
    canonical, available, development, _, _ = make_partitions(manifest)
    result = {"core_sha256": core_hash, "sample_manifest_sha256": hashlib.sha256(SAMPLE_MANIFEST.read_bytes()).hexdigest(),
              "sample_revision": state["revision"], "chunks": [{k: v for k, v in record.items() if k != "items"} for record in chunks],
              "metrics": METRICS, "core_images": len(manifest["gallery"]), "distractor_stages": stages,
              "development_identities": len(development), "test_identities": len(manifest["concepts"]) - len(development),
              "device": str(DEVICE), "score_precision": "float32", "models": {}}
    torch.set_float32_matmul_precision("highest")
    for name in CHECKPOINTS:
        with np.load(feature_path(name, core_hash), allow_pickle=False) as stored:
            data = dict(stored)
        device = torch.device(DEVICE)
        print(name, "stages", stages, flush=True)
        start = time.perf_counter()
        gallery = catalog_tensor(data, chunks, name, device)
        choice = production_core_choice(prior, name)
        policies = tuple(dict.fromkeys((*POLICIES, choice)))
        metrics = all_metrics(data, gallery, canonical, available, development, stages, policies)
        report = summarize(metrics, stages, development, manifest["concepts"], choice)
        result["models"][name] = {"embedding_space": embedding_space(name), "stages": report, "seconds": time.perf_counter() - start}
        del gallery
        print(name, "full mAP", {n: {k: round(v[0], 4) for k, v in row["means"].items()} for n, row in report.items()}, flush=True)
    temporary = OUTPUT.with_suffix(".part")
    temporary.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(OUTPUT)


if __name__ == "__main__":
    with threadpool_limits(limits=1), torch.inference_mode():
        main()
