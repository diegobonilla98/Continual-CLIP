import hashlib
import json
import time
from pathlib import Path

import faiss
import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from device_index import DeviceIndex
from encoder_utils import CHECKPOINTS, embedding_space
from research.benchmark_ilias import make_partitions, paired_ap
from research.benchmark_ilias_scale import cached_common_prefix
from research.cache_ilias import MANIFEST, feature_path
from research.cache_ilias_distractors import feature_chunk_path, load_state
from retrieval import Gallery, scoring_query, top_indices


OUTPUT = Path(__file__).resolve().parent / "ilias_ann.json"
TOP_K = 100
WEIGHT = .25
DEV_QUERIES = 128
TEST_QUERIES = 256
HNSW_M = 32
HNSW_BUILD_DEPTH = 120
HNSW_BUILD_THREADS = 4
HNSW_SETTINGS = ((192, 160), (384, 256), (768, 512))
HALF_WIDTHS = (100, 200, 400)
RECALL_TARGET = .98


def rerank(vectors, query, candidates, blocked):
    eligible = candidates[candidates >= 0]
    eligible = eligible[~blocked[eligible]]
    if len(eligible) < TOP_K:
        return exhaustive(vectors, query, blocked), True
    scores = vectors[eligible] @ query
    order = np.lexsort((eligible, -scores))
    return eligible[order[:TOP_K]], False


def exhaustive(vectors, query, blocked):
    scores = vectors @ query
    scores[blocked] = -np.inf
    return top_indices(scores, TOP_K)


def half_candidates(index, query, excluded, width):
    device_query = torch.as_tensor(query, device=index.device, dtype=torch.float16)
    scores = index @ device_query
    scores[excluded] = -torch.inf
    return torch.topk(scores, width).indices.cpu().numpy()


def relevance_measures(ranks, positives):
    truth = np.isin(ranks, positives)
    count = len(positives)
    if not count:
        return np.full(3, np.nan)
    discounts = 1 / np.log2(np.arange(2, 12))
    return np.array([(truth * (truth.cumsum() / np.arange(1, len(truth)+1))).sum() / min(count, 100),
                     truth.sum() / count, truth[:10] @ discounts / discounts[:min(count, 10)].sum()])


def samples(data, canonical, development, available, excluded):
    rng = np.random.default_rng(36110)
    dev = rng.choice(sorted(development), size=DEV_QUERIES, replace=False).tolist()
    test = rng.choice(sorted(set(range(len(canonical)))-development), size=TEST_QUERIES, replace=False).tolist()
    queries = []
    for split, ids in (("development", dev), ("test", test)):
        for i in ids:
            support = (data["support"][canonical[i]:canonical[i]+1],)
            gallery_positives = np.array(available[i])
            for mode in ("description", "explicit_alias", "reference_image"):
                if mode == "reference_image":
                    vector = support[0][0]
                else:
                    text = data["official" if mode == "description" else "nonce"][i]
                    vector = scoring_query(text, support, "blend", WEIGHT)
                for filter_set in ("canonical", "reserved_enriched_support"):
                    labels = gallery_positives if filter_set == "canonical" else gallery_positives[~excluded[gallery_positives]]
                    queries.append((split, i, mode, filter_set, vector, labels))
    return queries


def scan(vectors, data, canonical, available, development, excluded):
    process = psutil.Process()
    report = {"assets": len(vectors), "vectors_bytes": vectors.nbytes, "dimension": vectors.shape[1],
              "cpu_base_rss_bytes": process.memory_info().rss}
    graph = faiss.IndexHNSWFlat(vectors.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = HNSW_BUILD_DEPTH
    faiss.omp_set_num_threads(HNSW_BUILD_THREADS)
    started = time.perf_counter()
    graph.add(vectors)
    report["hnsw_build_seconds"] = time.perf_counter()-started
    serialized = faiss.serialize_index(graph)
    report["hnsw_serialized_bytes"] = serialized.nbytes
    report["hnsw_serialized_sha256"] = hashlib.sha256(serialized).hexdigest()
    del serialized
    report["cpu_rss_with_graph_bytes"] = process.memory_info().rss
    faiss.omp_set_num_threads(1)

    params = {}
    for depth, width in HNSW_SETTINGS:
        setting = faiss.SearchParametersHNSW()
        setting.efSearch = depth
        params[f"hnsw_{depth}_{width}"] = (setting, width)
    started = time.perf_counter()
    gpu32 = DeviceIndex(Gallery({}, (), vectors))
    torch.cuda.synchronize()
    report["gpu32_upload_seconds"] = time.perf_counter()-started
    started = time.perf_counter()
    gpu16 = torch.as_tensor(vectors, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    report["gpu16_upload_seconds"] = time.perf_counter()-started
    report["gpu32_index_bytes"] = gpu32.vectors.numel()*gpu32.vectors.element_size()
    report["gpu16_index_bytes"] = gpu16.numel()*gpu16.element_size()

    pools = {"canonical": np.zeros(len(vectors), dtype=bool), "reserved_enriched_support":excluded}
    excluded_ids = {k:np.flatnonzero(mask) for k, mask in pools.items()}
    excluded_cuda = {k:torch.from_numpy(index).to("cuda") for k, index in excluded_ids.items()}
    queries = samples(data, canonical, development, available, excluded)
    backends = ("cpu32", "gpu32", *params, *(f"half_{width}" for width in HALF_WIDTHS))
    rng = np.random.default_rng(351)
    rows = []

    def search(mode, vector, filter_set):
        blocked = pools[filter_set]
        if mode == "cpu32":
            return exhaustive(vectors, vector, blocked), False
        if mode == "gpu32":
            return gpu32.search(vector, excluded_ids[filter_set], TOP_K)[0], False
        if mode in params:
            setting, width = params[mode]
            candidates = graph.search(vector[None], width, params=setting)[1][0]
        else:
            candidates = half_candidates(gpu16, vector, excluded_cuda[filter_set], int(mode.split("_")[1]))
        return rerank(vectors, vector, candidates, blocked)

    for name in backends:
        for row in queries[:12]:
            search(name, row[4], row[3])
    for sample in rng.permutation(len(queries)):
        split, identity, kind, filtering, vector, positive = queries[sample]
        ranked = {}
        measurements = {}
        for name in rng.permutation(backends):
            started = time.perf_counter()
            ranked[name], fallback = search(name, vector, filtering)
            duration = (time.perf_counter()-started)*1000
            if len(ranked[name]) != TOP_K or pools[filtering][ranked[name]].any():
                raise ValueError(f"{name} failed to preserve catalog eligibility")
            measurements[name] = {"ms":duration, "fallback":fallback}
        target = ranked["cpu32"]
        for name, result in ranked.items():
            metrics = relevance_measures(result, positive)
            measurements[name].update(set_recall=len(set(result) & set(target))/TOP_K,
                                      exact_order=bool(np.array_equal(result, target)),
                                      quality=metrics.tolist() if np.isfinite(metrics).all() else None)
        rows.append({"split":split,"identity":identity,"query":kind,"pool":filtering,"methods":measurements})
    return report, rows, backends, excluded_ids


def groups(rows):
    keys = sorted({(row["query"], row["pool"]) for row in rows})
    return {f"{query}/{pool}":[row for row in rows if row["query"]==query and row["pool"]==pool] for query,pool in keys}


def summarize(rows, backends):
    partitions = {split:groups([row for row in rows if row["split"]==split]) for split in ("development", "test")}
    output = {split:{} for split in partitions}
    for split, strata in partitions.items():
        for region, queries in strata.items():
            num = len(queries)
            reference = np.array([r["methods"]["cpu32"]["quality"] for r in queries if r["methods"]["cpu32"]["quality"] is not None])
            measures = {}
            for method in backends:
                trials = [row["methods"][method] for row in queries]
                recalls = [row["set_recall"] for row in trials]
                quality = np.array([row["quality"] for row in trials if row["quality"] is not None])
                measures[method] = {"queries":num,"top100_mean_recall":float(np.mean(recalls)),
                                    "top100_min_recall":float(np.min(recalls)),"exact_order_fraction":float(np.mean([v["exact_order"] for v in trials])),
                                    "p50_p95_ms":np.quantile([row["ms"] for row in trials],[.5,.95]).tolist(),
                                    "exact_fallbacks":sum(row["fallback"] for row in trials),
                                    "AP100_recall100_nDCG10":quality.mean(axis=0).tolist(),
                                    "paired_AP100_minus_exact":paired_ap(quality,reference)}
            output[split][region] = measures
    selected = {}
    for name in ("half", "hnsw"):
        feasible = [method for method in backends if method.startswith(name) and
                    all(v[method]["top100_mean_recall"]>=RECALL_TARGET for v in output["development"].values())]
        selected[name] = min(feasible,key=lambda m:max(v[m]["p50_p95_ms"][1] for v in output["development"].values())) if feasible else None
    return {"development_selected":selected,"strata":output,"per_query":rows}


def main():
    core = MANIFEST.read_bytes()
    fingerprint = hashlib.sha256(core).hexdigest()
    manifest = json.loads(core)
    chunks = cached_common_prefix(load_state(fingerprint))
    if not chunks:
        raise ValueError("Encode the real distractor sample for both backbones first")
    canonical, available, development, _, enriched = make_partitions(manifest)
    report = {"core_sha256":fingerprint,"chunks":[c["sample_sha256"] for c in chunks],"gpu":torch.cuda.get_device_name(),
              "faiss":faiss.__version__,"torch":torch.__version__,"top_k":TOP_K,"target_mean_top_k_recall":RECALL_TARGET,
              "one_shot_blend_weight":WEIGHT,"hnsw_links":HNSW_M,"hnsw_build_depth":HNSW_BUILD_DEPTH,
              "hnsw_build_threads":HNSW_BUILD_THREADS,"cpu_search_threads":1,"models":{}}
    torch.set_float32_matmul_precision("highest")
    for name in CHECKPOINTS:
        report["cpu_isa"] = sorted(faiss.supported_instruction_sets())
        with np.load(feature_path(name,fingerprint),allow_pickle=False) as stored:
            data = dict(stored)
        vectors = np.concatenate([data["gallery"], *[np.load(feature_chunk_path(name,c),allow_pickle=False) for c in chunks]])
        exclusion = np.zeros(len(vectors),dtype=bool)
        exclusion[:len(data["gallery"])] = True
        exclusion[enriched[1]] = False
        print(name,len(vectors),"items",int(exclusion.sum()),"reserved supports",flush=True)
        metrics, rows, backends, excluded_ids = scan(vectors,data,canonical,available,development,exclusion)
        summary = summarize(rows,backends)
        report["models"][name] = {"space":embedding_space(name), "profile":metrics,
                                  "excluded_counts":{k:len(v) for k,v in excluded_ids.items()},**summary}
        print(name,summary["development_selected"],flush=True)
        del vectors
        torch.cuda.empty_cache()
    OUTPUT.write_text(json.dumps(report,allow_nan=False,separators=(",", ":")),encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1),torch.inference_mode():
        main()
