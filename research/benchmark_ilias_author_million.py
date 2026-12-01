import hashlib
import json
import platform
import time
from pathlib import Path

import h5py
import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from device_index import DeviceIndex
from research.benchmark_ilias import make_partitions
from research.benchmark_ilias_alias_stream import alias, alias_prompt
from research.benchmark_ilias_scale import BLEND, VISUAL, WRONG, all_metrics, summarize
from research.cache_ilias import MANIFEST
from research.cache_ilias_release_vectors import EXPECTED_SHA256, FEATURE_FILES, ID_FILES, MODEL, RECEIPT, ROOT
from research.cohort_review import file_sha256
from retrieval import Concept, Gallery, alias_index, route_query, scoring_query, top_indices, unit


CATALOG = ROOT / "author_million_f32.npy"
CATALOG_RECEIPT = ROOT / "prepared_million.json"
OUTPUT = Path(__file__).resolve().parent / "ilias_author_million.json"
SIZE = 1_000_000
TOP_K = 100
QUERY_COUNT = 48
TIMING_REPEATS = 3
HALF_WIDTH = 400
WEIGHT = .25
BLOCK = 32768
MODE = "evaluate"


def checked_release():
    published = json.loads(RECEIPT.read_text(encoding="utf-8"))
    names = {f"ids_{role}": name for role, name in ID_FILES.items()}
    names.update({f"features_{role}": name for role, name in FEATURE_FILES.items()})
    if (published["release_model"] != MODEL or
            {key: item["filename"] for key, item in published["files"].items()} != names):
        raise ValueError("The official descriptor release is incomplete")
    for item in published["files"].values():
        path = ROOT / item["filename"]
        if not file_sha256(path) == item["sha256"] == EXPECTED_SHA256[path.name]:
            raise ValueError(f"Downloaded official artifact changed: {path.name}")
    return published


def author_features(role, expected):
    published_ids = [line.split(",",1)[0] for line in (ROOT / ID_FILES[role]).read_text(encoding="utf-8").splitlines() if line]
    with h5py.File(ROOT / FEATURE_FILES[role], "r") as archive:
        inline_ids = archive["index"].asstr()[:].tolist()
        if inline_ids != published_ids or len(set(inline_ids)) != len(inline_ids) or set(inline_ids) != set(expected):
            raise ValueError(f"The official {role} feature IDs disagree with the pinned ILIAS manifest")
        if archive["features"].shape != (len(expected), 1024):
            raise ValueError(f"Unexpected official {role} embedding dimensions")
        matrix = archive["features"][:]
    row_of = {key: i for i,key in enumerate(inline_ids)}
    return unit(matrix[[row_of[key] for key in expected]])


def prepare_gallery(manifest, data, core_sha, release):
    source = ROOT / FEATURE_FILES["distractor"]
    source_sha = release["files"]["features_distractor"]["sha256"]
    if CATALOG.is_file() and CATALOG_RECEIPT.is_file():
        prior = json.loads(CATALOG_RECEIPT.read_text(encoding="utf-8"))
        if (prior["source_sha256"],prior["core_sha256"],prior["size"]) != (source_sha,core_sha,SIZE):
            raise ValueError("Prepared catalog belongs to another release, core or target size")
        if file_sha256(CATALOG) != prior["catalog_sha256"]:
            raise ValueError("Prepared float32 catalog changed")
        return prior
    scratch = CATALOG.with_suffix(".part")
    matrix = np.lib.format.open_memmap(scratch,mode="w+",dtype="float32",shape=(SIZE,1024))
    cursor = len(data["gallery"])
    matrix[:cursor] = data["gallery"]
    reserved = {r["id"] for field in ("support","gallery") for r in manifest[field]}
    seen = set(reserved)
    label_checksum = hashlib.sha256()
    dropped = 0
    last_seen = 0
    with h5py.File(source,"r") as archive:
        features = archive["features"]
        index = archive["index"]
        names = index.asstr()
        if features.shape != (len(index),1024) or len(index) < SIZE - cursor:
            raise ValueError("Official distractor file has insufficient indexed 1,024-dimensional rows")
        for start in range(0,len(index),BLOCK):
            if cursor == SIZE:
                break
            rows = features[start:start+BLOCK].astype(np.float32)
            ids = names[start:start+len(rows)]
            valid = np.isfinite(rows).all(axis=1) & (np.linalg.norm(rows,axis=1)>1.e-9)
            keep = []
            for n,key in enumerate(ids):
                if cursor+len(keep)==SIZE:
                    break
                last_seen = start+n+1
                if key in seen or not valid[n]:
                    dropped += 1
                    continue
                keep.append(n)
                seen.add(key)
                label_checksum.update(key.encode("utf-8")+b"\n")
            if keep:
                matrix[cursor:cursor+len(keep)] = unit(rows[keep])
                cursor += len(keep)
    if cursor != SIZE or len(seen)-len(reserved) != SIZE-len(data["gallery"]):
        raise ValueError("Unable to materialize the planned million unique IDs")
    matrix.flush()
    del matrix
    scratch.replace(CATALOG)
    result = {"source_sha256":source_sha,"core_sha256":core_sha,"catalog_sha256":file_sha256(CATALOG),"size":SIZE,
              "catalog_bytes":CATALOG.stat().st_size,"source_rows_scanned":last_seen,"source_rows_excluded":dropped,
              "selected_distractor_ids_sha256":label_checksum.hexdigest(),"positive_items":len(data["gallery"])}
    CATALOG_RECEIPT.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    return result


def exact_cpu_reference(vectors, queries, blocked):
    pooled_ids = [np.empty(0,dtype=np.int64) for _ in queries]
    pooled_scores = [np.empty(0,dtype=np.float32) for _ in queries]
    for start in range(0,len(vectors),BLOCK):
        stop = min(start+BLOCK,len(vectors))
        scores = vectors[start:stop] @ queries.T
        scores[blocked[start:stop]] = -np.inf
        for i,row in enumerate(scores.T):
            picked = top_indices(row,TOP_K)
            ids = np.concatenate((pooled_ids[i],start+picked))
            values = np.concatenate((pooled_scores[i],row[picked]))
            order = np.lexsort((ids,-values))[:TOP_K]
            pooled_ids[i],pooled_scores[i] = ids[order],values[order]
    return pooled_ids


def half_upload(vectors):
    matrix = torch.empty(vectors.shape,dtype=torch.float16,device="cuda")
    for start in range(0,len(vectors),BLOCK):
        batch = np.array(vectors[start:start+BLOCK],dtype=np.float16,copy=True)
        matrix[start:start+len(batch)].copy_(torch.from_numpy(batch))
    torch.cuda.synchronize()
    return matrix


def timing_averages(timings):
    return {name:np.quantile(values,[.5,.95]).tolist() for name,values in timings.items()}


def timing_exact(index, run_order, query_ids, route, texts, excluded):
    timing = {"base":[],"blend":[],"paired_added":[]}
    for j in range(4):
        index.search(route(query_ids[j]),excluded,TOP_K)
    results = {}
    for position,index_id in enumerate(run_order):
        measured = {}
        for name in (("base","blend") if position%2==0 else ("blend","base")):
            begin = time.perf_counter()
            vector = texts[index_id] if name=="base" else route(index_id)
            hits,_ = index.search(vector,excluded,TOP_K)
            measured[name] = (time.perf_counter()-begin)*1000
            if name=="blend":
                results[index_id] = hits
        for name,value in measured.items():
            timing[name].append(value)
        timing["paired_added"].append(measured["blend"]-measured["base"])
    return timing,results


def timing_half(vectors,run_order,route,excluded_cuda):
    start = time.perf_counter()
    matrix = half_upload(vectors)
    upload = time.perf_counter()-start
    results = {}
    timing = []
    for step,number in enumerate([*run_order[:4],*run_order]):
        begin = time.perf_counter()
        query = route(number)
        embedding = torch.as_tensor(query,dtype=torch.float16,device="cuda")
        scores = matrix @ embedding
        scores[excluded_cuda] = -torch.inf
        candidates = torch.topk(scores,HALF_WIDTH).indices.cpu().numpy()
        refined = vectors[candidates] @ query
        chosen = np.lexsort((candidates,-refined))[:TOP_K]
        if step >= 4:
            timing.append((time.perf_counter()-begin)*1000)
            results[number] = candidates[chosen]
    return timing,results,upload,matrix.numel()*matrix.element_size()


def agreement(expected,returned,blocked):
    if any(blocked[ids].any() for ids in returned.values()):
        raise ValueError("A scored backend returned excluded support IDs")
    recalls = np.array([len(set(a)&set(returned[i]))/TOP_K for i,a in expected.items()])
    return {"mean_exact_top100_set_recall":float(recalls.mean()), "min_exact_top100_set_recall":float(recalls.min()),
            "exact_order_fraction":float(np.mean([np.array_equal(a,returned[i]) for i,a in expected.items()]))}


def main():
    release = checked_release()
    raw = MANIFEST.read_bytes()
    core_sha = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    canonical, available, development, _, enriched = make_partitions(manifest)
    names = manifest["concepts"]
    text_ids = [f"{key}/query/T{key.rsplit('_',1)[-1]}.txt" for key in names]
    data = {"gallery":author_features("gallery",[r["id"] for r in manifest["gallery"]]),
            "support":author_features("reference",[r["id"] for r in manifest["support"]]),
            "official":author_features("text",text_ids)}
    catalog = prepare_gallery(manifest,data,core_sha,release)
    print("Verified real catalog",catalog["size"],catalog["catalog_sha256"],flush=True)
    if MODE == "prepare":
        return
    if MODE != "evaluate":
        raise ValueError("Choose prepare or evaluate")
    vectors = np.load(CATALOG,allow_pickle=False,mmap_mode="r")
    if vectors.shape != (SIZE,1024) or vectors.dtype != np.float32:
        raise ValueError("Unexpected prepared catalog shape or dtype")
    support = data["support"][canonical]
    texts = data["official"]
    concepts = tuple(Concept(alias(i),(alias(i),),"",row[None],frozenset(),frozenset()) for i,row in enumerate(support))
    aliases = alias_index(concepts)

    def routed_vector(i):
        matched,_ = route_query(alias_prompt(alias(i)),concepts,aliases)
        return scoring_query(texts[i],tuple(c.support for c in matched),"blend",WEIGHT)

    rng = np.random.default_rng(959)
    selected = rng.choice(sorted(set(range(len(names)))-development),QUERY_COUNT,replace=False).tolist()
    order = [i for _ in range(TIMING_REPEATS) for i in rng.permutation(selected).tolist()]
    blocked = np.zeros(len(vectors),dtype=bool)
    blocked[:len(data["gallery"])] = True
    blocked[enriched[1]] = False
    excluded = np.flatnonzero(blocked)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    exact = DeviceIndex(Gallery({},(),vectors))
    torch.cuda.synchronize()
    upload = time.perf_counter()-start
    timings,exact_hits = timing_exact(exact,order,selected,routed_vector,texts,excluded)
    stages = (0,100_000,SIZE-len(data["gallery"]))
    if stages[-1] <= stages[1]:
        stages = (0,stages[-1])
    policy = (*BLEND,VISUAL,WRONG)
    result = all_metrics(data,exact.vectors,canonical,available,development,stages,policy,query_batch=8,block_size=BLOCK)
    dev = np.array(sorted(development))
    best_core = max(BLEND,key=lambda p:result[0,p][dev,0].mean())
    ranks = summarize(result,stages,development,names,best_core,tuning_policies=BLEND)
    cuda_peak = torch.cuda.max_memory_allocated()
    del exact
    torch.cuda.empty_cache()
    reference = dict(zip(selected,exact_cpu_reference(vectors,np.stack([routed_vector(i) for i in selected]),blocked)))
    half,half_hits,half_seconds,half_bytes = timing_half(vectors,order,routed_vector,torch.from_numpy(excluded).to("cuda"))
    timings["half400_and_cpu_float32_rerank"] = half
    report = {"release":release,"catalog":catalog,"gpu":torch.cuda.get_device_name(),"cpu":platform.processor(),
              "physical_cpu_cores":psutil.cpu_count(logical=False),"torch":torch.__version__,"threads":1,
              "operational_scope":"precomputed query descriptors, explicit alias dispatch and indexed scoring on a single client",
              "scoring_only_queries":selected,"timing_schedule":order,"timing_repeats":TIMING_REPEATS,"eligible_exclusions":len(excluded),
              "fp32_index_bytes":vectors.nbytes,"fp16_index_bytes":half_bytes,"gpu_peak_float32_allocated_bytes":cuda_peak,
              "fp32_upload_seconds":upload,"fp16_upload_seconds":half_seconds,"cpu_rss_after_benchmark_bytes":psutil.Process().memory_info().rss,
              "per_call_ms":timings,"p50_p95_ms":timing_averages(timings),"gpu32_vs_exact_cpu":agreement(reference,exact_hits,blocked),
              "half400_vs_exact_cpu":agreement(reference,half_hits,blocked),"development_identities":len(development),
              "test_identities":len(names)-len(development),"distractor_stages":stages,"retrieval":ranks}
    OUTPUT.write_text(json.dumps(report,allow_nan=False,separators=(",", ":")),encoding="utf-8")
    print("p50/p95 ms",report["p50_p95_ms"],flush=True)
    print("million-catalog mAP", {name:round(values[0],4) for name,values in ranks[stages[-1]]["means"].items()},flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1), torch.inference_mode():
        main()
