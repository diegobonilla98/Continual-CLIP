import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from device_index import DeviceIndex
from retrieval import Concept, Gallery, alias_index, route_query, scoring_query, top_indices, unit


OUT = Path(__file__).resolve().parent/"device_index_results.json"
CUB = OUT.parent.parent/"audit"/"features_clip.npz"
SIZE = 1_000_000
DIMENSION = 512
CONCEPTS = 1000
QUERIES = 40
TOP_K = 100
WEIGHT = .25


def milliseconds(start):
    return (time.perf_counter()-start)*1000


def measure(index, factory, excluded, orders):
    times = []
    hits = []
    for i in orders:
        start = time.perf_counter()
        query = factory(i)
        ids,scores = index.search(query,excluded,TOP_K)
        times.append(milliseconds(start))
        hits.append((ids,scores))
    return times,hits


def percentiles(times):
    return np.quantile(times,[.5,.95]).tolist()


def reference(vectors, query, excluded):
    scores = vectors@query
    scores[excluded] = -np.inf
    top = top_indices(scores,TOP_K)
    return top,scores[top]


def parity(expected, returned):
    return dict(recall=float(np.mean([np.intersect1d(a,c).size/len(a) for (a,b),(c,d) in zip(expected,returned)])),
                exact_order=float(np.mean([np.array_equal(a,c) for (a,b),(c,d) in zip(expected,returned)])),
                maximum_top_score_error=float(max(np.max(abs(b-d)) for (a,b),(c,d) in zip(expected,returned))))


def semantic_replay():
    with np.load(CUB,allow_pickle=False) as bank:
        gallery = np.array(bank["images"],dtype=np.float32)
        texts = np.array(bank["species_text"],dtype=np.float32)
    index = DeviceIndex(Gallery({},(),gallery))
    exclude = np.arange(51,dtype=np.int64)
    queries = [scoring_query(query,(gallery[i:i+5],),weight=WEIGHT) for i,query in enumerate(texts)]
    result = parity([reference(gallery,q,exclude) for q in queries],[index.search(q,exclude,TOP_K) for q in queries])
    return dict(**result,items=len(gallery),queries=len(queries),excluded=len(exclude))


def main():
    assert torch.cuda.is_available(), "CUDA GPU required for the device benchmark"
    rng = np.random.default_rng(12290)
    support = unit(rng.standard_normal((CONCEPTS,5,DIMENSION),dtype=np.float32))
    queries = unit(rng.standard_normal((QUERIES,DIMENSION),dtype=np.float32))
    concepts = tuple(Concept(f"prototype{i}",(f"prototype{i}",),"",memory,frozenset(),frozenset()) for i,memory in enumerate(support))
    aliases = alias_index(concepts)
    excluded = np.sort(rng.choice(SIZE,size=5000,replace=False))
    order = list(range(len(queries)))
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, dimensions=DIMENSION, concepts=CONCEPTS,
                  catalog_size=SIZE, queries=QUERIES, exclusion_count=len(excluded),cpu_blas_threads=1,encoder_included=False)
    result["cub_semantic_parity"] = semantic_replay()

    def blend_query(i):
        selected,_ = route_query(f"prototype{i} on a table",concepts,aliases)
        return scoring_query(queries[i],tuple(c.support for c in selected),weight=WEIGHT)

    with tempfile.TemporaryDirectory() as directory:
        vectors = np.memmap(Path(directory)/"vectors.f32",mode="w+",shape=(SIZE,DIMENSION),dtype=np.float32)
        for start in range(0,SIZE,8192):
            length = min(8192,SIZE-start)
            vectors[start:start+length] = unit(rng.standard_normal((length,DIMENSION),dtype=np.float32))
        vectors.flush()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        index = DeviceIndex(Gallery({},(),vectors))
        torch.cuda.synchronize()
        result["index_upload_ms"] = milliseconds(start)
        result["cuda_index_bytes"] = index.vectors.numel()*index.vectors.element_size()
        result["rss_after_index_upload"] = psutil.Process().memory_info().rss
        index.search(queries[0],excluded,TOP_K)
        cpu_results = []
        cpu_times = []
        base_times,blend_times = [],[]
        device_results = []
        for i in order:
            for mode in (("base","blend") if i%2==0 else ("blend","base")):
                factory = queries.__getitem__ if mode=="base" else blend_query
                duration,hits = measure(index,factory,excluded,[i])
                if mode=="base":
                    base_times.extend(duration)
                else:
                    blend_times.extend(duration)
                    device_results.extend(hits)
            start = time.perf_counter()
            cpu_results.append(reference(vectors,blend_query(i),excluded))
            cpu_times.append(milliseconds(start))
        workers = 4
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parallel = list(pool.map(lambda i:measure(index,blend_query,excluded,[i]),order))
        concurrent_times = [duration[0] for duration,_ in parallel]
        result.update(parity=parity(cpu_results,device_results), concurrent_parity=parity(cpu_results,[h[0] for _,h in parallel]),
                      cpu_blend_median_p95_ms=percentiles(cpu_times),cuda_base_median_p95_ms=percentiles(base_times),
                      cuda_blend_median_p95_ms=percentiles(blend_times),cuda_added_median_p95_ms=percentiles(np.subtract(blend_times,base_times)),
                      cuda_concurrent_clients=workers,cuda_concurrent_median_p95_ms=percentiles(concurrent_times),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      paired_latencies_ms=dict(cpu=cpu_times,base=base_times,blend=blend_times,concurrent=concurrent_times))
        del index
        del vectors
    OUT.write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf-8")
    print({key:value for key,value in result.items() if key!="paired_latencies_ms"},flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
