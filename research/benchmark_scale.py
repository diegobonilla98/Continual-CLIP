import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from retrieval import Concept, route_query, score_catalog, top_indices, unit


OUTPUT = Path(__file__).resolve().parent/"scale_exact.json"
SIZE = 1_000_000
DIMENSION = 512
BANK_SIZE = 1000
REPEATS = 20
BATCH = 8192


def main():
    rng = np.random.default_rng(12290)
    memory = unit(rng.standard_normal((BANK_SIZE,5,DIMENSION), dtype=np.float32))
    concepts = tuple(Concept(f"prototype{i}",(f"prototype{i}",),"",m,frozenset(),frozenset()) for i,m in enumerate(memory))
    queries = unit(rng.standard_normal((REPEATS,DIMENSION),dtype=np.float32))
    result = {"platform":platform.platform(),"gallery_rows":SIZE,"dim":DIMENSION,"bank_size":BANK_SIZE,
              "cpu_threads":1,"warm_query_pairs":REPEATS,"image_encoder_included":False}
    with tempfile.TemporaryDirectory() as temporary:
        gallery = np.memmap(Path(temporary)/"gallery.f32",mode="w+",dtype="float32",shape=(SIZE,DIMENSION))
        try:
            for start in range(0,SIZE,BATCH):
                end = min(start+BATCH,SIZE)
                gallery[start:end] = unit(rng.standard_normal((end-start,DIMENSION),dtype=np.float32))
            gallery.flush()
            result["float32_gallery_bytes"] = gallery.nbytes
            result["five_shot_vector_bytes"] = memory[0].nbytes
            top_indices(score_catalog(gallery,queries[0]),100)
            modes = {method:[] for method in ("base","blend")}
            for idx,q in enumerate(queries):
                order = ("base","blend") if idx%2==0 else ("blend","base")
                for method in order:
                    start = time.perf_counter()
                    selected, _ = route_query(f"prototype{idx} on a table",concepts) if method=="blend" else ((),"")
                    support = tuple(c.support for c in selected)
                    top = top_indices(score_catalog(gallery,q,support,method,.25),100)
                    modes[method].append((time.perf_counter()-start)*1000)
                    assert len(top)==100 and (bool(selected) == (method=="blend"))
            result["ms_per_query"] = modes
            result["ms_p50_p95"] = {method:np.quantile(values,[.5,.95]).tolist() for method,values in modes.items()}
            result["paired_added_ms_p50_p95"] = np.quantile(np.subtract(modes["blend"],modes["base"]),[.5,.95]).tolist()
            result["process_rss_bytes_after_reads"] = psutil.Process().memory_info().rss
        finally:
            del gallery
    OUTPUT.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
    print(result["ms_p50_p95"],result["paired_added_ms_p50_p95"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
