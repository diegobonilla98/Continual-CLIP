import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from audit.encode_benchmark import MODELS
from audit.legacy import encoder_utils
from audit.legacy import concept_infer as infer


OUT = Path(__file__).resolve().parent


def probe(fn):
    try:
        return str(fn())
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return f"{type(exc).__name__}: {str(exc)[:420]}"


def main():
    result = {}
    model, processor, device = encoder_utils.load_model_and_processor(MODELS["clip"][0])
    result["project_clip_text"] = probe(lambda: encoder_utils.encode_texts(model,processor,"a bird",device).shape)
    result["project_clip_image"] = probe(lambda: encoder_utils.encode_images(model,processor,Image.new("RGB",(224,224)),device).shape)
    del model
    result["project_siglip"] = probe(lambda:type(encoder_utils.load_model_and_processor(MODELS["siglip"][0])[0]).__name__)
    code = "from audit.legacy.concept_injector import _rng_from_key;print(_rng_from_key('same/path.png',13).randint(1000000))"
    result["augmentation_samples_by_pythonhashseed"] = [
        subprocess.check_output([sys.executable,"-c",code],cwd=OUT.parent,env=dict(os.environ,PYTHONHASHSEED=str(s)),text=True).strip()
        for s in (11,12)]
    rng = np.random.default_rng(189)
    gallery = rng.standard_normal((100000,512),dtype="f")
    gallery /= np.linalg.norm(gallery,axis=1,keepdims=True)
    banks = [infer._load_concept(str(p.parent)) for p in sorted((OUT.parent/"concepts").glob("*/concept.json"))]
    q0 = banks[0]["T_embeds"][0]
    samples = {}
    for size in (1000,10000,100000):
        times = []
        for q in [q0]+list(banks[0]["T_embeds"])*3:
            start = time.perf_counter()
            sim = gallery[:size]@q
            idx = np.argsort(sim)[::-1][:200]
            times.append((time.perf_counter()-start)*1000)
        samples[size] = np.quantile(times[1:],[.5,.95]).tolist()
        assert len(idx)==200
    result["exact_scan_sort_cpu_ms_p50_p95"] = samples
    result["gallery_bytes_100k"] = gallery.nbytes
    sample = banks[0]["V"][:5]
    timings = []
    for _ in range(300):
        start = time.perf_counter_ns()
        infer._l2n(sample.mean(0))
        timings.append((time.perf_counter_ns()-start)/1000)
    result["centroid_fit_5shot_us_p50_p95"] = np.quantile(timings[1:],[.5,.95]).tolist()
    for tag in MODELS:
        feats = np.load(OUT/f"features_{tag}.npz")["images"].reshape(48,32,-1)[12:]
        cross = feats[:,:16].reshape(576,-1) @ feats[:,16:].reshape(576,-1).T
        result[f"cub_{tag}_train_test_max_and_pairs_above_098"] = [float(cross.max()),int((cross>=.98).sum())]
    (OUT/"runtime_results.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
