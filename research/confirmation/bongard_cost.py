import json
import os
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

from encoder_utils import SIGLIP, encode_images, load_model_and_processor
from research.confirmation.banks import BASE_LAMBDA, fitted
from research.confirmation.bongard import IMAGES, bank, views
from research.confirmation.encode import CACHE, ROOT
from research.final_study.experiment import softmax


def enroll(support, signs):
    kernels, _ = bank(support)
    eyes = np.broadcast_to(np.eye(len(signs)), kernels.shape)
    inverse = np.linalg.solve(kernels.astype(np.float64)+BASE_LAMBDA*eyes, eyes)
    coefficients = inverse @ signs
    loo = signs - coefficients / np.diagonal(inverse, axis1=1,axis2=2)
    weights = softmax(-np.logaddexp(0.,-4*signs*loo).sum(axis=1))
    return coefficients, weights


def lookup(keys, model, processor, device):
    start = time.perf_counter()
    images = [view for key in keys for view in views((IMAGES / key).read_bytes())]
    decoded = time.perf_counter()
    features = encode_images(model,processor,images,device=device,batch_size=48).cpu().numpy()
    return features.reshape(len(keys),5,-1), np.array([decoded-start,time.perf_counter()-decoded])


def trial(task, model, processor, device, destination):
    support_keys = task["positive"]+task["negative"]
    n = len(support_keys)
    signs = np.r_[np.ones(n//2),-np.ones(n//2)]
    support, timing_support = lookup(support_keys,model,processor,device)
    start = time.perf_counter()
    alpha, weights = enroll(support,signs)
    enrolled = time.perf_counter()
    with destination.open("wb") as stream:
        np.savez(stream,support=support,alpha=alpha,weights=weights)
        stream.flush()
        os.fsync(stream.fileno())
    saved = time.perf_counter()
    with np.load(destination) as state:
        re_support, alpha, weights = state["support"], state["alpha"], state["weights"]
    restored = time.perf_counter()
    query, timing_query = lookup(task["query"],model,processor,device)
    start_scoring = time.perf_counter()
    kernels, _ = bank(np.concatenate((re_support,query)))
    predictions = np.einsum("mqs,ms->mq",kernels[:, n:,:n],alpha)
    value = weights @ predictions
    scored = time.perf_counter()
    reference, matched = fitted(kernels,signs)
    assert np.allclose(reference @ matched,value,atol=1e-6)
    return dict(id=task["id"], shots=n//2, bytes=destination.stat().st_size,
                support_decode_seconds=timing_support[0],support_encode_seconds=timing_support[1],
                fit_seconds=enrolled-start,persist_seconds=saved-enrolled,restore_seconds=restored-saved,
                query_decode_seconds=timing_query[0],query_encode_seconds=timing_query[1],
                score_seconds=scored-start_scoring,
                enrollment_seconds=timing_support.sum()+saved-start)


def main():
    source = json.loads((ROOT / "bongard_results.json").read_bytes())["tasks"]["test"]
    rng = np.random.default_rng(945)
    tasks = [source[i] for i in rng.permutation(len(source))[:28]]
    model, processor, device = load_model_and_processor(SIGLIP)
    if device.type == "cuda":
        model.half()
    with tempfile.TemporaryDirectory(dir=CACHE) as scratch:
        path = CACHE / scratch / "program.npz"
        warmup = trial(tasks[0],model,processor,device,path)
        timings = [trial(task,model,processor,device,path) for task in tasks]
    summary = {k:np.quantile([r[k] for r in timings],[.5,.95]).tolist() for k in timings[0] if k!="id"}
    out = dict(device=str(device),timings=timings,warmup=warmup,median_p95=summary)
    (ROOT / "bongard_cost.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(summary)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
