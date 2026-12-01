import hashlib
import io
import json
import platform
import tarfile
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import psutil
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from device_index import DeviceIndex
from encoder_utils import CHECKPOINTS, embedding_space, encode_images, load_model_and_processor
from research.benchmark_ilias import make_partitions
from research.benchmark_ilias_alias_stream import alias, alias_prompt, load_bank
from research.benchmark_ilias_scale import cached_common_prefix
from research.cache_ilias import DATASET, FILES, MANIFEST, REVISION, feature_path
from research.cache_ilias_distractors import CACHE, feature_chunk_path, load_state
from retrieval import Asset, ConceptStore, Gallery, SearchEngine


OUTPUT = Path(__file__).resolve().parent / "ilias_end_to_end.json"
QUERY_COUNT = 48
QUERY_REPEATS = 5
IMAGE_QUERIES = 20
REGISTRATIONS = 40
TOP_K = 100
MEDIA_RESULTS = 8
WEIGHT = .25


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def quantiles(values):
    return np.quantile(values, [.50, .95]).tolist()


def source_photo(archive, identifier):
    binary = archive.extractfile(archive.getmember(identifier)).read()
    with Image.open(io.BytesIO(binary)) as picture:
        return ImageOps.exif_transpose(picture).convert("RGB")


def gallery_assets(manifest, chunks):
    sources = {row["sha256"]: ("core", row["id"]) for row in manifest["gallery"]}
    assets = [Asset(item["sha256"], item["sha256"], item["id"]) for item in manifest["gallery"]]
    for chunk in chunks:
        for image in chunk["items"]:
            key = image["sha256"]
            if key in sources:
                raise ValueError("Duplicate photo in the pinned search workload")
            sources[key] = (chunk["sample"], image["name"])
            assets.append(Asset(key, key, image["name"]))
    return tuple(assets), sources


def measure_search(engine, model, processor, device_index, order, image_queries, get_media):
    latency = {key: [] for key in ("gpu_text_base", "gpu_text_blend", "gpu_text_placebo_first", "gpu_text_placebo_second",
                                  "cpu_text_blend", "gpu_image", "top8_local_media", "gpu_text_blend_with_top8_local_media")}
    agreements = []
    equal_order = []
    rng = np.random.default_rng(357)
    schedule = np.concatenate([rng.permutation(order) for _ in range(QUERY_REPEATS)])
    placebo_first = rng.permutation(np.arange(len(schedule))) < len(schedule)//2
    base_first = rng.permutation(np.arange(len(schedule))) < len(schedule)//2
    for index, number in enumerate(schedule):
        text = alias_prompt(alias(number))
        pair = (("base", "gpu_text_base"), ("blend", "gpu_text_blend"))
        if not base_first[index]:
            pair = pair[::-1]
        placebo = (("base", "gpu_text_placebo_first"), ("base", "gpu_text_placebo_second"))
        order_modes = (*placebo, *pair) if placebo_first[index] else (*pair, *placebo)
        gpu_blend = None
        for mode, label in order_modes:
            started = time.perf_counter()
            response = engine.search(model, processor, text=text, method=mode, top_k=TOP_K, weight=WEIGHT, index=device_index)
            latency[label].append(elapsed(started))
            if mode == "blend":
                if response.routed != (alias(number),):
                    raise ValueError("Timing query must activate its real enrollment")
                gpu_blend = [asset.id for asset, _ in response.hits]
        started = time.perf_counter()
        media_hits = engine.search(model, processor, text=text, method="blend", top_k=TOP_K, weight=WEIGHT, index=device_index)
        media_started = time.perf_counter()
        for asset, _ in media_hits.hits[:MEDIA_RESULTS]:
            get_media(asset.id)
        latency["top8_local_media"].append(elapsed(media_started))
        latency["gpu_text_blend_with_top8_local_media"].append(elapsed(started))
        started = time.perf_counter()
        cpu_blend = [asset.id for asset, _ in engine.search(model, processor, text=text, method="blend", weight=WEIGHT, top_k=TOP_K).hits]
        latency["cpu_text_blend"].append(elapsed(started))
        agreements.append(len(set(cpu_blend) & set(gpu_blend)) / TOP_K)
        equal_order.append(cpu_blend == gpu_blend)
    for picture in image_queries:
        started = time.perf_counter()
        engine.search(model, processor, image=picture, method="base", top_k=TOP_K, index=device_index)
        latency["gpu_image"].append(elapsed(started))
    base = np.array(latency["gpu_text_base"])
    blend = np.array(latency["gpu_text_blend"])
    first = np.array(latency["gpu_text_placebo_first"])
    second = np.array(latency["gpu_text_placebo_second"])
    return {"per_call_ms": latency, "p50_p95_ms": {name:quantiles(values) for name, values in latency.items()},
            "paired_added_blend_p50_p95_ms": quantiles(blend-base), "paired_relative_added_blend_p50_p95": quantiles((blend-base)/base),
            "paired_base_control_p50_p95_ms": quantiles(second-first), "paired_relative_base_control_p50_p95": quantiles((second-first)/first),
            "text_query_schedule":schedule.tolist(),
            "base_first":base_first.tolist(), "placebo_first":placebo_first.tolist(),
            "top100_mean_set_agreement": float(np.mean(agreements)), "top100_exact_order_fraction": float(np.mean(equal_order))}


def measure_registration(store, path, manifest, canonical, available, model, processor, supports, gallery, order):
    before = path.stat().st_size
    profile = {name: [] for name in ("archive_image_decode", "image_encoder", "sqlite", "total")}
    for number in order:
        stem = f"latencytrial{number}"
        positive = manifest["support"][canonical[number]]
        examples = [positive, *[manifest["gallery"][i] for i in available[number][:4]]]
        assets = [Asset(r["sha256"], r["sha256"], r["id"]) for r in examples]
        started = time.perf_counter()
        images = [source_photo(supports, positive["id"]), *[source_photo(gallery, r["id"]) for r in examples[1:]]]
        profile["archive_image_decode"].append(elapsed(started))
        phase = time.perf_counter()
        features = encode_images(model, processor, images).cpu().numpy()
        profile["image_encoder"].append(elapsed(phase))
        phase = time.perf_counter()
        store.register(stem, (), "", assets, features)
        profile["sqlite"].append(elapsed(phase))
        profile["total"].append(elapsed(started))
    return {"images_per_registration": 5, "queries": len(order), "per_call_ms": profile, "p50_p95_ms": {k:quantiles(v) for k,v in profile.items()},
            "marginal_SQLite_bytes_per_new_concept": (path.stat().st_size-before)/len(order)}


def main():
    core = MANIFEST.read_bytes()
    fingerprint = hashlib.sha256(core).hexdigest()
    manifest = json.loads(core)
    state = load_state(fingerprint)
    chunks = cached_common_prefix(state)
    if not chunks:
        raise ValueError("A real semantic workload needs shared encoded distractor chunks")
    canonical, available, _, _, _ = make_partitions(manifest)
    assets, sources = gallery_assets(manifest, chunks)
    rng = np.random.default_rng(91)
    order = rng.choice(len(canonical), size=QUERY_COUNT, replace=False).tolist()
    unique = [i for i, rows in enumerate(available) if len({manifest["gallery"][j]["sha256"] for j in rows[:4]})==4]
    registration_order = rng.choice(unique, size=REGISTRATIONS, replace=False).tolist()
    paths = {key:hf_hub_download(DATASET, filename=FILES[key], revision=REVISION, repo_type="dataset", local_files_only=True)
             for key in ("support", "gallery")}
    report = {"core_sha256": fingerprint, "catalog_items":len(assets), "distractor_images":len(assets)-len(manifest["gallery"]),
              "chunks":[record["sample_sha256"] for record in chunks], "enrolled_identities": len(canonical),
              "distinct_text_queries":len(order),"text_query_repeats":QUERY_REPEATS,
              "image_queries": min(IMAGE_QUERIES,len(order)), "k":TOP_K,
              "gpu":torch.cuda.get_device_name(), "physical_cpu_count":psutil.cpu_count(logical=False), "cpu_blas_threads":1,
              "host_cpu":platform.processor(), "operating_system":platform.platform(),
              "media_scope":"local tar random access plus RGB decode for first eight blend hits", "models": {}}
    with ExitStack() as handles, tempfile.TemporaryDirectory(dir=CACHE) as directory:
        reference_archive = handles.enter_context(tarfile.open(paths["support"]))
        archives = {"core": handles.enter_context(tarfile.open(paths["gallery"]))}
        archives.update((record["sample"], handles.enter_context(tarfile.open(CACHE / record["sample"]))) for record in chunks)
        for archive in [reference_archive, *archives.values()]:
            archive.getmembers()

        def get_media(key):
            source, identifier = sources[key]
            return source_photo(archives[source], identifier)

        pictures = [source_photo(reference_archive, manifest["support"][canonical[i]]["id"]) for i in order[:IMAGE_QUERIES]]
        for pos, name in enumerate(CHECKPOINTS):
            with np.load(feature_path(name,fingerprint),allow_pickle=False) as stored:
                data = dict(stored)
            vectors = [data["gallery"], *[np.load(feature_chunk_path(name, record), allow_pickle=False, mmap_mode="r") for record in chunks]]
            gallery = Gallery(embedding_space(name), assets, np.concatenate(vectors))
            database = Path(directory)/f"latency-{pos}.sqlite3"
            bank, store_stats = load_bank(database, gallery.space, data, manifest, canonical)
            model, processor, _ = load_model_and_processor(name, local_files_only=True)
            setup = time.perf_counter()
            search = SearchEngine(gallery, bank)
            route_setup = elapsed(setup)
            torch.cuda.reset_peak_memory_stats()
            setup = time.perf_counter()
            index = DeviceIndex(gallery)
            torch.cuda.synchronize()
            upload = elapsed(setup)
            for i in order[:4]:
                search.search(model, processor, text=alias_prompt(alias(i)), top_k=TOP_K, index=index)
                search.search(model, processor, text=alias_prompt(alias(i)), top_k=TOP_K)
            search.search(model, processor, image=pictures[0], top_k=TOP_K, index=index)
            latency = measure_search(search, model, processor, index, order, pictures, get_media)
            report["models"][name] = {"space":gallery.space, "one_shot_bank":store_stats, "search":latency,
                                      "search_engine_setup_ms": route_setup, "gallery_cuda_upload_ms": upload,
                                      "cuda_gallery_bytes": index.vectors.numel()*index.vectors.element_size(),
                                      "cuda_peak_allocated_bytes_model_and_catalog":torch.cuda.max_memory_allocated(),
                                      "process_rss_bytes_after_search":psutil.Process().memory_info().rss}
            del index, search
            registration = measure_registration(ConceptStore(database, gallery.space), database, manifest, canonical, available,
                                                model, processor, reference_archive, archives["core"], registration_order)
            report["models"][name]["five_shot_registration"] = registration
            print(name, "search", latency["p50_p95_ms"], "registration", registration["p50_p95_ms"], flush=True)
            del model, gallery
            torch.cuda.empty_cache()
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
