import json
from itertools import combinations

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, CLIP, encode_images, load_model_and_processor
from research.benchmark_named_product import CATALOG, DESIGNS, MEDIA_ROOT, reviewed_pool
from research.benchmark_named_product_background_swap import MASKS, foreground_mask
from research.emerging_concepts.cache import ROOT, views
from research.emerging_concepts.score import aggregate, folds, groups, outcomes
from research.partition_rules.boards import digest, save_json
from retrieval import unit


def nuisance_vectors(variants, original):
    delta = (variants - original[:, None]).reshape(-1, original.shape[-1])
    _, _, directions = np.linalg.svd(delta, full_matrices=False)
    return directions[:3]


def project(vectors, basis):
    return unit(vectors - (vectors @ basis.T) @ basis)


def comparisons(base, alternatives, support, rival, gallery_views, rng):
    originals = base[support]
    categories = alternatives[support]
    changed = nuisance_vectors(alternatives[np.r_[support, rival]], base[np.r_[support, rival]])
    random_axes = np.linalg.qr(rng.standard_normal((base.shape[-1], 3)))[0].T.astype(np.float32)
    centroid = unit(originals.mean(axis=0))
    augmented = unit(np.concatenate((originals[:, None], categories), axis=1).mean(axis=(0, 1)))
    scores = {}
    for name, gallery in gallery_views.items():
        scores[f"{name}_centroid"] = gallery @ centroid
        scores[f"{name}_augmented"] = gallery @ augmented
        scores[f"{name}_signed"] = gallery @ unit(centroid - base[rival])
        for label, basis in (("removed", changed), ("random", random_axes)):
            v = project(gallery, basis)
            center = unit(project(originals, basis).mean(axis=0))
            negative = project(base[rival], basis)
            scores[f"{name}_centroid_{label}"] = v @ center
            scores[f"{name}_signed_{label}"] = v @ unit(center - negative)
    return scores


def photometric_variants(asset):
    with Image.open(asset) as source:
        image = views(ImageOps.exif_transpose(source).convert("RGB"))[0]
    return [ImageEnhance.Brightness(image).enhance(.58), ImageEnhance.Color(image).enhance(.2),
            ImageEnhance.Contrast(image).enhance(.52)]


def staged(model, processor, manifest, original):
    files = [path for path, _ in manifest["assets"].values()]
    variant = encode_images(model, processor, [img for path in files for img in photometric_variants(path)],
                            batch_size=24).cpu().numpy().reshape(len(files), 3, -1)
    index = {key: i for i, key in enumerate(manifest["assets"])}
    rng = np.random.default_rng(57644)
    rows = []
    for case in manifest["cases"]:
        per_fold = []
        for support, rival, test, y, same, group in folds(case, index):
            scores = comparisons(original[:, 0], variant, support, rival,
                                 {"rgb": original[test, 0], "gray": original[test, 1]}, rng)
            per_fold.append({"scores": {k: outcomes(v, y, same) for k, v in scores.items()}})
        rows.append({"id": case["concept"]["id"], "wave": case["wave"], "folds": per_fold})
    primary = [r for r in rows if r["wave"] != "prospective_development"]
    cluster = groups(manifest["cases"])
    return {"primary": aggregate(primary, cluster, 0, rng),
            "same_session": aggregate(primary, cluster, 1, rng),
            "per_identity": {r["id"]: {m: float(np.mean([f["scores"][m][0] for f in r["folds"]]))
                                       for m in r["folds"][0]["scores"]} for r in rows if r["folds"]}}


def diagnostic(model, processor):
    mask_spec = json.loads(MASKS.read_bytes())
    catalog = json.loads(CATALOG.read_bytes())
    rng = np.random.default_rng(31918)
    reports = {}
    for path, _ in DESIGNS:
        design = json.loads(path.read_bytes())
        photos, pool = reviewed_pool(design, catalog, MEDIA_ROOT)
        ixs = {key: i for i, key in enumerate(photos)}
        images = []
        for key, photo in photos.items():
            spec = mask_spec["datasets"][path.name][key]
            mask = foreground_mask(photo, spec["polygon"], mask_spec["reference_size"])
            fill = Image.new("RGB", photo.size, (147, 147, 147))
            neutral = Image.composite(photo, fill, mask)
            background = Image.composite(fill, photo, mask)
            images.extend(views(image)[0] for image in (photo, neutral, background))
        vectors = encode_images(model, processor, images, batch_size=24).cpu().numpy().reshape(len(photos), 3, -1)
        positive = [ixs[p] for p in pool["positive"]]
        controls = [ixs[n] for n in pool["control"]]
        rows = []
        for test_positive in combinations(positive, 2):
            for support in combinations([p for p in positive if p not in test_positive], 4):
                for rival in controls:
                    test = [*test_positive, *(n for n in controls if n != rival)]
                    gallery = {k: vectors[test, i] for i, k in enumerate(("rgb", "foreground", "background"))}
                    labels = np.arange(len(test)) < 2
                    scores = comparisons(vectors[:, 0], vectors[:, 1:2], np.array(support), rival, gallery, rng)
                    rows.append({k: outcomes(v, labels, np.zeros((2, len(test) - 2), dtype=bool))[0]
                                 for k, v in scores.items()})
        reports[design["target"]] = {"folds": len(rows), "photos": len(photos),
                                     "design": digest(path), "mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}}
    return reports


def main():
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    result = {"manifest": digest(manifest_path), "protocol": digest(ROOT / "INTERVENTIONS.md"),
              "source": digest(ROOT / "intervene.py"), "masks": digest(MASKS), "models": {}}
    for name in CHECKPOINTS:
        tag = "clip" if name == CLIP else "siglip"
        model, processor, device = load_model_and_processor(name, local_files_only=True)
        with np.load(ROOT / f"{tag}_features.npz", allow_pickle=False) as data:
            staged_result = staged(model, processor, manifest, data["pooled"])
        diag = diagnostic(model, processor)
        result["models"][tag] = {"staged": staged_result, "masked_development": diag}
        print(tag, {k: round(v["estimate"]["point"], 3) for k, v in staged_result["primary"].items()}, flush=True)
        del model
    save_json(ROOT / "intervention_results.json", result)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
