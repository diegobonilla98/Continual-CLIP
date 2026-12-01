import io
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

from research.assemble_prospective_study import WAVES
from research.build_named_product_review import write_prepared_record
from research.bundle_prospective_review import load_waves
from research.cohort_review import canonical_json, digest, file_sha256, safe_media_path
from research.public_photo_wave import load_original
from research.scan_product_candidates import USER_AGENT
from research.validate_cohort import require


OUTPUT_DIRECTORY = Path("research")
SOURCE_SCREEN = Path("research/galaxy_s25_ultra_source_screen.json")
SOURCE_CACHE = Path("D:/hf/prospective_overlap_sources")
MAX_EDGE = 960
MAX_FEATURES = 384
MATCH_RATIO = 0.75
REPROJECTION_PIXELS = 3.0
MIN_INLIERS = 12
MIN_INLIER_FRACTION = 0.30
MIN_HULL_FRACTION = 0.015
MIN_CORRELATION = 0.87
WORKERS = 4


class Photo(NamedTuple):
    wave: str
    id: str
    group: str
    partition: str
    role: str
    path: Path
    sha256: str


class Features(NamedTuple):
    pixels: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None


def features(image):
    gray = image.convert("L")
    gray.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    keys, descriptors = cv2.SIFT_create(nfeatures=MAX_FEATURES).detectAndCompute(pixels, None)
    return Features(pixels, np.float32([key.pt for key in keys]), descriptors)


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def coverage(points, pixels):
    return cv2.contourArea(cv2.convexHull(points)) / pixels.size


def aligned_correlation(source, target, transform, target_points):
    width, height = target.shape[::-1]
    left, top, rect_width, rect_height = cv2.boundingRect(target_points)
    region = np.s_[max(0, top - 8):min(height, top + rect_height + 8),
                   max(0, left - 8):min(width, left + rect_width + 8)]
    warped = cv2.warpAffine(source, transform, (width, height))[region]
    footprint = cv2.warpAffine(np.ones_like(source), transform, (width, height), flags=cv2.INTER_NEAREST)[region]
    mask = footprint.astype(bool)
    x, y = warped[mask].astype(np.float64), target[region][mask].astype(np.float64)
    if len(x) < 100:
        return None
    x -= x.mean()
    y -= y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x @ y) / denominator) if denominator else None


def register(source, target):
    if source.descriptors is None or target.descriptors is None or len(target.descriptors) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(source.descriptors, target.descriptors, k=2)
    matches = [best for best, alternate in pairs if best.distance < MATCH_RATIO * alternate.distance]
    if len(matches) < MIN_INLIERS:
        return None
    source_points = source.points[[match.queryIdx for match in matches]]
    target_points = target.points[[match.trainIdx for match in matches]]
    transform, accepted = cv2.estimateAffinePartial2D(source_points, target_points, method=cv2.RANSAC,
                                                      ransacReprojThreshold=REPROJECTION_PIXELS)
    if transform is None:
        return None
    inlier = accepted.ravel().astype(bool)
    inliers = int(inlier.sum())
    fraction = inliers / len(matches)
    if inliers < MIN_INLIERS or fraction < MIN_INLIER_FRACTION:
        return None
    source_hull = coverage(source_points[inlier], source.pixels)
    target_hull = coverage(target_points[inlier], target.pixels)
    if min(source_hull, target_hull) < MIN_HULL_FRACTION:
        return None
    correlation = aligned_correlation(source.pixels, target.pixels, transform, target_points[inlier])
    return {"match_count": len(matches), "inliers": inliers, "inlier_fraction": fraction,
            "source_hull_fraction": source_hull, "target_hull_fraction": target_hull,
            "luminance_correlation": correlation, "source_to_target": transform.tolist(),
            "flagged": correlation is not None and correlation >= MIN_CORRELATION}


def compare(first, second):
    direct = register(first, second)
    if direct is not None and direct["flagged"]:
        return {**direct, "direction": "first_to_second"}
    reverse = register(second, first)
    if reverse is not None and (reverse["flagged"] or direct is None):
        return {**reverse, "direction": "second_to_first"}
    return None if direct is None else {**direct, "direction": "first_to_second"}


def jpeg_crop(image):
    pixels = image.crop((image.width // 8, image.height // 6, 7 * image.width // 8, 5 * image.height // 6))
    pixels.thumbnail((480, 480), Image.Resampling.LANCZOS)
    data = io.BytesIO()
    pixels.save(data, format="JPEG", quality=45)
    data.seek(0)
    with Image.open(data) as decoded:
        return decoded.convert("RGB")


def calibration(waves, photos, encoded):
    case = next(row for row in json.loads(SOURCE_SCREEN.read_bytes())["excluded"] if "earlier_capture" in row)
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        older, newer = [load_original(session, row["media_url"], row["sha256"], SOURCE_CACHE)
                        for row in (case["earlier_capture"], case["source"])]
    known = compare(features(read_image(older)), features(read_image(newer)))
    trials = [{"control": "known Galaxy review reuse", "expected_flag": True,
               "sources": [file_sha256(older), file_sha256(newer)], "registration": known}]
    _, media, development = next(wave for wave in waves if wave[2]["study_stage"] == "development_review")
    for concept in development["concepts"]:
        row = min((row for row in development["support"] if concept["id"] in row["concepts"]), key=lambda row: row["id"])
        image = read_image(safe_media_path(media, row["path"]))
        trials.append({"control": "crop, downsample and JPEG", "expected_flag": True, "sources": [row["id"]],
                       "registration": compare(features(image), features(jpeg_crop(image)))})
    for groups in (("kyu3a-kasugai-iphone-retail-20250919", "azuresaturn-iphone-retail-20251223"),
                   ("kskhh-s25-ultra-20250713", "alvis-jean-s25-ultra-20250208")):
        selected = [next(photo for photo in photos if photo.group == group) for group in groups]
        trials.append({"control": "separately sourced photos of the same model", "expected_flag": False,
                       "sources": [photo.id for photo in selected],
                       "registration": compare(*(encoded[photo] for photo in selected))})
    for trial in trials:
        trial["passed"] = bool((trial["registration"] or {}).get("flagged")) == trial["expected_flag"]
    return trials


def reference(photo):
    return {key: getattr(photo, key) for key in ("wave", "id", "group", "partition", "role", "sha256")}


def main():
    cv2.setNumThreads(1)
    waves = load_waves(WAVES)
    photos = [Photo(locked.parent.name, row["id"], row["group"], row["partition"], role,
                    safe_media_path(media, row["path"]), row["sha256"])
              for locked, media, design in waves for role in ("support", "gallery") for row in design[role]]
    for photo in photos:
        require(file_sha256(photo.path) == photo.sha256, f"Frozen bytes changed for {photo.id}")
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        encoded = dict(zip(photos, executor.map(lambda photo: features(read_image(photo.path)), photos)))
        trials = calibration(waves, photos, encoded)
        for trial in trials:
            print(trial["control"], trial["sources"], trial["passed"], flush=True)
        require(all(trial["passed"] for trial in trials), "Overlap detector did not pass the calibration controls")
        pairs = [(first, second) for first, second in combinations(photos, 2)
                 if (first.partition, first.role) != (second.partition, second.role)]
        print(f"Checking {len(pairs)} cross-role or cross-partition pairs", flush=True)
        results = []
        for pair, match in zip(pairs, executor.map(lambda pair: compare(encoded[pair[0]], encoded[pair[1]]), pairs)):
            if match is not None:
                results.append({"first": reference(pair[0]), "second": reference(pair[1]), **match})
    report = {"schema": 1, "engine": {"opencv": cv2.__version__, "pillow": Image.__version__, "numpy": np.__version__},
              "settings": {"max_edge": MAX_EDGE, "max_features": MAX_FEATURES, "match_ratio": MATCH_RATIO,
                           "reprojection_pixels": REPROJECTION_PIXELS, "min_inliers": MIN_INLIERS,
                           "min_inlier_fraction": MIN_INLIER_FRACTION, "min_hull_fraction": MIN_HULL_FRACTION,
                           "min_luminance_correlation": MIN_CORRELATION},
              "waves": {locked.parent.name: digest(design) for locked, _, design in waves},
              "image_count": len(photos), "pair_count": len(pairs), "controls": trials,
              "registrations": results, "flagged_count": sum(row["flagged"] for row in results)}
    output = OUTPUT_DIRECTORY / f"prospective_photo_overlap-{digest(report)[:16]}.json"
    write_prepared_record(output, canonical_json(report))
    print(f"{len(results)} geometric registrations and {report['flagged_count']} candidate overlaps", flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()
