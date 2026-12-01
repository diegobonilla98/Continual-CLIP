import hashlib
import json
from pathlib import Path

import requests


BASE_URL = "https://vrg.fel.cvut.cz/ilias_data/"
MODEL = "vit_large_patch16_siglip_384.webli"
ROOT = Path(".artifacts/ilias_author_large")
RECEIPT = ROOT / "receipt.json"
FEATURE_FILES = {
    "gallery": "features_positives.hdf5",
    "reference": "features_image_queries.hdf5",
    "text": "features_text_queries.hdf5",
    "distractor": "features_distractors_00000.hdf5",
}
ID_FILES = {"gallery": "positive_ids.txt", "reference": "image_query_ids.txt", "text": "text_query_ids.txt"}
EXPECTED_SIZES = {"features_distractors_00000.hdf5": 2136959056, "features_positives.hdf5": 10024704,
                  "features_text_queries.hdf5": 4224224}
EXPECTED_SHA256 = {
    "image_query_ids.txt": "4fd9c49c23bbdf228a1b0e1fe3cfd7f9cb0ef395ef4c00be76343927daeffdd0",
    "positive_ids.txt": "41e357647b03869b0f80319f4e2eca0c913f7b5f649eed62e61328236c101eff",
    "text_query_ids.txt": "52cfe1540b5a6278a158dcd887e99af71a42b5d0973f7d9a415b1344158e1549",
    "features_distractors_00000.hdf5": "dd55681d31dc3a183e78b18d8edcd48b290981a1760c89d386aa11b408d00ad4",
    "features_image_queries.hdf5": "f96ffb30ef77a89b5c611d004114e50130d233effead7db94350d6b18a5e1860",
    "features_positives.hdf5": "87ce2bc1eb5530ccc8590b4dd9e27b403514bdea131adf8d243fe9cdb6c50dcc",
    "features_text_queries.hdf5": "f2f2a5e65dd95f9b3c086465bb24eedda0ec81dbfe268bdb4c654c208d3e096b",
}


def acquire(session, source, path):
    scratch = path.with_suffix(path.suffix + ".part")
    candidate = path if path.is_file() else scratch
    complete_partial = (scratch.is_file() and path.name in EXPECTED_SIZES and scratch.stat().st_size == EXPECTED_SIZES[path.name])
    if candidate == scratch and not complete_partial:
        offset = scratch.stat().st_size if scratch.is_file() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with session.get(source, headers=headers, timeout=(30, 90), stream=True) as response:
            response.raise_for_status()
            has_resume = response.status_code == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
            if response.status_code != 200 and not has_resume:
                raise ValueError(f"Unexpected HTTP response for {path.name}")
            with scratch.open("ab" if has_resume else "wb") as handle:
                for block in response.iter_content(chunk_size=4*1024*1024):
                    handle.write(block)
    size = candidate.stat().st_size
    if path.name in EXPECTED_SIZES and size != EXPECTED_SIZES[path.name]:
        raise ValueError(f"Unexpected official byte count for {candidate}")
    with candidate.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != EXPECTED_SHA256[path.name]:
        raise ValueError(f"Official descriptor file differs from the pinned SHA-256: {candidate}")
    if candidate == scratch:
        scratch.replace(path)
    return {"url": source, "filename": path.name, "bytes": size, "sha256": sha}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    saved = json.loads(RECEIPT.read_text(encoding="utf-8")) if RECEIPT.is_file() else {"release_model": MODEL, "files": {}}
    sources = [(f"ids_{group}", f"image_ids/{name}", name) for group, name in ID_FILES.items()]
    sources += [(f"features_{group}", f"features/{MODEL}/{name}", name) for group, name in FEATURE_FILES.items()]
    with requests.Session() as session:
        session.headers["User-Agent"] = "FrozenConceptSearchResearch/0.1 (academic ILIAS feature audit)"
        for key, source, filename in sources:
            recorded = acquire(session, BASE_URL + source, ROOT / filename)
            if key in saved["files"] and saved["files"][key] != recorded:
                raise ValueError(f"The bytes or source changed for {filename}")
            saved["files"][key] = recorded
            pending = RECEIPT.with_suffix(".part")
            pending.write_text(json.dumps(saved, indent=2, allow_nan=False), encoding="utf-8")
            pending.replace(RECEIPT)
            print(filename, recorded["bytes"], recorded["sha256"], flush=True)


if __name__ == "__main__":
    main()
