import io
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import urlparse

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

from research.confirmation.encode import CACHE, ROOT


REVISION = "563cac1d267df127526771b0a7b65904f0fa59ab"
SOURCE = f"https://huggingface.co/datasets/rujiewu/Bongard-OpenWorld/resolve/{REVISION}"
IMAGES = CACHE / "bongard_images"
MAX_BYTES = 10 * 1024**2


def puzzles(split):
    path = CACHE / f"bongard_{split}.jsonl"
    if not path.exists():
        response = requests.get(f"{SOURCE}/{split}.jsonl", timeout=30)
        response.raise_for_status()
        path.write_bytes(response.content)
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def image_record(content):
    with Image.open(io.BytesIO(content)) as file:
        rgb = ImageOps.exif_transpose(file).convert("RGB")
    if min(rgb.size) < 48:
        return {"error": "small image"}
    h = sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    return dict(sha256=sha256(content).hexdigest(), pixel_sha256=h, size=rgb.size)


def fetch(url, locks):
    key = sha256(url.encode()).hexdigest()
    path = IMAGES / key
    parsed = urlparse(url)
    try:
        if path.exists():
            return image_record(path.read_bytes())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return {"error": "invalid URL"}
        with locks[parsed.hostname], requests.get(url, timeout=(5, 9), stream=True,
                headers={"User-Agent": "Mozilla/5.0 (compatible; academic image benchmark reproduction)"}) as response:
            if not response.ok:
                return {"error": f"http {response.status_code}"}
            if int(response.headers.get("content-length", 0)) > MAX_BYTES:
                return {"error": "too large"}
            content = bytearray()
            for chunk in response.iter_content(64 * 1024):
                content.extend(chunk)
                if len(content) > MAX_BYTES:
                    return {"error": "too large"}
        result = image_record(bytes(content))
        if "sha256" in result:
            path.write_bytes(content)
        return result
    except (requests.RequestException, OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        return {"error": type(error).__name__}


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    split = {name: puzzles(name) for name in ("val", "test")}
    urls = sorted({url for rows in split.values() for row in rows for url in row["urls"]})
    locks = {urlparse(url).hostname: BoundedSemaphore(3) for url in urls}
    with ThreadPoolExecutor(max_workers=36) as pool:
        futures = {url: pool.submit(fetch, url, locks) for url in urls}
        images = {url: future.result() for url, future in futures.items()}
    report = {}
    for name, rows in split.items():
        assert all(len(row["urls"]) == 14 for row in rows)
        report[name] = {row["uid"]: [dict(key=sha256(url.encode()).hexdigest(), **images[url])
                        for url in row["urls"]] for row in rows}
        complete = sum(all("sha256" in image for image in task) for task in report[name].values())
        print(name, complete, "of", len(rows), "complete tasks", flush=True)
    (ROOT / "bongard_availability.json").write_text(json.dumps(report, separators=(",", ":"))+"\n",
                                                     encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
