import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw, ImageOps

from research.partition_rules.boards import digest, save_json
from research.scan_product_candidates import USER_AGENT


ROOT = Path(__file__).resolve().parent
LOCAL = Path("D:/hf/visual_hypotheses_controller")
ARCHIVE = Path("D:/hf/prospective_controller_discovery")
FILES = (
    ("matt", "Nintendo Switch 2 - 54432490846.jpg", "matt beat", "2025-04-05", "CC BY 2.0"),
    ("kyu", "Nintendo Switch 2 Pro Controller.jpg", "Kyu3a", "2025-07-04", "CC BY-SA 4.0"),
    ("leo", "Nintendo Switch 2.jpg", "Leohideki86", "2025-07-26", "CC BY-SA 4.0"),
    ("retail_front", "Switch 2 Pro Controller.jpg", "茅野ふたば", "2026-11-09", "CC BY-SA 4.0"),
    ("retail_rear", "Switch 2 Pro Controller rear.jpg", "茅野ふたば", "2026-11-09", "CC BY-SA 4.0"),
    ("evan_front", "Nintendo-Switch-Pro-Controller-FL.jpg", "Evan-Amos", "2017-06-19", "Public domain"),
    ("evan_rear", "Nintendo-Switch-Pro-Controller-BR.jpg", "Evan-Amos", "2017-06-19", "Public domain"),
    ("tim", "Nintendo.Swtich.Pro.Controller.Black.jpg", "Tim Whitehouse", "2024-04-05", "CC0 1.0"),
    ("taurus", "Nintendo Switch Pro Controller Zelda.jpg", "TaurusEmerald", "2025-06-28", "CC BY-SA 4.0"),
)


def sources():
    movies = json.loads((ARCHIVE / "Nintendo Switch 2 Pro Controller.json").read_bytes())["files"]
    calculated = [(f"video{i}", r["title"].removeprefix("File:"), r["artist"], r["declared_capture"], r["license"])
                  for i, r in enumerate(movies) if "vlcsnap" in r["title"] and i in (3, 5, 8, 11, 14, 17, 20)]
    return [*FILES, *calculated]


def acquire(record):
    key, name, author, captured, license = record
    title = name.replace(" ", "_")
    hashed = hashlib.md5(title.encode()).hexdigest()
    encoded = quote(title)
    original = f"https://upload.wikimedia.org/wikipedia/commons/{hashed[0]}/{hashed[:2]}/{encoded}"
    thumb = f"https://thumb.wikimedia.org/wikipedia/commons/thumb/{hashed[0]}/{hashed[:2]}/{encoded}/1280px-{encoded}"
    dest = LOCAL / (key + ".img")
    receipt = LOCAL / (key + ".url")
    if not receipt.exists():
        for uri in (thumb, original):
            res = requests.get(uri, headers={"User-Agent": USER_AGENT}, timeout=18)
            if res.ok and res.headers.get("Content-Type", "").startswith("image/"):
                with Image.open(io.BytesIO(res.content)) as photo:
                    photo.verify()
                dest.write_bytes(res.content)
                receipt.write_text(uri, encoding="utf-8")
                break
    page = f"https://commons.wikimedia.org/wiki/File:{encoded}"
    if not receipt.exists():
        return {"id": key, "unavailable": True, "page": page}
    return {"id": key, "path": str(dest), "sha256": digest(dest), "source": receipt.read_text(encoding="utf-8"),
            "page": page, "author": author, "date": captured, "license": license}


def main():
    LOCAL.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as threads:
        rows = list(threads.map(acquire, sources()))
    save_json(LOCAL / "screened.json", rows)
    contact = Image.new("RGB", (880, 194 * ((len(rows) + 3) // 4)), "white")
    text = ImageDraw.Draw(contact)
    for i, row in enumerate(rows):
        x, y = 220 * (i % 4), 194 * (i // 4)
        if "path" in row:
            with Image.open(row["path"]) as source:
                contact.paste(ImageOps.pad(ImageOps.exif_transpose(source).convert("RGB"), (220, 166), color="white"), (x, y))
        text.text((x + 5, y + 168), row["id"], fill="black")
    contact.save(LOCAL / "contact.jpg")


if __name__ == "__main__":
    main()
