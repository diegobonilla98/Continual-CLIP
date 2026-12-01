import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw, ImageOps

from research.emerging_concepts.cache import ROOT
from research.partition_rules.boards import digest, save_json
from research.scan_product_candidates import USER_AGENT


SOURCE_DIR = Path("D:/hf/emerging_concepts_bus_reserve")
SOURCES = (
    ("Arriva London ED151 at Waltham Forest Town Hall.jpg", "ThatNorthLondoner", "2026-09-07", "ED151", "BYD BD11", "by-sa/4.0", "waltham"),
    ("LF26KUB(EBD172)SL7-BYD-BD11 Heathrow-Eastern-Perimeter-Road.jpg", "JCSigma2000", "2026-10-22", "LF26KUB", "BYD BD11", "by-sa/4.0", "heathrow"),
    ("Metroline London - BDE3326 - Route 7.jpg", "Aubrey", "2026-10-11", "LF26GLG", "BYD BD11", "by/4.0", "oxford"),
    ("First Bus London - BCE47019 - Route 94.jpg", "Aubrey", "2026-10-11", "LB69JPV", "ADL Enviro400EV", "by-sa/4.0", "oxford"),
    ("Stagecoach E400EV 80426 Woolwich.jpg", "Arem Seven", "2026-08-15", "80426", "ADL Enviro400EV", "zero/1.0", "woolwich"),
    ("Metroline London - VMDE2751 - Driver Training.jpg", "Aubrey", "2026-11-02", "LJ24ZKX", "Volvo BZL", "by/4.0", "chiswick"),
)


def obtain(record):
    name, author, captured, unit, model, license_path, group = record
    title = name.replace(" ", "_")
    key = hashlib.md5(title.encode()).hexdigest()
    original = f"https://upload.wikimedia.org/wikipedia/commons/{key[0]}/{key[:2]}/{quote(title)}"
    local = SOURCE_DIR / f"{unit}.jpg"
    media = original
    if unit in ("ED151", "LJ24ZKX"):
        encoded = quote(title)
        media = f"https://thumb.wikimedia.org/wikipedia/commons/thumb/{key[0]}/{key[:2]}/{encoded}/1280px-{encoded}"
    if not local.exists():
        response = requests.get(media, timeout=30, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        with Image.open(io.BytesIO(response.content)) as source:
            source.verify()
        local.write_bytes(response.content)
    return {"path": str(local), "sha256": digest(local), "author": author, "captured": captured, "unit": unit,
            "model": model, "group": group, "url": f"https://commons.wikimedia.org/wiki/File:{quote(title)}", "media_url": media,
            "license": f"https://creativecommons.org/{'publicdomain/' if license_path.startswith('zero') else 'licenses/'}{license_path}/"}


def main():
    SOURCE_DIR.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows = list(executor.map(obtain, SOURCES))
    save_json(ROOT / "bus_sources.json", rows)
    contact = Image.new("RGB", (960, 560), "white")
    draw = ImageDraw.Draw(contact)
    for i, row in enumerate(rows):
        x, y = 320 * (i % 3), 280 * (i // 3)
        with Image.open(row["path"]) as source:
            photo = ImageOps.pad(ImageOps.exif_transpose(source).convert("RGB"), (320, 250), color="white")
        contact.paste(photo, (x, y))
        draw.text((x + 8, y + 252), f"{row['unit']} - {row['model']}", fill="black")
    contact.save(SOURCE_DIR / "source-contact.jpg")


if __name__ == "__main__":
    main()
