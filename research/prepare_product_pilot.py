import json
import re
import shutil
import time
from pathlib import Path

import requests

from research.build_product_inbox_board import build_board
from research.cohort_review import file_sha256, safe_media_path
from research.prepare_product_inbox import INVENTORY, OUT, REQUEST_SECONDS, candidate_files, capture_candidates, diverse_capture_order, fetch_candidate, save_inbox
from research.scan_product_candidates import USER_AGENT, parse_capture
from research.validate_cohort import require


OUTPUT = Path("D:/hf/new_product_pilot_review")
CATALOG = INVENTORY.with_name("product_pilot_inbox.json")
METADATA = INVENTORY.with_name("commons_pilot_candidates.json")
VEHICLE_METADATA = INVENTORY.with_name("commons_vehicle_pilot_candidates.json")
TARGETS = {
    "Nintendo Switch 2": {
        "controls": ["Nintendo Switch (original)", "Nintendo Switch OLED"],
        "sources": ["Nintendo Switch 2 Console"],
        "title": r"nintendo[ -]switch[ -]2\b",
    },
    "MacBook Neo": {
        "controls": ["MacBook Air M2", "MacBook Air M3", "MacBook Air M4", "MacBook Air M5"],
        "sources": [],
        "title": r"macbook[ -]neo\b",
    },
    "Samsung Galaxy S25 Ultra": {
        "controls": ["Samsung Galaxy S24 Ultra", "Samsung Galaxy S23 Ultra"],
        "sources": [],
        "title": r"\bs25[ -](?:ultra\b|울트라)",
    },
    "iPhone 17 Pro": {
        "controls": ["iPhone 16 Pro series", "iPhone 17 Pro Max"],
        "sources": ["iPhone 17 Pro"],
        "title": r"iphone[ -]17[ -]pro\b",
        "exclude": r"pro max|\b17 launch\b|\bair\b",
        "scope": "Production 6.3-inch iPhone 17 Pro exterior. Exclude the Pro Max, Air and standard 17. Require reliable identification of the exact size variant for provenance. Grade a photo with insufficient visual evidence of the requested model as ambiguous.",
    },
    "Škoda Elroq": {
        "controls": ["Škoda Enyaq (original)", "Škoda Enyaq (2025 facelift)"],
        "sources": [],
        "title": r"\belroq\b|auto 2025, zurich|hofer herbstmarkt",
        "exclude": r"trunk",
    },
    "Hyundai Ioniq 9": {
        "controls": ["Kia EV9", "Hyundai Ioniq 5"],
        "sources": [],
        "title": r"\bioniq[ -]9\b",
    },
}
CONTROLS = {
    "Nintendo Switch (original)": {
        "id": "nintendo-switch-original", "family": "console", "date": "2017-03-03",
        "evidence_url": "https://press.nintendo.com/CompanyHistory",
        "scope": "Original full-size Nintendo Switch body. Exclude Lite, OLED and Switch 2.",
        "sources": ["Nintendo Switch Console"], "title": r"nintendo[ -]switch\b", "exclude": r"\bswitch[ -](?:2|lite|oled)\b|cartridge slot",
    },
    "Nintendo Switch OLED": {
        "id": "nintendo-switch-oled", "family": "console", "date": "2021-10-08",
        "evidence_url": "https://en-americas-support.nintendo.com/app/answers/detail/a_id/55834/p/989/c/286",
        "scope": "Nintendo Switch OLED console body, including color variants. Exclude the original model and Switch 2.",
        "sources": ["Nintendo Switch OLED Model"], "title": r"oled", "exclude": r"steam deck",
    },
    "MacBook Air M2": {
        "id": "macbook-air-m2", "family": "consumer laptop", "date": "2022-06-06",
        "evidence_url": "https://www.apple.com/newsroom/2022/06/apple-unveils-all-new-macbook-air-supercharged-by-the-new-m2-chip/",
        "scope": "MacBook Air with M2 across sizes. Verify the generation from source provenance if the exterior is shared.",
        "sources": ["MacBook Air M2"], "title": r"macbook[ -]air\b",
    },
    "MacBook Air M4": {
        "id": "macbook-air-m4", "family": "consumer laptop", "date": "2025-03-05",
        "evidence_url": "https://www.apple.com/newsroom/2025/03/apple-introduces-the-new-macbook-air-with-the-m4-chip-and-a-sky-blue-color/",
        "scope": "MacBook Air with M4 across sizes. Verify the generation from source provenance if the exterior is shared.",
        "sources": ["MacBook Air M4"], "title": r"macbook[ -]air\b",
    },
    "MacBook Air M3": {
        "id": "macbook-air-m3", "family": "consumer laptop", "date": "2024-03-04",
        "evidence_url": "https://www.apple.com/newsroom/2024/03/apple-unveils-the-new-13-and-15-inch-macbook-air-with-the-powerful-m3-chip/",
        "scope": "MacBook Air with M3 across sizes. Verify that the laptop body is visible and the source supports the generation.",
        "sources": ["MacBook Air M3"], "title": r"^file:hardware pxl 20240701 181416002",
    },
    "MacBook Air M5": {
        "id": "macbook-air-m5", "family": "consumer laptop", "date": "2026-03-03",
        "evidence_url": "https://www.apple.com/newsroom/2026/03/apple-introduces-the-new-macbook-air-with-m5/",
        "scope": "MacBook Air with M5 across sizes. Verify the generation from source provenance if the exterior is shared.",
        "sources": ["MacBook Air M5"], "title": r"macbook[ -]air\b",
    },
    "Samsung Galaxy S24 Ultra": {
        "id": "galaxy-s24-ultra", "family": "smartphone", "date": "2024-01-17",
        "evidence_url": "https://news.samsung.com/us/enter-new-era-of-mobile-ai-samsung-galaxy-s24-series/",
        "scope": "Production Galaxy S24 Ultra exterior. Exclude the S24, S24+ and S25 Ultra.",
        "sources": ["Samsung Galaxy S24 Ultra"], "title": r"s24[ -]ultra\b",
    },
    "Samsung Galaxy S23 Ultra": {
        "id": "galaxy-s23-ultra", "family": "smartphone", "date": "2023-02-01",
        "evidence_url": "https://news.samsung.com/us/samsung-new-galaxy-s23-series-take-passions-further-designed-premium-experience-today-beyond-unpacked-2023/",
        "scope": "Production Galaxy S23 Ultra exterior. Exclude other Galaxy models.",
        "sources": ["Samsung Galaxy S23 Ultra"], "title": r"\bs\s?23[ -]ultra\b",
    },
    "iPhone 16 Pro series": {
        "id": "iphone-16-pro-series", "family": "smartphone", "date": "2024-09-09",
        "evidence_url": "https://www.apple.com/newsroom/2024/09/apple-debuts-iphone-16-pro-and-iphone-16-pro-max/",
        "scope": "iPhone 16 Pro or iPhone 16 Pro Max exterior. Exclude the standard 16 and the 17 series.",
        "sources": ["iPhone 16 Pro"], "title": r"iphone[ -]16[ -]pro\b",
    },
    "iPhone 17 Pro Max": {
        "id": "iphone-17-pro-max", "family": "smartphone", "date": "2025-09-09",
        "evidence_url": "https://www.apple.com/newsroom/2025/09/apple-unveils-iphone-17-pro-and-iphone-17-pro-max/",
        "scope": "Production 6.9-inch iPhone 17 Pro Max exterior with source evidence for the Max variant.",
        "sources": ["iPhone 17 Pro Max"], "title": r"iphone[ -]17[ -]pro[ -]max\b",
    },
    "Škoda Enyaq (original)": {
        "id": "skoda-enyaq-original", "family": "electric SUV", "date": "2020-09-01",
        "evidence_url": "https://www.skoda-storyboard.com/en/press-kits/enyaq-world-premiere/skoda-enyaq-iv-emotive-efficient-and-electrifying/",
        "scope": "Pre-facelift Enyaq SUV exterior. Confirm the original grille and lamps. Exclude Coupé and interior views.",
        "sources": ["Škoda Enyaq"], "title": r"\benyaq\b", "exclude": r"facelift|coup[eé]|trunk|interior",
    },
    "Škoda Enyaq (2025 facelift)": {
        "id": "skoda-enyaq-2025", "family": "electric SUV", "date": "2025-01-08",
        "evidence_url": "https://www.skoda-storyboard.com/en/models/enyaq/the-new-enyaq-with-modern-solid/",
        "scope": "Facelifted Enyaq SUV exterior with the Modern Solid front. Exclude Coupé, Elroq, cutouts and interior views.",
        "sources": ["Škoda Enyaq Facelift", "Škoda Enyaq SUV Facelift"], "title": r"\benyaq\b",
        "exclude": r"coup[eé]|trunk|interior|instrument",
    },
    "Kia EV9": {
        "id": "kia-ev9", "family": "large electric SUV", "date": "2023-03-15",
        "evidence_url": "https://www.kiamedia.com/us/es/media/pressreleases/20050/the-kia-ev9-revealed-groundbreaking-ev-fusing-progressive-bold-design-with-authentic-suv-character",
        "scope": "Production Kia EV9 exterior, including trim levels with the same body generation. Exclude the earlier EV9 Concept.",
        "sources": ["Kia EV9"], "title": r"\bev[ -]?9\b", "exclude": r"concept|trunk|underbody|interior",
    },
    "Hyundai Ioniq 5": {
        "id": "hyundai-ioniq-5", "family": "electric SUV", "date": "2021-02-23",
        "evidence_url": "https://www.hyundai.com/content/hyundai/worldwide/en/newsroom/detail/hyundai-ioniq-5-redefines-electric-mobility-lifestyle-0000000551.html",
        "scope": "Production Ioniq 5 exterior. Exclude the Ioniq 5 N, robotaxi, 45 concept and other model lines.",
        "sources": ["Hyundai Ioniq 5"], "title": r"\bioniq[ -]5\b", "exclude": r"ioniq[ -]5[ -]n\b|robotaxi|concept|trunk|interior",
    },
}
CONTROL_LIMIT = 5
INDIVIDUAL = re.compile(r"\b(soc|wordmark|screenshot|about screen|tram|storefront|signage|unboxing animation|super retina xdr oled display)\b", re.I)
SCREENING_NOTES = {
    "asset-72265df9bd2f0fa93268": "The photo shows the power adapter and cable. Exclude this from Switch 2 positives.",
    "asset-2a55e5efd7d5ab14c23b": "The image is dominated by retail shelving. Verify whether the actual console is visible.",
    "asset-04d926c09375c6e0ddee": "Wide launch-event view. Confirm the device is identifiable independently of event branding.",
    "asset-8e9b490d9f0e4ac7d457": "The frame contains both console generations. Keep it in one capture group and grade both visible subjects where applicable.",
    "asset-fdb55663918a0b745963": "Side-only view. Check whether the S25 Ultra can be identified from the image alone.",
    "asset-8b9931a7ef746680a22b": "The settings screen dominates the frame. Check reliance on readable text.",
    "asset-85c75092b7c6da319a48": "Dark phone front with no clear generation cues. A similar front view occurs under S24 Ultra.",
    "asset-a2d51dce78e4ff15f991": "Dark phone front with no clear generation cues. A similar front view occurs under S23 Ultra.",
    "asset-95844f6a0f2698bff9d2": "The camera graphic behind the participants is more prominent than the physical device.",
    "asset-95fdff0c060eea3abeb6": "Check the paired 17 Pro Max photo from the same creator and declared date. The phone fronts depend heavily on their display content.",
    "asset-0c4329f9b6a16a1008be": "Check the paired 17 Pro photo from the same creator and declared date. The phone fronts depend heavily on their display content.",
    "asset-f29170ee9c0e81c19bd1": "Check the 17 Pro Max photo with the same wood background, creator and capture date. Keep a shared source group if they come from the same session.",
    "asset-427be485be837706e2c2": "Check the 17 Pro photo with the same wood background, creator and capture date. Keep a shared source group if they come from the same session.",
    "asset-5c763f4da6a5c334cb4f": "The two Air M2 photos use variant spellings of the same credit. Confirm the creator and capture sessions.",
    "asset-82231b684d0ef11b7083": "The two Air M2 photos use variant spellings of the same credit. Confirm the creator and capture sessions.",
    "asset-cf599f30b482a4ef0729": "The source page identifies Locke Cole as the original photographer. This edited background cannot count as a separate capture.",
    "asset-da4f7a6ebcd07995269f": "The photographer removed the background and later made color and sharpening edits. Set this aside for a derivative-image audit.",
    "asset-6247a0722159fe8b9702": "The original file page's metadata records Apple Photos Clean Up and generative AI editing. Keep out of the unedited product pilot.",
    "asset-69ed9d2c3a7dfbc78944": "The source identifies a MacBook Air M3 beside an MNT Pocket Reform. This crop shows the keyboards and limited chassis detail.",
    "asset-7603c90f0d087fc3b84a": "The file history links this Air photo to the same uploader as MacBook Neo silver. The photos were taken years apart on different cameras.",
    "asset-ef6f11514961cb15c1ab": "New York International Auto Show 2025. Check shared display and capture grouping with the other New York show photo.",
    "asset-acaac17ce332a5add97c": "New York International Auto Show 2025. Check shared display and capture grouping with the other New York show photo.",
    "asset-2769a812bdc26befc8fa": "The filename names Ioniq 9 but the primary file description says Ioniq 5 N Line. Resolve the discrepancy before using this image.",
    "asset-52c7e1efa2bf3aeca3a2": "Dashboard-only image. It lacks the exterior required by the Elroq scope.",
    "asset-2b8e0443d9b45733f858": "The exterior is small in a broad street scene. Check whether enough detail is visible to assess the exact model.",
}


def title_candidate(title, detail):
    return (re.search(detail["title"], title, re.I) is not None and INDIVIDUAL.search(title) is None
            and re.search(detail.get("exclude", r"(?!)"), title, re.I) is None)


def find_new_candidates(session, inventory, metadata, output, targets, controls):
    used_hashes = {row["commons_sha1"] for row in inventory["assets"].values()}
    for name, detail in {**targets, **controls}.items():
        scope = inventory["targets"][name]
        options = [r for r in candidate_files(metadata, detail["sources"])
                   if r["commons_sha1"] not in used_hashes and title_candidate(r["title"], detail)]
        groups = capture_candidates(options, parse_capture(scope["date"]))
        existing = [r for r in inventory["assets"].values() if r["category"] == name]
        max_new = 3 if name in targets else CONTROL_LIMIT - len(existing)
        fetched = 0
        for _, candidates in diverse_capture_order(groups, existing):
            if fetched >= max_new:
                break
            for row in candidates[:2]:
                try:
                    record = fetch_candidate(session, row, name, output)
                except requests.HTTPError as error:
                    inventory["failed"].append([row["title"], error.response.status_code])
                    if error.response.status_code == 429:
                        raise
                except (requests.RequestException, ValueError, OSError) as error:
                    inventory["failed"].append([row["title"], type(error).__name__, str(error)[:200]])
                else:
                    used_hashes.add(row["commons_sha1"])
                    if record["id"] not in inventory["assets"]:
                        inventory["assets"][record["id"]] = record
                        fetched += 1
                        break
                finally:
                    time.sleep(REQUEST_SECONDS)
        print(name, len(existing) + fetched, flush=True)


def stage_matching_pool(metadata, targets_config, controls_config, output, catalog, notes, reclassified=None, supplemental=None,
                        known_groups=None, gallery_only=()):
    original = json.loads(INVENTORY.read_text(encoding="utf-8"))
    reclassified = reclassified or {}
    supplemental = supplemental or {}
    targets = {
        name: {**original["targets"].get(name, {}),
               **{key: detail[key] for key in ("id","family","date","evidence_url","scope","reveal_date","reveal_evidence_url")
                  if key in detail},
               "role": "emerging_target", "matched_control_ids": [controls_config[control]["id"] for control in detail["controls"]]}
        for name, detail in targets_config.items()
    }
    targets.update({name: {k: detail[k] for k in ("id", "family", "date", "evidence_url", "scope")} | {"role": "matched_control"}
                    for name, detail in controls_config.items()})
    (output / "images").mkdir(parents=True, exist_ok=True)
    pilot = json.loads(catalog.read_text(encoding="utf-8")) if catalog.is_file() else {
        "schema": 1, "purpose": "Provenance candidates for post-cutoff product identity retrieval against close controls.",
        "assets": {}, "failed": [],
    }
    pilot["targets"] = targets
    for identifier, row in original["assets"].items():
        new_category = reclassified.get(identifier)
        detail = targets_config.get(row["category"])
        if new_category is None and (detail is None or not title_candidate(row["commons_title"], detail)):
            continue
        if new_category is not None:
            require(new_category in controls_config, f"Unlisted control {new_category}")
            row = {**row, "category": new_category}
        if parse_capture(row["declared_capture"]) < parse_capture(targets[row["category"]]["date"]):
            continue
        original_file = safe_media_path(OUT, row["path"])
        require(file_sha256(original_file) == row["sha256"], f"Original candidate bytes changed: {identifier}")
        copy = output / row["path"]
        if not copy.is_file():
            shutil.copyfile(original_file, copy)
        pilot["assets"][identifier] = row
    try:
        with requests.Session() as session:
            session.headers["User-Agent"] = USER_AGENT
            known = {row["commons_sha1"] for row in pilot["assets"].values()}
            rules = {**targets_config, **controls_config}
            for name, titles in supplemental.items():
                rows = {row["title"]: row for row in candidate_files(metadata, rules[name]["sources"])}
                for title in titles:
                    row = rows[title]
                    if row["commons_sha1"] not in known:
                        require(bool(capture_candidates([row], parse_capture(targets[name]["date"]), allow_interior=True)),
                                f"Supplemental file lacks eligible capture or license metadata: {title}")
                        asset = fetch_candidate(session, row, name, output)
                        pilot["assets"].setdefault(asset["id"], asset)
                        known.add(row["commons_sha1"])
                        time.sleep(REQUEST_SECONDS)
            find_new_candidates(session, pilot, metadata, output, targets_config, controls_config)
    finally:
        for identifier, group in (known_groups or {}).items():
            if identifier in pilot["assets"]:
                pilot["assets"][identifier]["known_source_group"] = group
        for identifier in gallery_only:
            if identifier in pilot["assets"]:
                pilot["assets"][identifier]["support_eligible"] = False
        pilot["screening_notes"] = {identifier: note for identifier, note in notes.items() if identifier in pilot["assets"]}
        save_inbox(pilot, catalog)
        build_board(pilot, output)


def main():
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))["categories"]
    metadata.update(json.loads(VEHICLE_METADATA.read_text(encoding="utf-8"))["categories"])
    stage_matching_pool(metadata, TARGETS, CONTROLS, OUTPUT, CATALOG, SCREENING_NOTES)


if __name__ == "__main__":
    main()
