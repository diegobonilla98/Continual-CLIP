import json
import time
from pathlib import Path

import requests

from research.scan_product_candidates import API, USER_AGENT, collect


ROOT = Path(__file__).resolve().parent
MAPPING = ROOT / "commons_temporal_categories.json"
OUTPUT = ROOT / "commons_temporal_candidates.json"
RACING_ROOTS = (
    "Alpine A525", "Aston Martin AMR25", "Ferrari SF-25", "Haas VF-25", "McLaren MCL39",
    "Mercedes-AMG F1 W16 E Performance", "RB VCARB 02", "Red Bull RB21", "Sauber C45", "Williams FW47",
)
ROOT_CATEGORIES = (
    "V&A East Storehouse", "Grand Egyptian Museum", "Kunstsilo", "CPKC Stadium", "Gordie Howe International Bridge",
    "Barangaroo railway station", "Victoria Cross railway station", "Waterloo railway station, Sydney", "Downtown One",
    "Mein Schiff 7 (ship, 2024)", "Queen Anne (ship, 2024)", "Mein Schiff Relax (ship, 2025)",
    "Disney Treasure (ship, 2024)", "Star of the Seas (ship, 2025)", "Utopia of the Seas (ship, 2024)",
    "Samsung Galaxy S25 Ultra", "iPhone Air", "iPhone 16e", "Google Pixel 9 Pro", "Google Pixel 10 Pro", "Apple Watch Series 10",
    "MacBook Neo", "DJI Neo", "DJI Avata 2", "Fujifilm GFX100RF", "Ricoh GR IV",
    *RACING_ROOTS,
)
MAX_CHILDREN = 24
REQUEST_SPACING = 4
VENUE_CHILDREN = {
    "V&A East Storehouse": {"Exterior of V&A East Storehouse", "V&A East Storehouse Study Centre"},
    "Grand Egyptian Museum": {"Entrance of the Grand Egyptian Museum", "Grand Staircase of the Grand Egyptian Museum"},
}


def children(session, name):
    params = {"action": "query", "format": "json", "formatversion": 2, "list": "categorymembers",
              "cmtype": "subcat", "cmtitle": f"Category:{name}", "cmlimit": MAX_CHILDREN}
    response = session.get(API, params=params, timeout=30)
    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After", "30")
        delay = max(30, int(retry_after)) if retry_after.isdigit() else 30
        if delay > 60:
            response.raise_for_status()
        time.sleep(delay)
        response = session.get(API, params=params, timeout=30)
    response.raise_for_status()
    body = response.json()
    return {"categories": [row["title"].removeprefix("Category:") for row in body["query"]["categorymembers"]],
            "truncated": "continue" in body}


def category_scope(root, discovered):
    selected = VENUE_CHILDREN.get(root, set())
    if " (ship, " in root:
        selected = {label for label in discovered if label.startswith(f"{root} in ")}
    if root in RACING_ROOTS:
        selected = {label for label in discovered if label.startswith((f"{root} of ", f"{root} ("))}
    return (root, *(label for label in discovered if label in selected))


def main():
    scoped = json.loads(MAPPING.read_text(encoding="utf-8")) if MAPPING.is_file() else {}
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for name in ROOT_CATEGORIES:
            if name in scoped:
                continue
            scoped[name] = children(session, name)
            pending = MAPPING.with_suffix(".part")
            pending.write_text(json.dumps(scoped, ensure_ascii=False, indent=2), encoding="utf-8")
            pending.replace(MAPPING)
            time.sleep(REQUEST_SPACING)
    categories = dict.fromkeys(category for root in ROOT_CATEGORIES for category in category_scope(root, scoped[root]["categories"]))
    collect(tuple(categories), OUTPUT, include_media=True)


if __name__ == "__main__":
    main()
