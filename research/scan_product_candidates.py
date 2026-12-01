import html
import json
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests


API = "https://commons.wikimedia.org/w/api.php"
OUTPUT = Path(__file__).resolve().parent/"commons_product_candidates.json"
CATEGORIES = (
    "Apple Vision Pro", "Meta Quest 3S", "Nintendo Switch 2", "PlayStation 5 Pro",
    "iPhone 16", "iPhone 17", "Google Pixel 9", "Google Pixel 10", "Samsung Galaxy S25",
    "Samsung Galaxy Z Fold7", "Apple Watch Series 10", "AirPods 4", "AirPods Pro 3",
    "Mac mini (M4)", "Rabbit R1",
)
CUTOFF = date(2023,12,31)
CALL_LIMIT = 5
USER_AGENT = "FrozenConceptSearchResearch/0.1 (publication feasibility metadata scan; read-only)"
MONTH_NAMES = "january february march april may june july august september october november december".split()
MONTHS = {name: number for number, month in enumerate(MONTH_NAMES, 1) for name in (month, month[:3])}
MONTHS["sept"] = 9
DATE_SUFFIX = r"(?:[T ,]+\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?(?: \(according to Exif data\))?"
ISO_CAPTURE = re.compile(r"(\d{4})-(\d{2})-(\d{2})" + DATE_SUFFIX, re.I)
DAY_FIRST_CAPTURE = re.compile(r"(?:(?:taken|photographed) on )?(\d{1,2}) ([a-z]+) (\d{4})" + DATE_SUFFIX, re.I)
MONTH_FIRST_CAPTURE = re.compile(r"(?:(?:taken|photographed) on )?([a-z]+) (\d{1,2}),? (\d{4})" + DATE_SUFFIX, re.I)


def sanitize(value):
    return " ".join(html.unescape(re.sub(r"<[^>]*>"," ",value)).split())


def parse_capture(value):
    value = " ".join(value.casefold().split())
    iso = ISO_CAPTURE.fullmatch(value)
    day_first = DAY_FIRST_CAPTURE.fullmatch(value)
    month_first = MONTH_FIRST_CAPTURE.fullmatch(value)
    if iso:
        year, month, day = map(int, iso.groups())
    elif day_first:
        day, month_name, year = day_first.groups()
        year, month, day = int(year), MONTHS.get(month_name, 0), int(day)
    elif month_first:
        month_name, day, year = month_first.groups()
        year, month, day = int(year), MONTHS.get(month_name, 0), int(day)
    else:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def scan(session, category, include_media=False, *, file_search=False):
    query = (dict(generator="search", gsrsearch=category, gsrnamespace=6, gsrlimit=50) if file_search else
             dict(generator="categorymembers", gcmtitle="Category:"+category, gcmtype="file", gcmlimit=50))
    params = dict(action="query",format="json",formatversion=2,prop="imageinfo", **query,
                  iiprop="url|size|mime|sha1|extmetadata",iiextmetadatafilter="Artist|DateTimeOriginal|LicenseShortName|LicenseUrl")
    if include_media:
        params["iiurlwidth"] = 640
    accumulation = []
    for _ in range(CALL_LIMIT):
        response = session.get(API,params=params,timeout=25)
        if response.status_code==429:
            hint = response.headers.get("Retry-After","30")
            delay = max(30,int(hint)) if hint.isdigit() else 30
            if delay>60:
                response.raise_for_status()
            time.sleep(delay)
            response = session.get(API,params=params,timeout=25)
        response.raise_for_status()
        record = response.json()
        if "error" in record:
            raise ValueError(record["error"])
        for page in record.get("query",{}).get("pages",[]):
            if not page.get("imageinfo"):
                continue
            metadata = page["imageinfo"][0]
            if metadata["mime"] not in {"image/jpeg","image/png","image/webp"}:
                continue
            tags = {key:sanitize(data["value"]) for key,data in metadata["extmetadata"].items()}
            when = parse_capture(tags.get("DateTimeOriginal",""))
            license_name = tags.get("LicenseShortName","")
            eligible = bool(tags.get("Artist") and when and when>CUTOFF and
                            (license_name in {"CC0","Public domain","PDM"} or license_name.startswith("CC BY")))
            fields = dict(title=page["title"],metadata_url=metadata["descriptionurl"],commons_sha1=metadata["sha1"],
                          artist=tags.get("Artist",""),declared_capture=tags.get("DateTimeOriginal",""),
                          license=license_name,license_url=tags.get("LicenseUrl",""),metadata_candidate=eligible)
            if include_media:
                fields.update(media_url=metadata["url"],review_url=metadata.get("thumburl",metadata["url"]),
                              width=metadata["width"],height=metadata["height"])
            accumulation.append(fields)
        if "continue" not in record:
            break
        params.update(record["continue"])
        time.sleep(2)
    accepted = [r for r in accumulation if r["metadata_candidate"]]
    credited = {r["artist"].casefold() for r in accepted}
    return dict(raster_files=len(accumulation),metadata_candidates=len(accepted),
                distinct_credit_strings=len(credited),search_truncated="continue" in record,files=accumulation)


def collect(categories, destination, include_media=False, *, file_search=False):
    content = dict(fetched_utc=datetime.now(timezone.utc).isoformat(),date_cutoff=CUTOFF.isoformat(),
                   purpose="unadjudicated candidate inventory; credits are not verified sources or relevance labels",
                   endpoint=API,categories={})
    if destination.exists():
        stored = json.loads(destination.read_text(encoding="utf-8"))
        if stored["date_cutoff"]==CUTOFF.isoformat():
            content["categories"].update(stored["categories"])
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for category in categories:
            if category in content["categories"]:
                continue
            result = scan(session,category,include_media,file_search=file_search)
            content["categories"][category] = result
            pending = destination.with_suffix(".part")
            pending.write_text(json.dumps(content,allow_nan=False,indent=2),encoding="utf-8")
            pending.replace(destination)
            print(category,result["raster_files"],result["metadata_candidates"],result["distinct_credit_strings"],flush=True)
            time.sleep(2)


def main():
    collect(CATEGORIES,OUTPUT)


if __name__=="__main__":
    main()
