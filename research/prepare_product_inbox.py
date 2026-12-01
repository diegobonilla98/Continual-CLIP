import hashlib
import io
import json
import re
import time
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

import requests
from PIL import Image, ImageOps

from research.scan_product_candidates import USER_AGENT, parse_capture, scan
from research.scan_temporal_candidates import MAPPING as TEMPORAL_CATEGORIES, OUTPUT as TEMPORAL_METADATA, category_scope


RESEARCH = Path(__file__).resolve().parent
OUT = Path("D:/hf/prospective_product_review")
EVIDENCE = RESEARCH/"product_date_evidence.json"
VEHICLES = RESEARCH/"commons_vehicle_candidates.json"
OTHER_EVIDENCE = RESEARCH/"other_date_evidence.json"
OTHER_METADATA = RESEARCH/"commons_other_candidates.json"
TEMPORAL_EVIDENCE = RESEARCH/"temporal_date_evidence.json"
NEXT_EVIDENCE = RESEARCH/"next_product_date_evidence.json"
NEXT_METADATA = RESEARCH/"commons_next_product_candidates.json"
CAPTURE_WINDOWS = RESEARCH/"temporal_capture_windows.json"
INVENTORY = RESEARCH/"prospective_inbox.json"
CONSOLE = RESEARCH/"commons_switch2_media.json"
SELECTED_TARGETS = ()
MAX_AUTHORS = 12
REQUEST_SECONDS = 1.15
MAX_BYTES = 24_000_000
OMIT = re.compile(r"\b(dashboard|prototype|render|brochure|logo|badge|steering wheel|cockpit|model kit|toy|crop|cropped)\b",re.I)
INTERIOR = re.compile(r"\binterior\b", re.I)
FREE_LICENSE = re.compile(r"^(?:CC0(?: 1\.0)?|PDM|Public domain|CC BY(?:-SA)? [1-4]\.0(?: [A-Z]{2})?)$",re.I)
VALID_EXT = {"JPEG":".jpg","PNG":".png","WEBP":".webp"}
MEDIA_HOSTS = {"upload.wikimedia.org","thumb.wikimedia.org"}


def capture_candidates(files, not_before, allow_interior=False):
    ordered = {}
    for row in files:
        captured = parse_capture(row["declared_capture"])
        if captured is None or captured<not_before or not FREE_LICENSE.fullmatch(row["license"]):
            continue
        group = " ".join(row["artist"].casefold().split())
        if not group or OMIT.search(row["title"]) or (not allow_interior and INTERIOR.search(row["title"])):
            continue
        ordered.setdefault(group,[]).append(row)
    return {k:sorted(v,key=lambda r:hashlib.sha256(r["commons_sha1"].encode()).hexdigest()) for k,v in sorted(ordered.items())}


def load_capture_windows():
    if not CAPTURE_WINDOWS.is_file():
        return {}
    data = json.loads(CAPTURE_WINDOWS.read_text(encoding="utf-8"))
    margin = timedelta(days=1)
    return {site: [(parse_capture(e["start"])-margin,parse_capture(e["end"])+margin,e["name"]) for e in row["events"]]
            for site,row in data.items()}


def capture_occasion(value, windows):
    date = parse_capture(value)
    return next((name for start,end,name in windows if start<=date<=end),date.isoformat())


def diverse_capture_order(groups, existing, windows=()):
    distinct_dates = {capture_occasion(r["declared_capture"],windows) for r in existing}
    known_credits = {" ".join(r["credit"].casefold().split()) for r in existing}
    options = {credit: {capture_occasion(r["declared_capture"],windows): r for r in reversed(records)}
               for credit, records in groups.items() if credit not in known_credits}
    by_date = {}

    def assign(credit, seen):
        for day in sorted(options[credit]):
            if day in distinct_dates or day in seen:
                continue
            seen.add(day)
            other = by_date.get(day)
            if other is None or assign(other, seen):
                by_date[day] = credit
                return True
        return False

    for credit in sorted(options, key=lambda key: (len(options[key]), key)):
        assign(credit, set())
    primary = {credit: options[credit][day] for day, credit in by_date.items()}
    return [(credit, [preferred, *(row for row in groups[credit] if row != preferred)]) for credit, preferred in sorted(primary.items())] + [
        (credit, groups[credit]) for credit in sorted(options) if credit not in primary]


def candidate_files(categories, names):
    files = {}
    for name in names:
        for row in categories.get(name, {}).get("files", []):
            files.setdefault(row["commons_sha1"], {**row, "commons_category": name})
    return list(files.values())


def load_bytes(session,url):
    if urlsplit(url).scheme!="https" or urlsplit(url).hostname not in MEDIA_HOSTS:
        raise ValueError("Unexpected Wikimedia media host")
    with session.get(url,timeout=(8,30),stream=True) as response:
        response.raise_for_status()
        if urlsplit(response.url).hostname not in MEDIA_HOSTS:
            raise ValueError("Unexpected Wikimedia redirect")
        chunks = []
        length = 0
        for chunk in response.iter_content(65536):
            length += len(chunk)
            if length>MAX_BYTES:
                raise ValueError("Image exceeds the review download limit")
            chunks.append(chunk)
    return b"".join(chunks)


def image_record(blob, row, category, output=None):
    output = OUT if output is None else output
    with Image.open(io.BytesIO(blob)) as source:
        if source.format not in VALID_EXT:
            raise ValueError("Unsupported image format")
        ext = VALID_EXT[source.format]
        view = ImageOps.exif_transpose(source)
        width,height = view.size
        luminance = list(view.convert("L").resize((9,8),Image.Resampling.LANCZOS).getdata())
    if min(width,height)<160:
        raise ValueError("Image is too small for visual review")
    code = 0
    for y in range(8):
        for x in range(8):
            code = (code<<1)|int(luminance[y*9+x]>luminance[y*9+x+1])
    digest = hashlib.sha256(blob).hexdigest()
    identifier = f"asset-{digest[:20]}"
    path = output/"images"/f"{identifier}{ext}"
    if not path.is_file():
        path.write_bytes(blob)
    return {"id":identifier,"category":category,"path":path.relative_to(output).as_posix(),"sha256":digest,"dhash64":f"{code:016x}",
            "width":width,"height":height,"commons_title":row["title"],"commons_sha1":row["commons_sha1"],
            "commons_category":row.get("commons_category",category),
            "source_url":row["metadata_url"],"original_url":row["media_url"],"asset_url":row["review_url"],
            "credit":row["artist"],"license":row["license"],"license_url":row["license_url"],
            "declared_capture":parse_capture(row["declared_capture"]).isoformat()}


def fetch_candidate(session,row,category,output=None):
    try:
        data = load_bytes(session,row["review_url"])
    except requests.HTTPError as error:
        if error.response.status_code not in {400,404} or row["review_url"]==row["media_url"]:
            raise
        data = load_bytes(session,row["media_url"])
        row = dict(row,review_url=row["media_url"])
    return image_record(data,row,category,output)


def save_inbox(inbox,path=None):
    path = INVENTORY if path is None else path
    assets = list(inbox["assets"].values())
    fingerprints = [int(r["dhash64"],16) for r in assets]
    inbox["possible_near_duplicates"] = [[assets[i]["id"],assets[j]["id"]] for i,a in enumerate(fingerprints)
                                        for j,b in enumerate(fingerprints[:i]) if (a^b).bit_count()<=4]
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(inbox,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    pending.replace(path)


def main():
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    metadata = json.loads(VEHICLES.read_text(encoding="utf-8"))["categories"]
    targets = dict(evidence["targets"])
    if OTHER_EVIDENCE.exists():
        other = json.loads(OTHER_EVIDENCE.read_text(encoding="utf-8"))
        targets.update(other["targets"])
        metadata.update(json.loads(OTHER_METADATA.read_text(encoding="utf-8"))["categories"])
    if NEXT_EVIDENCE.exists():
        targets.update(json.loads(NEXT_EVIDENCE.read_text(encoding="utf-8"))["targets"])
        metadata.update(json.loads(NEXT_METADATA.read_text(encoding="utf-8"))["categories"])
    if all(path.is_file() for path in (TEMPORAL_EVIDENCE,TEMPORAL_CATEGORIES,TEMPORAL_METADATA)):
        scoped = json.loads(TEMPORAL_CATEGORIES.read_text(encoding="utf-8"))
        dated = json.loads(TEMPORAL_EVIDENCE.read_text(encoding="utf-8"))["targets"]
        newer = json.loads(TEMPORAL_METADATA.read_text(encoding="utf-8"))["categories"]
        metadata.update(newer)
        for name, record in dated.items():
            if name in scoped:
                categories = category_scope(name, scoped[name]["categories"])
                if all(category in newer for category in categories):
                    targets[name] = {**record,"categories":categories}
    if SELECTED_TARGETS:
        targets = {name:targets[name] for name in SELECTED_TARGETS}
    (OUT/"images").mkdir(parents=True,exist_ok=True)
    inbox = json.loads(INVENTORY.read_text(encoding="utf-8")) if INVENTORY.is_file() else {
        "schema":1,"purpose":"Visual provenance screening. Class labels and independent capture groups require human review.",
        "targets":{},"assets":{},"counts":{},"failed":[],
    }
    inbox["targets"].update(targets)
    calendars = load_capture_windows()
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        if not CONSOLE.exists():
            CONSOLE.write_text(json.dumps(scan(session,"Nintendo Switch 2",include_media=True),ensure_ascii=False),encoding="utf-8")
        metadata["Nintendo Switch 2"] = json.loads(CONSOLE.read_text(encoding="utf-8"))
        for category,detail in targets.items():
            files = candidate_files(metadata, detail.get("categories", [category]))
            groups = capture_candidates(files, parse_capture(detail["date"]), detail.get("allow_interior", False))
            windows = calendars.get(detail.get("site"),())
            existing = [r for r in inbox["assets"].values() if r["category"]==category]
            prior = {" ".join(r["credit"].casefold().split()) for r in existing}
            tested = 0
            prioritized = diverse_capture_order(groups, existing, windows) if len(groups) >= detail.get("screening_min_credits", 0) else []
            for credit,candidates in prioritized:
                if len(prior)>=MAX_AUTHORS:
                    break
                for row in candidates[:2]:
                    tested += 1
                    try:
                        record = fetch_candidate(session,row,category)
                    except requests.HTTPError as error:
                        inbox["failed"].append([row["title"],error.response.status_code])
                        if error.response.status_code==429:
                            save_inbox(inbox)
                            raise
                    except (requests.RequestException,ValueError,OSError) as error:
                        inbox["failed"].append([row["title"],type(error).__name__,str(error)[:200]])
                    else:
                        if record["id"] not in inbox["assets"]:
                            inbox["assets"][record["id"]] = record
                            prior.add(credit)
                            break
                        if inbox["assets"][record["id"]]["category"] == category:
                            break
                    finally:
                        time.sleep(REQUEST_SECONDS)
            declared_dates = {r["declared_capture"] for r in inbox["assets"].values() if r["category"] == category}
            inbox["counts"][category] = {"credits_with_candidate_metadata":len(groups),"downloaded_credits":len(prior),
                                         "downloaded_declared_dates":len(declared_dates),"requests_in_latest_pass":tested}
            if windows:
                inbox["counts"][category]["downloaded_capture_occasions"] = len({capture_occasion(day,windows) for day in declared_dates})
            save_inbox(inbox)
            print(category,len(groups),len(prior),flush=True)


if __name__=="__main__":
    main()
