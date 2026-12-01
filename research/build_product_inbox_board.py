import json
import unicodedata
from collections import Counter, defaultdict

from research.cohort_review import digest, file_sha256, safe_media_path, write_packet
from research.prepare_product_inbox import INVENTORY, OUT, capture_occasion, load_capture_windows
from research.validate_cohort import require


def screening_digest(inventory):
    return digest({**{key: inventory[key] for key in ("targets", "assets", "possible_near_duplicates")},
                   "review_flags":screening_flags(inventory)})


def credit_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def screening_flags(inventory):
    assets = inventory["assets"]
    targets = inventory["targets"]
    calendars = load_capture_windows()
    credits = Counter(credit_key(item["credit"]) for item in assets.values())
    locations = {identifier:targets[item["category"]].get("site",item["category"]) for identifier,item in assets.items()}
    occasions = {identifier:capture_occasion(item["declared_capture"],calendars.get(locations[identifier],()))
                 for identifier,item in assets.items()}
    events = Counter((locations[key],occasion) for key,occasion in occasions.items())
    close_matches = defaultdict(list)
    for first, second in inventory["possible_near_duplicates"]:
        close_matches[first].append(second)
        close_matches[second].append(first)
    output = {}
    for identifier, item in assets.items():
        flags = [f"Asset {identifier}"]
        if credits[credit_key(item["credit"])] > 1:
            flags.append("Credit also occurs elsewhere in this inbox")
        occasion = occasions[identifier]
        if occasion != item["declared_capture"]:
            flags.append(f"Capture date near {occasion}. Check related coverage across teams")
        elif events[locations[identifier],occasion] > 1:
            flags.append("Other candidates share this location and declared date")
        if close_matches[identifier]:
            flags.append("Check possible near copies " + ", ".join(close_matches[identifier]))
        if item.get("known_source_group"):
            flags.append("Verified capture group " + item["known_source_group"])
        if identifier in inventory.get("screening_notes", {}):
            flags.append(inventory["screening_notes"][identifier])
        output[identifier] = flags
    return output


def build_board(inventory, output):
    assets = inventory["assets"]
    grouped = defaultdict(list)
    paths = {}
    details = {}
    fingerprints = {}
    flags = screening_flags(inventory)
    for identifier,item in sorted(assets.items()):
        scope = inventory["targets"][item["category"]]
        media = safe_media_path(output,item["path"])
        require(file_sha256(media)==item["sha256"],f"Candidate asset changed: {identifier}")
        grouped[item["category"]].append(identifier)
        paths[identifier] = item["path"]
        details[identifier] = {"scope":scope["scope"], "evidence_url":scope["evidence_url"], "flags":flags[identifier],
                               "category_source":item.get("commons_category",item["category"]),
                               **{k:item[k] for k in ("credit","declared_capture","source_url")}}
        fingerprints[identifier] = digest({"asset":item,"target":scope,"flags":flags[identifier]})
    queries = [{"id":inventory["targets"][name]["id"],"text":name,"assets":ids} for name,ids in sorted(grouped.items())]
    require(bool(queries),"The inbox contains no available images")
    write_packet(dict(schema=1,mode="triage",design_sha256=screening_digest(inventory),queries=queries,images=paths,details=details,
                      asset_fingerprints=fingerprints),output)
    print(f"{len(paths)} photos in {len(queries)} visual screening categories")


def main():
    build_board(json.loads(INVENTORY.read_text(encoding="utf-8")), OUT)


if __name__=="__main__":
    main()
