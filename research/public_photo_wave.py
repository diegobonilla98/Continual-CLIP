import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import fitz
import requests
from PIL import Image, ImageOps

from research.build_heldout_product_review import make_design
from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, file_sha256, prepare
from research.prepare_product_inbox import FREE_LICENSE, MAX_BYTES
from research.scan_product_candidates import USER_AGENT
from research.validate_cohort import INSTANCE_FIELDS, MIN_MATCHED_CONTROL_GROUPS, capture_start, require, sha256, validate_instance_groups


HOSTS = {"thumb.wikimedia.org", "upload.wikimedia.org", "live.staticflickr.com", "www.comune.bressanone.bz.it", "cdn.thingiverse.com",
         "mdpi-res.com", "www.frontiersin.org", "www.nasa.gov",
         "images-assets.nasa.gov", "i.sstatic.net",
         "cdn.techscience.cn", "raw.githubusercontent.com", "arxiv.org", "cdn.ncbi.nlm.nih.gov",
         "d1ldvf68ux039x.cloudfront.net", "guide-images.cdn.ifixit.com"}
NONCOMMERCIAL_REFERENCE_LICENSES = {
    ("CC BY-NC-SA 2.0", "https://creativecommons.org/licenses/by-nc-sa/2.0/"),
    ("CC BY-NC-SA 3.0", "https://creativecommons.org/licenses/by-nc-sa/3.0/"),
}


def load_original(session, url, expected, source):
    require(sha256(expected), "A publisher source needs a pinned SHA-256 hash")
    path = source / "originals" / expected
    if not path.is_file():
        location = urlsplit(url)
        require(location.scheme == "https" and location.hostname in HOSTS, f"Unexpected photo media URL: {url}")
        with session.get(url, timeout=(8, 35), stream=True) as response:
            response.raise_for_status()
            final = urlsplit(response.url)
            require(final.scheme == "https" and final.hostname in HOSTS, f"Unexpected photo media redirect: {final.hostname}")
            data = bytearray()
            for block in response.iter_content(65536):
                data.extend(block)
                require(len(data) <= MAX_BYTES, f"Source exceeds the download limit: {url}")
        require(hashlib.sha256(data).hexdigest() == expected, f"Publisher bytes changed: {url}")
        write_prepared_record(path, bytes(data))
    require(file_sha256(path) == expected, f"Cached publisher bytes changed: {expected}")
    return path


def build_asset(original, entry):
    if "pdf_page" in entry:
        with fitz.open(original, filetype="pdf") as doc:
            page = doc[entry["pdf_page"] - 1]
            clip = fitz.Rect(entry["pdf_clip_points"])
            require(page.rect.contains(clip) and not clip.is_empty, "PDF photograph crop is outside the page")
            content = page.get_pixmap(matrix=fitz.Matrix(4, 4), clip=clip, alpha=False).tobytes("png")
        return content
    with Image.open(original) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if "pixel_crop" in entry:
            left, top, right, bottom = entry["pixel_crop"]
            require(0 <= left < right <= image.width and 0 <= top < bottom <= image.height, "Photo crop is outside the figure")
            image = image.crop((left, top, right, bottom))
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return buffer.getvalue()


def build_public_photo_plan(selection, source, admin, identity, production_date, *, allow_noncommercial_support=False):
    groups = {}
    subjects = set()
    parents = set()
    plan = {"support": [], "gallery": []}
    earlier = [json.loads(path.read_bytes()) for path in admin.parent.glob("prospective_*/design.json") if path.parent != admin]
    validate_instance_groups([*(row for design in earlier for role in plan for row in design[role]), *selection])
    earlier_roles = defaultdict(set)
    earlier_hashes = set()
    for design in earlier:
        for role in plan:
            for row in design[role]:
                earlier_roles[row["group"]].add((row["partition"], role))
                earlier_hashes.add(row["original_sha256"])
    for dossier in admin.parent.glob("prospective_*/source_selection.json"):
        if dossier.parent != admin and dossier.with_name("design.json").is_file():
            earlier_hashes.update(row["source_sha256"] for row in json.loads(dossier.read_bytes()))
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for entry in selection:
            key, role, group = entry["id"], entry["role"], entry["group"]
            control = entry.get("control_id")
            parent = entry["source_sha256"]
            require(role in plan and (not control or role == "gallery"), f"Invalid role for {key}")
            require(groups.setdefault(group, role) == role, f"Capture group crosses roles within the wave: {group}")
            subject = (group, control or identity, entry.get("visual_state"))
            require(subject not in subjects, f"Repeated subject within capture group: {group}")
            require(earlier_roles[group] <= {("test", role)}, f"Capture group crosses roles or partitions: {group}")
            require(parent not in parents and parent not in earlier_hashes, f"Repeated source bytes: {key}")
            noncommercial_reference = (allow_noncommercial_support and role == "support"
                                       and (entry["license"], entry["license_url"]) in NONCOMMERCIAL_REFERENCE_LICENSES)
            require(FREE_LICENSE.fullmatch(entry["license"]) or noncommercial_reference,
                    f"Missing reusable photo license: {key}")
            when = capture_start(entry)
            require(control or when.isoformat() >= production_date, f"Target predates production: {key}")
            original = load_original(session, entry["media_url"], parent, source)
            content = build_asset(original, entry)
            sha = hashlib.sha256(content).hexdigest()
            require(sha not in earlier_hashes, f"Earlier design uses {key}")
            path = Path("panels") / f"{sha}.png"
            write_prepared_record(source / path, content)
            record = {field: entry[field] for field in ("id", "source_url", "credit", "license", "license_url", "group",
                                                       "captured", "capture_window", "capture_evidence", "control_id",
                                                       *INSTANCE_FIELDS, "visual_state") if field in entry}
            plan[role].append({**record, "partition": "test", "concepts": [] if control else [identity],
                               "path": path.as_posix(), "sha256": sha})
            subjects.add(subject)
            parents.add(parent)
    support_groups = {row["group"] for row in plan["support"]}
    positive_groups = {row["group"] for row in plan["gallery"] if row["concepts"]}
    require(len(plan["support"]) == len(support_groups) == 5 and len(positive_groups) >= 2,
            "Use five enrollment sources and at least two independent positive gallery sources")
    require(len({row["group"] for row in plan["gallery"] if "control_id" in row}) >= MIN_MATCHED_CONTROL_GROUPS,
            "Use at least two independent groups of matched controls")
    return plan


def prepare_public_photo_wave(admin, source, media, review, name, concept, prompts, *, allow_noncommercial_support=False):
    selection = json.loads((admin / "source_selection.json").read_bytes())
    plan = build_public_photo_plan(selection, source, admin, concept["id"], concept["date"],
                                   allow_noncommercial_support=allow_noncommercial_support)
    details = {**concept, "matched_control_ids": sorted({row["control_id"] for row in plan["gallery"] if "control_id" in row})}
    design = make_design({"targets": {name: details}}, {**plan, "source_selection": selection}, source, media, prompts)
    design["queries"][0]["text"] = f"Find a photo of the {name}. {details['scope']}"
    write_prepared_record(admin / "design.json", canonical_json(design))
    return prepare(design, media, review, admin / "credits.json")
