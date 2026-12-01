import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from research.benchmark_named_product import DESIGNS
from research.build_product_inbox_board import screening_digest
from research.cohort_review import canonical_json, digest, file_sha256, finish_packet, prepare, safe_media_path
from research.cohort_sources import MINIMUM, allocate_groups, reviewed_assets
from research.prepare_product_pilot import CATALOG, OUTPUT as ORIGINAL_MEDIA
from research.scan_product_candidates import CUTOFF
from research.validate_cohort import INSTANCE_FIELDS, PRIMARY_QUERY_KIND, require
from retrieval import open_image


ADMIN = Path("data/prospective_development")
MEDIA = Path("D:/hf/prospective_development_media")
REVIEW = Path("D:/hf/prospective_development_review")
DEVELOPMENT_PARTITION = "development"
PROVENANCE_REVIEWER = "source-dossier-review"
MODE = "prepare"


def proposal(inventory, dossiers):
    categories = inventory["targets"]
    selected = {categories[d["target"]]["id"]: DEVELOPMENT_PARTITION for d in dossiers}
    matches = {categories[d["target"]]["id"]: tuple(categories[d["target"]]["matched_control_ids"]) for d in dossiers}
    answers = {}
    provenance = {}
    for dossier in dossiers:
        require(dossier["status"] == "exploratory_single_review", "Use the audited photo dossiers as development evidence")
        for photo in dossier["photos"]:
            key = photo["id"]
            item = inventory["assets"][key]
            subject = categories[item["category"]]["id"]
            require(photo["sha256"] == item["sha256"] and photo["source_url"] == item["source_url"]
                    and photo["date"] == item["declared_capture"], f"Source dossier changed: {key}")
            require(key not in provenance, f"Photo {key} occurs in more than one source dossier")
            answers.setdefault(subject, {})[key] = 3
            instances = {field: photo[field] for field in INSTANCE_FIELDS if field in photo}
            provenance[key] = {"captured": photo["date"], "group": photo["group"], "evidence": photo["evidence"], **instances}
    ballot = {"schema": 1, "design_sha256": screening_digest(inventory), "reviewer": PROVENANCE_REVIEWER,
              "judgments": answers, "provenance": provenance}
    return selected, matches, ballot


def stage_photo(item, source, media):
    origin = safe_media_path(source, item["path"])
    require(file_sha256(origin) == item["sha256"], f"Candidate bytes changed: {item['id']}")
    oriented = open_image(origin)
    clean = Image.frombytes("RGB", oriented.size, oriented.tobytes())
    buffer = io.BytesIO()
    clean.save(buffer, "PNG")
    content = buffer.getvalue()
    sha = hashlib.sha256(content).hexdigest()
    key = f"photo-{sha[:24]}"
    relative = Path("images") / f"{key}.png"
    path = media / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        require(path.read_bytes() == content, f"Staged image collision: {key}")
    else:
        path.write_bytes(content)
    return {**{k: item[k] for k in ("group", "partition", "concepts", "source_url", "credit",
                                    "license", "license_url", "capture_evidence")},
            "id": key, "path": relative.as_posix(), "sha256": sha, "original_sha256": item["sha256"],
            **{k: item[k] for k in ("captured", "capture_window", "control_id", "support_eligible", *INSTANCE_FIELDS, "visual_state") if k in item}}


def make_design(inventory, dossiers, source, media):
    selected, matches, ballot = proposal(inventory, dossiers)
    approved = reviewed_assets(inventory, ballot, selected, source, matches)
    plan = allocate_groups(approved, selected, matches)
    require(not plan["shortfall"] and not plan["matched_control_shortfall"], f"Insufficient capture groups: {plan['shortfall']}, "
            f"matched controls: {plan['matched_control_shortfall']}")
    concepts = []
    queries = []
    categories = inventory["targets"]
    roles = stage_roles(plan, source, media)
    gallery = sorted(p["id"] for p in roles["gallery"])
    for dossier in dossiers:
        name = dossier["target"]
        scope = categories[name]
        key = scope["id"]
        concepts.append({"id": key, "name": name, "partition": DEVELOPMENT_PARTITION, "first_available": scope["date"],
                         "public_disclosure": dossier["revealed"], "disclosure_url": dossier["reveal_source"],
                         "family": scope["family"], "evidence_url": scope["evidence_url"], "scope": dossier["scope"],
                         "matched_control_ids": list(matches[key])})
        prompts = dossier["prompts"]
        requested = prompts["real_name"]
        queries.append({"id": f"{key}-known-name", "text": requested[0].upper() + requested[1:] + ".",
                        "partition": DEVELOPMENT_PARTITION, "concepts": [key], "kind": PRIMARY_QUERY_KIND,
                        "model_text": {"requested": requested, "coarse": prompts["coarse"], "detailed": prompts["detailed"]},
                        "candidates": gallery})
    return {"schema": 2, "study_stage": "development_review", "checkpoint_cutoff": CUTOFF.isoformat(),
            "provenance_sha256": digest(ballot), "concepts": concepts, "queries": queries, **roles}, plan


def stage_roles(plan, source, media):
    roles = {role: [stage_photo(item, source, media) for item in plan[role]] for role in MINIMUM}
    ids = [p["id"] for rows in roles.values() for p in rows]
    require(len(ids) == len(set(ids)), "Deduplicate photos with identical decoded pixels before review")
    return roles


def write_prepared_record(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == content, f"A different prepared record already exists: {path}")
        return
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary)/path.name
        pending.write_bytes(content)
        pending.replace(path)


def main():
    if MODE == "merge":
        design = json.loads((ADMIN/"design.json").read_bytes())
        require(design["study_stage"] == "development_review", "This packet collects development judgments")
        finish_packet(design, REVIEW, ADMIN/"credits.json", ADMIN/"reviewed_development.json")
        return
    require(MODE == "prepare", "Choose prepare or merge")
    inventory = json.loads(CATALOG.read_bytes())
    dossiers = [json.loads(path.read_bytes()) for path, _ in DESIGNS]
    design, source_plan = make_design(inventory, dossiers, ORIGINAL_MEDIA, MEDIA)
    write_prepared_record(ADMIN/"design.json", canonical_json(design))
    write_prepared_record(ADMIN/"source_plan.json", canonical_json(source_plan))
    report = prepare(design, MEDIA, REVIEW, ADMIN/"credits.json")
    print(json.dumps({"stage": design["study_stage"], "supports": len(design["support"]),
                      "sibling_groups": source_plan["matched_control_groups_by_identity"], **report}, indent=2))


if __name__ == "__main__":
    main()
