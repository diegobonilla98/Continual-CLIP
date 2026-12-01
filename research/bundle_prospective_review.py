import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from research.assemble_prospective_study import WAVES
from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, digest, file_sha256, merge, query_pairs, read_votes, safe_media_path, write_packet
from research.validate_cohort import REVIEW_STAGE_PARTITIONS, require, sha256


MODE = "prepare"
HANDOFF = Path("D:/hf/prospective_review_handoff")
WAVE_NAMES = ()
SEPARATE_WAVES = (
    (Path("data/architecture_grand_ring/reviewed_architecture.json"), Path("D:/hf/architecture_grand_ring_media")),
    (Path("data/event_paris_cauldron/reviewed_event.json"), Path("D:/hf/event_paris_cauldron_media")),
)
BALLOTS = ("reviewer-1.json", "reviewer-2.json")
ADJUDICATION = "adjudication.json"
INSTRUCTIONS = """Independent relevance review

Extract the complete ZIP to a folder. Open index.html in your browser. The viewer works offline.

Enter the reviewer ID assigned by the study organizer. Work independently. Use the query and the visible evidence in the photo for each grade.

0  Irrelevant or the wrong target
1  Insufficient visual evidence or a missing required condition
2  Relevant with a minor visual limitation
3  Clear match to the full query

Use the grade buttons or the number keys. Use Next unanswered to continue. You can export a partial review and restore it later with Resume a saved review.

When the progress count shows every item graded, export your decisions and return the one JSON file to the study organizer.
"""


def load_waves(paths):
    return [(locked, media, json.loads(locked.with_name("design.json").read_bytes())) for locked, media in paths]


def wave_paths(names):
    registered = {locked.parent.name: (locked, media) for locked, media in (*WAVES, *SEPARATE_WAVES)}
    require(bool(names) and len(set(names)) == len(names) and set(names) <= registered.keys(),
            "Choose distinct registered wave names for the handoff")
    return [registered[name] for name in names]


def handoff_receipt_path(directory, fingerprint):
    return directory / f"relevance-{fingerprint[:16]}-organizer-receipt.json"


def save_handoff(waves, packet, images, credits, directory):
    bundle = archive(packet, images, credits, directory)
    receipt = {"design_sha256": packet["design_sha256"], "archive_sha256": file_sha256(bundle),
               "waves": [locked.parent.name for locked, _, _ in waves]}
    write_prepared_record(handoff_receipt_path(directory, packet["design_sha256"]), canonical_json(receipt))


def reviewed_handoff(directory):
    hashes = [json.loads((directory / name).read_bytes())["design_sha256"] for name in BALLOTS]
    require(hashes[0] == hashes[1] and sha256(hashes[0]), "Use two ballots from the same registered handoff")
    fingerprint = hashes[0]
    receipt = json.loads(handoff_receipt_path(directory, fingerprint).read_bytes())
    bundle = directory / f"relevance-{fingerprint[:16]}.zip"
    require(receipt["design_sha256"] == fingerprint and file_sha256(bundle) == receipt["archive_sha256"],
            "The archived blind handoff has changed")
    waves = load_waves(wave_paths(receipt["waves"]))
    packet, routes, _, _ = make_packet(waves)
    require(packet["design_sha256"] == fingerprint, "A frozen design used by the handoff has changed")
    return waves, packet, routes


def make_packet(waves, disputes=None, initial_ballots=()):
    adjudicating = disputes is not None
    pairs, routes, images, credits = [], {}, {}, {}
    enrollment = {row["sha256"] for _, _, design in waves for row in design["support"]}
    original_enrollment = {row.get("original_sha256", row["sha256"]) for _, _, design in waves for row in design["support"]}
    wave_hashes = {}
    for locked, media, design in waves:
        require(design["schema"] == 2 and design.get("study_stage") in REVIEW_STAGE_PARTITIONS,
                f"Expected a frozen wave design for {locked.parent.name}")
        wave_hash = digest(design)
        require(wave_hash not in wave_hashes.values(), "The handoff contains the same wave twice")
        wave_hashes[locked] = wave_hash
        gallery = {row["id"]: row for row in design["gallery"]}
        listed = disputes.get(locked, {}) if adjudicating else query_pairs(design)
        for query in design["queries"]:
            query_id = query["id"]
            if query_id not in listed:
                continue
            query_alias = "query-" + digest([wave_hash, query_id])[:24]
            require(query_alias not in routes, "Blind query ID collision")
            asset_aliases = {}
            for asset in listed[query_id]:
                row = gallery[asset]
                require(row["sha256"] not in enrollment and row.get("original_sha256", row["sha256"]) not in original_enrollment,
                        f"A gallery photo also appears in enrollment: {asset}")
                alias = "image-" + digest([wave_hash, asset])[:24]
                source = safe_media_path(media, row["path"])
                suffix = source.suffix.lower()
                require(suffix in {".png", ".jpg", ".jpeg", ".webp"}, f"Unsupported review image: {asset}")
                member = f"images/{alias}{suffix}"
                require(images.setdefault(alias, (member, source, row["sha256"])) == (member, source, row["sha256"]),
                        "Blind image ID collision")
                credits[member] = {key: row.get(key, "") for key in ("source_url", "credit", "license", "license_url")}
                asset_aliases[alias] = asset
            pairs.append({"id": query_alias, "text": query["text"], "assets": sorted(asset_aliases)})
            routes[query_alias] = locked, wave_hash, query_id, asset_aliases
    for member, source, sha in images.values():
        require(file_sha256(source) == sha, f"Review photo changed since the wave was frozen: {member}")
    require(bool(pairs), "The handoff requires at least one review pair")
    mode = "adjudication" if adjudicating else "relevance"
    fingerprint = digest({"mode": mode, "version": 1, "waves": sorted(wave_hashes.values()), "queries": pairs,
                          "images": {key: row[2] for key, row in images.items()}, "initial_ballots": initial_ballots})
    packet = {"schema": 1, "mode": mode, "design_sha256": fingerprint, "queries": pairs,
              "images": {key: row[0] for key, row in images.items()}}
    return packet, routes, images, credits


def recover_ballots(ballot, packet, routes):
    expected = {row["id"]: row["assets"] for row in packet["queries"]}
    reviewer, _ = read_votes(ballot, expected, packet["design_sha256"])
    recovered = {}
    for alias, (locked, wave_hash, query, assets) in routes.items():
        wave = recovered.setdefault(locked, {"schema": 1, "design_sha256": wave_hash, "reviewer": reviewer, "judgments": {}})
        wave["judgments"][query] = {asset: ballot["judgments"][alias][asset_alias] for asset_alias, asset in assets.items()}
    return recovered


def changed_grades(first, second):
    disputes = {}
    for wave, ballot in first.items():
        other = second[wave]["judgments"]
        for query, grades in ballot["judgments"].items():
            changed = [asset for asset, grade in grades.items() if grade != other[query][asset]]
            if changed:
                disputes.setdefault(wave, {})[query] = changed
    return disputes


def archive(packet, images, credits, directory):
    key = packet["design_sha256"][:16]
    filename = f"{packet['mode']}-{key}.zip"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / filename
    with TemporaryDirectory(dir=directory) as temp:
        staging = Path(temp)
        write_packet(packet, staging)
        pending = staging / filename
        with ZipFile(pending, "w") as bundle:
            bundle.writestr(ZipInfo("START-HERE.txt"), INSTRUCTIONS.encode("utf-8"), ZIP_DEFLATED)
            bundle.writestr(ZipInfo("index.html"), (staging / "index.html").read_bytes(), ZIP_DEFLATED)
            for member, source, sha in sorted(images.values()):
                content = source.read_bytes()
                require(hashlib.sha256(content).hexdigest() == sha, f"Review photo changed during staging: {member}")
                bundle.writestr(ZipInfo(member), content, ZIP_STORED)
        require(not destination.exists() or file_sha256(destination) == file_sha256(pending),
                f"A different handoff already exists: {destination}")
        if not destination.exists():
            pending.replace(destination)
    write_prepared_record(directory / f"{packet['mode']}-{key}-organizer-credits.json", canonical_json(credits))
    print(f"{destination} | {len(images)} photos | {sum(len(row['assets']) for row in packet['queries'])} judgments", flush=True)
    return destination


def finish(waves, packet, routes, directory):
    raw = [(directory / name).read_bytes() for name in BALLOTS]
    first, second = map(json.loads, raw)
    first_waves, second_waves = (recover_ballots(ballot, packet, routes) for ballot in (first, second))
    require(first["reviewer"].strip().casefold() != second["reviewer"].strip().casefold(), "Use two distinct independent reviewer IDs")
    disputes = changed_grades(first_waves, second_waves)
    decisions = {}
    adjudication = None
    if disputes:
        appeal, appeal_routes, images, credits = make_packet(waves, disputes, [digest(first), digest(second)])
        path = directory / ADJUDICATION
        if not path.exists():
            archive(appeal, images, credits, directory)
            return
        adjudication = path.read_bytes()
        decisions = recover_ballots(json.loads(adjudication), appeal, appeal_routes)
    receipt = {"design_sha256": packet["design_sha256"],
               "review_exports_sha256": [hashlib.sha256(content).hexdigest() for content in raw]}
    outputs = {}
    for locked, _, design in waves:
        try:
            reviewed, unresolved = merge(design, first_waves[locked], second_waves[locked], decisions.get(locked))
        except ValueError as error:
            raise ValueError(f"{locked.parent.name}: {error}") from error
        require(reviewed is not None, f"Unresolved independent judgments for {locked.parent.name}: {len(unresolved)} queries")
        reviewed["review_receipt"]["handoff"] = dict(receipt)
        if locked in decisions:
            reviewed["review_receipt"]["handoff"]["adjudication_export_sha256"] = hashlib.sha256(adjudication).hexdigest()
        outputs[locked] = canonical_json(reviewed)
    for locked, content in outputs.items():
        require(not locked.exists() or locked.read_bytes() == content, f"A different reviewed wave already exists: {locked}")
    for locked, content in outputs.items():
        write_prepared_record(locked, content)
        print(f"Locked independent judgments for {locked.parent.name}", flush=True)


def main():
    if MODE == "prepare":
        names = WAVE_NAMES or tuple(locked.parent.name for locked, _ in WAVES if not locked.exists())
        waves = load_waves(wave_paths(names))
        packet, _, images, credits = make_packet(waves)
        save_handoff(waves, packet, images, credits, HANDOFF)
        return
    require(MODE == "merge", "Choose prepare or merge")
    waves, packet, routes = reviewed_handoff(HANDOFF)
    finish(waves, packet, routes, HANDOFF)


if __name__ == "__main__":
    main()
