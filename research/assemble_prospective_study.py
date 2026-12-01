import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, digest, file_sha256, safe_media_path
from research.validate_cohort import MANIFEST_PATH, MIN_TEST_IDENTITIES, REVIEW_ROWS, REVIEW_STAGE_PARTITIONS, SPLIT_FIELDS, require, validate


WAVES = (
    (Path("data/prospective_development/reviewed_development.json"), Path("D:/hf/prospective_development_media")),
    (Path("data/prospective_heldout/reviewed_vehicles.json"), Path("D:/hf/prospective_heldout_media")),
    (Path("data/prospective_console/reviewed_console.json"), Path("D:/hf/prospective_console_media")),
    (Path("data/prospective_additional_vehicles/reviewed_additional_vehicles.json"), Path("D:/hf/prospective_additional_vehicle_media")),
    (Path("data/prospective_desktop/reviewed_desktop.json"), Path("D:/hf/prospective_desktop_media")),
    (Path("data/prospective_bus/reviewed_bus.json"), Path("D:/hf/prospective_bus_media")),
    (Path("data/prospective_ev2/reviewed_ev2.json"), Path("D:/hf/prospective_ev2_media")),
    (Path("data/prospective_robot/reviewed_robot.json"), Path("D:/hf/prospective_robot_media")),
    (Path("data/prospective_quest/reviewed_quest.json"), Path("D:/hf/prospective_quest_media")),
    (Path("data/prospective_trionda/reviewed_trionda.json"), Path("D:/hf/prospective_trionda_media")),
    (Path("data/prospective_paris_medal/reviewed_paris_medal.json"), Path("D:/hf/prospective_paris_medal_media")),
    (Path("data/prospective_paris_paralympic_medal/reviewed_paris_paralympic_medal.json"),
     Path("D:/hf/prospective_paris_paralympic_medal_media")),
    (Path("data/prospective_artemis_patch/reviewed_artemis_patch.json"), Path("D:/hf/prospective_artemis_patch_media")),
    (Path("data/prospective_joy_con_2/reviewed_joy_con_2.json"), Path("D:/hf/prospective_joy_con_2_media")),
    (Path("data/prospective_pico_2/reviewed_pico_2.json"), Path("D:/hf/prospective_pico_2_media")),
    (Path("data/prospective_fuxing/reviewed_fuxing.json"), Path("D:/hf/prospective_fuxing_media")),
    (Path("data/prospective_iphone_air/reviewed_iphone_air.json"), Path("D:/hf/prospective_iphone_air_media")),
    (Path("data/prospective_galaxy_s25_ultra/reviewed_galaxy_s25_ultra.json"),
     Path("D:/hf/prospective_galaxy_s25_ultra_media")),
    (Path("data/prospective_milano_cortina_torch/reviewed_milano_cortina_torch.json"),
     Path("D:/hf/prospective_milano_cortina_torch_media")),
    (Path("data/prospective_avata_2/reviewed_avata_2.json"), Path("D:/hf/prospective_avata_2_media")),
)
MEDIA = Path("data/prospective_media")


def assemble(waves):
    require(bool(waves), "Provide independently reviewed waves")
    assembled = {key: [] for key in REVIEW_ROWS}
    receipts = []
    cutoff = waves[0]["checkpoint_cutoff"]
    for wave in waves:
        require(wave.get("analysis_track", "production_models") == "production_models",
                "The production study excludes separate photographic generalization tracks")
        require(wave["schema"]==2 and wave.get("study_stage") in REVIEW_STAGE_PARTITIONS, "Use locked single-partition review waves")
        require(wave["checkpoint_cutoff"]==cutoff, "Review waves must use the same public-design cutoff")
        ids = {key: [row["id"] for row in wave[key]] for key in REVIEW_ROWS}
        receipts.append({"locked_sha256": digest(wave), "ids": ids,
                         "header": {key:value for key,value in wave.items() if key not in REVIEW_ROWS}})
        for key in REVIEW_ROWS:
            assembled[key].extend(wave[key])
    document = {"schema": 2, "study_stage": "prospective", "checkpoint_cutoff": cutoff,
                "review_receipt": {"waves": receipts}, **assembled}
    validate(document)
    return document


def stage_media(inputs, output):
    transfer = {}
    for wave, media in inputs:
        for role in SPLIT_FIELDS:
            for row in wave[role]:
                source = safe_media_path(media, row["path"])
                target = (output / row["path"]).resolve()
                require(target.is_relative_to(output.resolve()) and target not in transfer, "Reviewed media paths must be distinct and local")
                require(file_sha256(source)==row["sha256"], f"Reviewed image bytes changed: {row['id']}")
                require(not target.exists() or file_sha256(target)==row["sha256"], f"Conflicting study media already exists: {target}")
                transfer[target] = source, row["sha256"]
    for target, (source, checksum) in transfer.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with TemporaryDirectory(dir=target.parent) as temporary:
                pending = Path(temporary)/target.name
                shutil.copyfile(source, pending)
                require(file_sha256(pending)==checksum, f"Source bytes changed during study staging: {source}")
                pending.replace(target)


def main():
    missing = [path for path, _ in WAVES if not path.is_file()]
    require(not missing, "Independent wave judgments are pending for " + ", ".join(map(str,missing)))
    sources = [(json.loads(path.read_bytes()), media) for path, media in WAVES]
    assembled = assemble([wave for wave,_ in sources])
    test = [row for row in assembled["concepts"] if row["partition"]=="test"]
    require(len(test)>=MIN_TEST_IDENTITIES and len({row["family"] for row in test})>=2,
            "The publication manifest requires at least 30 held-out identities from multiple families")
    content = canonical_json(assembled)
    require(not MANIFEST_PATH.exists() or MANIFEST_PATH.read_bytes()==content, "A different publication manifest already exists")
    stage_media(sources, MEDIA)
    write_prepared_record(MANIFEST_PATH,content)
    print(digest(assembled))


if __name__=="__main__":
    main()
