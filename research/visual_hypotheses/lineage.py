import json

from huggingface_hub import HfApi

from research.partition_rules.boards import digest, save_json
from research.visual_hypotheses.enroll import MODELS, ROOT


MATCHED = {"qwen": ("18a49a774f8f979139f9cd6da175cfc61e1db191", "2024-09-03"),
           "smol": ("fcf55341faaaa1a3d8a1b97930e3fd30c84d52b3", "2025-01-20")}
CUTOFF = {key: pair[1] for key, pair in MATCHED.items()}


def main():
    api = HfApi()
    report = {}
    for tag, spec in MODELS.items():
        early, stamp = MATCHED[tag]
        oldest = api.model_info(spec["id"], revision=early, files_metadata=True)
        current = api.model_info(spec["id"], revision=spec["revision"], files_metadata=True)
        weights = [{x.rfilename: x.lfs.sha256 for x in release.siblings if x.rfilename.endswith(".safetensors")}
                   for release in (oldest, current)]
        local = {x.name: digest(x) for x in spec["path"].glob("*.safetensors")}
        if not local or weights[0] != weights[1] or weights[0] != local:
            raise ValueError(f"Local {tag} weights do not match early public checkpoint")
        report[tag] = {"id": spec["id"], "early_matching_revision": early, "cutoff": stamp,
                       "used_revision": spec["revision"], "sha256": local}
    save_json(ROOT / "checkpoint_lineage.json", report)


if __name__ == "__main__":
    main()
