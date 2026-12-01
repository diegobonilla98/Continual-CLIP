import json

import numpy as np
from PIL import Image
from torchvision.datasets import CIFAR10

from research.partition_rules.boards import DATA, ROOT, digest, save_json


def verify(blocks):
    partitions = {key: CIFAR10(DATA, train=key == "train", download=False) for key in ("train", "test")}
    birds = DATA / "CUB_200_2011"
    ids = {name: index for index, name in (s.split() for s in (birds / "images.txt").read_text().splitlines())}
    classes = dict(line.split() for line in (birds / "image_class_labels.txt").read_text().splitlines())
    split = dict(line.split() for line in (birds / "train_test_split.txt").read_text().splitlines())
    names = dict(line.split() for line in (birds / "classes.txt").read_text().splitlines())
    hashes = set()
    counts = {"train": 0, "test": 0, "birds": 0}
    for block in blocks:
        for quartet in [*block["support"], block["objects"], block["birds"]]:
            for position, (name, sha) in enumerate(quartet["sources"]):
                path = DATA / name
                with Image.open(path) as source:
                    rgb = source.convert("RGB")
                if sha in hashes or sha != digest(path):
                    raise ValueError(f"Duplicated or changed source {name}")
                hashes.add(sha)
                category = quartet["categories"][position // 2]
                if name.startswith("CUB_200_2011/"):
                    index = ids[path.relative_to(birds / "images").as_posix()]
                    assert split[index] == "0" and names[classes[index]] == category
                    counts["birds"] += 1
                else:
                    dataset, partition, index = path.stem.split("-")
                    reference = partitions[partition]
                    assert dataset == "cifar10" and name.split("/")[0] == partition
                    assert reference.classes[reference.targets[int(index)]] == category
                    assert np.array_equal(reference.data[int(index)], np.asarray(rgb))
                    counts[partition] += 1
    save_json(ROOT / "provenance.json", {"manifest": digest(ROOT / "manifest.json"),
              "unique_source_sha256": len(hashes), "verified_against_release": counts})


if __name__ == "__main__":
    verify(json.loads((ROOT / "manifest.json").read_text()))
