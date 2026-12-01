import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

import requests
from PIL import Image, ImageOps


ROOT = Path("D:/hf/whatsup_controlled")
URL = "https://drive.usercontent.google.com/download"
RELEASE = "https://github.com/amitakamath/whatsup_vlms"
FILES = {
    "controlled_images_dataset.json": ("1ap8mmmpQjLIjPGuplkpBgc1hoEHCj4hm", "77ee94ae35552ed643ecd47f700daa178e10051458baae99d5c4c5d5922590d3"),
    "controlled_images.tar.gz": ("19KGYVQjrV3syb00GgcavB2nZTW5NXX0H", "4fc005e7ab1e2ac5e5836d2456dd9ae930239c44953b0b2d3e9523f6ad5b1a69"),
    "controlled_clevr_dataset.json": ("1unNNosLbdy9NDjgj4l8fsQP3WiAAGA6z", "2c0df1ab59d13d71442752b4b3c7353114d712a785b0850ec22e11c2b0c474c9"),
    "controlled_clevr.tar.gz": ("13jdBpg8t3NqW3jrL6FK8HO93vwsUjDxG", "df8b23af7dc73c4bf98937777b7a5d85aab42598eace82fa7adad5802df2c493"),
}
SUBSETS = {"A": "controlled_images", "B": "controlled_clevr"}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def obtain():
    ROOT.mkdir(parents=True,exist_ok=True)
    with requests.Session() as session:
        for name,(file_id,checksum) in FILES.items():
            target = ROOT/name
            candidate = target
            if not target.is_file():
                candidate = target.with_suffix(".part")
                with session.get(URL,params={"id":file_id,"export":"download","confirm":"t"},
                                 stream=True,timeout=(15,60)) as response:
                    response.raise_for_status()
                    if "attachment" not in response.headers.get("Content-Disposition",""):
                        raise ValueError(f"Expected the official downloadable file {name}")
                    with candidate.open("wb") as destination:
                        for block in response.iter_content(1024*1024):
                            destination.write(block)
            if file_hash(candidate) != checksum:
                raise ValueError(f"SHA-256 mismatch for {candidate}")
            if candidate != target:
                candidate.replace(target)
    return {name:checksum for name,(_,checksum) in FILES.items()}


def read_subset(key):
    name = SUBSETS[key]
    raw = json.loads((ROOT/f"{name}_dataset.json").read_text(encoding="utf-8"))
    pictures = {}
    pairs = {}
    for row in raw:
        asset = PurePosixPath(row["image_path"])
        if asset.parent != PurePosixPath("data",name):
            raise ValueError(f"Unexpected path in the pinned release: {asset}")
        for relation in ("left","right"):
            split = f"_{relation}_of_"
            if split not in asset.stem:
                continue
            first,second = asset.stem.split(split)
            pair = tuple(sorted((first,second)))
            slots = (first,second) if relation=="left" else (second,first)
            record = {"id":asset.name,"left":slots[0],"right":slots[1],"caption":row["caption_options"][0]}
            if f"to the {relation} of" not in record["caption"].casefold() or not first or not second or first==second:
                raise ValueError(f"Caption or entities disagree with the unambiguous label for {asset}")
            group = pairs.setdefault(pair,{})
            if slots in group:
                raise ValueError(f"Ambiguous repeated orientation for {pair}")
            group[slots] = record
    wanted = {f"{name}/{record['id']}":record for group in pairs.values() for record in group.values()}
    with tarfile.open(ROOT/f"{name}.tar.gz","r|gz") as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            if not member.isfile():
                raise ValueError("Expected a regular archive image")
            record = wanted[member.name]
            binary = archive.extractfile(member).read()
            record["sha256"] = hashlib.sha256(binary).hexdigest()
            pictures[record["id"]] = binary
    if len(pictures)!=len(wanted) or any(len(group)!=2 for group in pairs.values()):
        raise ValueError("Every pair needs both author-labeled horizontal arrangements")
    if len({record["sha256"] for record in wanted.values()}) != len(pictures):
        raise ValueError("A duplicate image would violate the pair-level holdout")
    return pairs,pictures


def open_frame(binary):
    with Image.open(io.BytesIO(binary)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


if __name__ == "__main__":
    print(json.dumps(obtain(),indent=2))
