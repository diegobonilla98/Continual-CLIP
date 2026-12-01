import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

from encoder_utils import CHECKPOINTS, embedding_space, encode_images, encode_texts, load_model_and_processor


DATASET = "vrg-prague/ilias"
REVISION = "eb3e22bf4fdc01d8271ed374a1303f277ebc831f"
FILES = {"support":"ilias-core-queries-img-000000.tar","gallery":"ilias-core-db-000000.tar","text":"ilias-core-queries-text-000000.tar"}
CACHE_DIR = Path(".artifacts/ilias_retrieval")
MANIFEST = Path(__file__).resolve().parent/"ilias_manifest.json"
BATCH_SIZE = 32


def image_members(archive):
    return sorted(m.name for m in archive.getmembers() if m.isfile() and m.name.lower().endswith((".jpg",".jpeg",".png")))


def hash_rows(archive):
    rows = []
    for member in image_members(archive):
        binary = archive.extractfile(member).read()
        rows.append({"id":member,"concept":member.split("/",1)[0],"sha256":hashlib.sha256(binary).hexdigest()})
    return rows


def read_images(archive, records, model, processor):
    output = []
    for start in range(0,len(records),BATCH_SIZE):
        batch = []
        for record in records[start:start+BATCH_SIZE]:
            raw = archive.extractfile(record["id"]).read()
            with Image.open(io.BytesIO(raw)) as image:
                batch.append(ImageOps.exif_transpose(image).convert("RGB"))
        output.append(encode_images(model,processor,batch,batch_size=BATCH_SIZE).cpu().numpy())
    return np.concatenate(output)


def feature_path(name, manifest_digest):
    key = hashlib.sha256(json.dumps([manifest_digest,embedding_space(name)],sort_keys=True).encode()).hexdigest()
    return CACHE_DIR/f"{key}.npz"


def main():
    paths = {key:hf_hub_download(DATASET,filename=filename,repo_type="dataset",revision=REVISION) for key,filename in FILES.items()}
    CACHE_DIR.mkdir(parents=True,exist_ok=True)
    with tarfile.open(paths["text"]) as text, tarfile.open(paths["support"]) as supports, tarfile.open(paths["gallery"]) as gallery:
        descriptions = sorted((m.name.split("/",1)[0],text.extractfile(m).read().decode("utf-8").strip())
                              for m in text.getmembers() if m.isfile() and m.name.endswith(".txt"))
        support_rows = hash_rows(supports)
        original_gallery = hash_rows(gallery)
        support_hashes = {row["sha256"] for row in support_rows}
        gallery_rows = [row for row in original_gallery if row["sha256"] not in support_hashes]
        concept_ids = [name for name,_ in descriptions]
        assert set(concept_ids)=={x["concept"] for x in support_rows}=={x["concept"] for x in gallery_rows}
        manifest = dict(dataset=DATASET,revision=REVISION,files=FILES,concepts=concept_ids,text=dict(descriptions),
                        support=support_rows,gallery=gallery_rows,overlap_removed=len(original_gallery)-len(gallery_rows))
        content = json.dumps(manifest,allow_nan=False).encode()
        MANIFEST.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        for name in CHECKPOINTS:
            target = feature_path(name,digest)
            if target.exists():
                print(name,"cached",flush=True)
                continue
            model,processor,_ = load_model_and_processor(name)
            memory = read_images(supports,support_rows,model,processor)
            items = read_images(gallery,gallery_rows,model,processor)
            official = encode_texts(model,processor,[p for _,p in descriptions]).cpu().numpy()
            nonce = encode_texts(model,processor,[f"a photo of the object called vexal{i+1017}" for i in range(len(descriptions))]).cpu().numpy()
            stage = target.with_suffix(".part")
            with stage.open("wb") as handle:
                np.savez(handle,support=memory,gallery=items,official=official,nonce=nonce)
            stage.replace(target)
            print(name,"features",memory.shape,items.shape,flush=True)
            del model


if __name__=="__main__":
    main()
