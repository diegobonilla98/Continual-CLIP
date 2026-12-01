import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from threadpoolctl import threadpool_limits
from transformers import AutoModelForImageTextToText, AutoProcessor

from research.emerging_concepts.cache import ROOT as PRODUCT
from research.emerging_concepts.score import folds
from research.partition_rules.boards import digest, save_json


ROOT = Path(__file__).resolve().parent
HUB = Path("D:/hf/hub")
QWEN = "1860c46f12b7449d0f5b426a7474ab715342bc65"
SMOL = "753c1752602b5e739af7a7fa6947a635051897a3"
MODELS = {
    "qwen": {"id": "Qwen/Qwen2-VL-2B-Instruct", "revision": QWEN, "available": "2024-08-29",
             "path": HUB / "models--Qwen--Qwen2-VL-2B-Instruct" / "snapshots" / QWEN},
    "smol": {"id": "HuggingFaceTB/SmolVLM-500M-Instruct", "revision": SMOL, "available": "2025-01-20",
             "path": Path("D:/hf/visual_hypotheses_smol_753c175")},
}
SELECTED_MODELS = ("qwen", "smol")
PAIR_TASK = """The tiles marked A are three views of the same kind of device or object. B is a different but similar kind.
Propose three testable visual differences that could identify A on a new photograph of another example.
Use short opposite descriptions of the same part or shape. Avoid names, context, people, logos, text, camera angle and background.
One pair for shape or layout, one for a different visible part, one for a cue visible without color.
For each pair output exactly one line: short phrase for A | short phrase for B
If you cannot see a reliable difference, write UNSURE. Output only the lines."""
SINGLE_TASK = """Describe what is physically visible on the object in the tiles marked A.
Give three short standalone phrases for visible shape or layout. Avoid names, background, logos, writing and camera angle.
Output only the three phrases, one per line."""


def schedule(manifest):
    indices = {k: i for i, k in enumerate(manifest["assets"])}
    rng = np.random.default_rng(59190)
    tasks = []
    for case in manifest["cases"]:
        pool = {}
        for lesson in folds(case, indices):
            pool.setdefault(lesson[-1], []).append(lesson)
        name = case["concept"]["id"]
        for n, group in enumerate(sorted(pool)[:2]):
            support, rival, gallery, y, paired, _ = pool[group][rng.integers(len(pool[group]))]
            support = rng.permutation(support)
            shown = [*support[:3].tolist(), int(rival)]
            order = rng.permutation(4)
            tasks.append({"id": f"{name}-{n}", "concept": name, "wave": case["wave"],
                          "date": case["concept"]["public_disclosure"],
                          "shown": [shown[int(i)] for i in order], "which_b": int(np.where(order == 3)[0][0]),
                          "swapped_b": int(np.where(order == 0)[0][0]),
                          "support": support.tolist(), "rival": int(rival), "rival_group": group,
                          "gallery": gallery.tolist(), "target": y.tolist(), "same_session": paired.tolist()})
    return tasks


def read_photo(asset):
    path, checksum = asset
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def mosaic(pictures, which_b=None, target_only=False):
    card = Image.new("RGB", (448, 488), (127, 127, 127))
    draw = ImageDraw.Draw(card)
    font = None
    for i, photo in enumerate(pictures):
        x, y = 224 * (i % 2), 244 * (i // 2)
        label = "B" if i == which_b else "A"
        if target_only and i == which_b:
            continue
        draw.rectangle((x, y, x + 223, y + 20), fill=(240, 240, 240))
        draw.text((x + 8, y + 1), f"{label}  {i + 1}", fill=(5, 5, 5), font=font, font_size=16)
        card.paste(ImageOps.pad(photo, (224, 222), color=(127, 127, 127)), (x, y + 22))
    return card


def load(tag):
    spec = MODELS[tag]
    text = {"trust_remote_code": False, "local_files_only": True}
    processor = AutoProcessor.from_pretrained(spec["path"], **text)
    if tag == "smol":
        processor.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(spec["path"], dtype=torch.float16, attn_implementation="sdpa",
                                                      use_safetensors=True, **text)
    model = model.requires_grad_(False).eval().to("cuda")
    return model, processor


def prompt_inputs(processor, picture, question):
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    markup = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    return processor(text=[markup], images=[picture], return_tensors="pt").to("cuda")


def generate(model, processor, picture, question):
    start = time.perf_counter()
    inputs = prompt_inputs(processor, picture, question)
    result = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    produced = result[0, inputs["input_ids"].shape[-1]:]
    answer = processor.decode(produced, skip_special_tokens=True).strip()
    return {"text": answer, "seconds": time.perf_counter() - start, "new_tokens": len(produced)}


def main():
    source = PRODUCT / "manifest.json"
    manifest = json.loads(source.read_bytes())
    episodes = schedule(manifest)
    save_json(ROOT / "episodes.json", {"media": digest(source), "protocol": digest(ROOT / "PROTOCOL.md"),
                                      "episodes": episodes})
    assets = list(manifest["assets"].values())
    for tag in SELECTED_MODELS:
        base = ROOT / tag
        base.mkdir(exist_ok=True)
        model, processor = load(tag)
        model_hashes = {path.name: digest(path) for path in MODELS[tag]["path"].glob("*.safetensors")}
        save_json(base / "model.json", {"id": MODELS[tag]["id"], "revision": MODELS[tag]["revision"],
                                       "weights": model_hashes, "episode_manifest": digest(ROOT / "episodes.json"),
                                       "source": digest(ROOT / "enroll.py"), "torch": torch.__version__})
        for count, item in enumerate(episodes, 1):
            dest = base / f"{item['id']}.json"
            if dest.exists():
                continue
            photos = [read_photo(assets[i]) for i in item["shown"]]
            proposals = {}
            for kind, rival, task in (("taught", item["which_b"], PAIR_TASK), ("permuted", item["swapped_b"], PAIR_TASK),
                                      ("positive_only", item["which_b"], SINGLE_TASK)):
                proposals[kind] = generate(model, processor, mosaic(photos, rival, kind == "positive_only"), task)
            save_json(dest, proposals)
            if count <= 2 or count % 10 == 0:
                print(tag, count, item["id"], proposals["taught"]["text"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
